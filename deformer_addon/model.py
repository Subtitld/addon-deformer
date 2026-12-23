"""DeFormer on ONNX Runtime: a 4-second stereo window in, its voice out.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    window --STFT--> spectrogram --encoder--> twelve slot streams and two skips
      --blocks: attention along time, along frequency, MLP--> the streams, separated
      --contract--> the voice's latent --(fuse with a skip, upsample) twice--> spectrogram --iSTFT--> voice

The graphs (tools/export_graphs.py) read their weights from Meta's checkpoint.
All twelve instrument streams go through the blocks, where they compete for
the sound, but only the voice is decoded: Subtitld wants the voice and the
rest, and the rest is the mix without the voice.

The attention's score matrices are what takes the memory (160 MB for one row),
so rows go through a few at a time (ROW_BYTES).

The device
----------
ONNX Runtime's WebGPU provider drives NVIDIA, AMD, Intel and Apple graphics
alike, but it is young: one of its operators gave wrong numbers while this was
written. So a graphics card is tried first, with the model's own weights, and
is used only when it agrees with the processor and is faster (choose()).
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import ADDON_ID, spec
from .errors import Cancelled

log = logging.getLogger(f'{ADDON_ID}_addon.model')

GPU_EP = 'WebGpuExecutionProvider'
MERGE_PARTS = 8              # rows of the fusions' second half, which widens them four times
CLEARLY = 2                 # times faster in its trial, or a card can lose over the whole network
ROW_BYTES = 128 << 20       # attention scores held at once
AGREE_DB = 60.0             # a card's result against the processor's; a right one gives over 100


def graphs_dir() -> Path:
    """models/ in the repository, in the frozen bundle and (bin/models) in the Haiku archive."""
    bundled = getattr(sys, '_MEIPASS', None)
    if bundled:
        return Path(bundled) / 'models'
    here = Path(__file__).resolve().parents[1]
    for root in (here, here.parent):
        if (root / 'models' / 'small' / 'model.json').is_file():
            return root / 'models'
    return here / 'models'


# ---------------------------------------------------------------------------
# Spectrogram: a rectangular window, as the network was trained with
# ---------------------------------------------------------------------------
def stft(wave: np.ndarray) -> np.ndarray:
    """[2, samples] -> [1, 4, bins, frames]: real and imaginary part of each channel."""
    half = spec.FFT // 2
    padded = np.pad(wave, ((0, 0), (half, half)), mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(padded, spec.FFT, axis=1)[:, ::spec.HOP]
    out = np.fft.rfft(frames, axis=2).transpose(0, 2, 1) / math.sqrt(spec.FFT)
    return np.stack([out[0].real, out[0].imag, out[1].real, out[1].imag])[None].astype(np.float32)


def istft(packed: np.ndarray, samples: int) -> np.ndarray:
    """[4, bins, frames] -> [2, samples], the inverse of stft()."""
    half = spec.FFT // 2
    value = np.stack([packed[0] + 1j * packed[1], packed[2] + 1j * packed[3]])
    frames = np.fft.irfft(value * math.sqrt(spec.FFT), n=spec.FFT, axis=1)
    count = frames.shape[2]
    out = np.zeros((2, spec.FFT + spec.HOP * (count - 1)))
    covered = np.zeros(out.shape[1])
    for index in range(count):
        at = slice(index * spec.HOP, index * spec.HOP + spec.FFT)
        out[:, at] += frames[:, :, index]
        covered[at] += 1
    return (out / np.maximum(covered, 1))[:, half:half + samples].astype(np.float32)


def padding(samples: int) -> int:
    """Silence after the window that makes its frames an odd number of hops, as the network expects."""
    pad = spec.HOP - samples % spec.HOP
    return pad + spec.HOP if (samples + pad) // spec.HOP % 2 == 0 else pad


def rotary(streams: int, tokens: int, head: int) -> tuple[np.ndarray, np.ndarray]:
    """cos and sin [streams * tokens, head]: position in the whole sequence, then position in the stream."""
    half = head // 2
    rates = 1.0 / 10000.0 ** (np.arange(0, half, 2, dtype=np.float32) / half)
    flat = np.arange(streams * tokens)
    ids = np.stack([flat, flat % tokens], axis=1).astype(np.float32)
    angles = np.repeat(ids[:, :, None] * rates.astype(np.float32), 2, axis=2).reshape(len(flat), head)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------
_gpu_devices: list | None = None


def gpu_devices() -> list:
    """The graphics cards WebGPU can use here; [] when the provider is not shipped (Haiku) or finds none."""
    global _gpu_devices
    if _gpu_devices is None:
        _gpu_devices = []
        try:
            import onnxruntime as ort
            import onnxruntime_ep_webgpu as webgpu
            ort.register_execution_provider_library('webgpu', webgpu.get_library_path())
            found = [d for d in ort.get_ep_devices() if d.ep_name == GPU_EP
                     and d.device.type == ort.OrtHardwareDeviceType.GPU]
            # A card of its own before one that shares the processor's chip.
            found.sort(key=lambda d: str(d.device.metadata.get('Discrete', '0')) != '1')
            _gpu_devices = found
        except ImportError:
            log.info('no graphics card support in this build')
        except Exception as exc:  # noqa: BLE001 - no Vulkan, no driver: the processor does the work
            log.warning('graphics cards cannot be used: %s', exc)
    return _gpu_devices


_sharing = False


def _share_memory(ort) -> None:
    """One pool of memory for every session on the processor.

    A pool for each of the dozens of sessions would add up to gigabytes. With
    none, every step hands its matrices back to the system and has them zeroed
    again, which took 9/10 of the time on Haiku and 1/4 on Linux.
    """
    global _sharing
    if not _sharing:
        info = ort.OrtMemoryInfo('Cpu', ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
        # No limit, grown by what is asked for (not doubled), default first and spare chunks.
        ort.create_and_register_allocator(info, ort.OrtArenaCfg(0, 1, -1, -1))
        _sharing = True


class Network:
    """The graphs of one size, on one device."""

    def __init__(self, size: spec.Size, weights: Path, threads: int, device=None):
        import onnxruntime as ort
        self.device = 'gpu' if device is not None else 'cpu'
        self.folder = graphs_dir() / size.name
        self.info = json.loads((self.folder / 'model.json').read_text(encoding='utf-8'))
        self.slots: list[str] = self.info['slots']
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads
        # Many sessions, one at a time: without this each one's threads spin while the next works.
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        # Through any link: ONNX Runtime refuses a checkpoint that lies outside the folder it is given.
        real = (weights / size.file).resolve()
        holder = real.parent if real.name == size.file else weights
        options.add_session_config_entry('session.model_external_initializers_file_folder_path', str(holder))
        self._release = None
        if device is not None:
            # Not the shared pool: with it the WebGPU provider gives wrong numbers (19 dB, on an Apple M1).
            options.enable_cpu_mem_arena = False
            options.add_provider_for_devices([device], {})
        else:
            _share_memory(ort)
            options.add_session_config_entry('session.use_env_allocators', '1')
            self._release = ort.RunOptions()
            self._release.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'cpu:0')
        self._ort, self._options = ort, options
        self._sessions: dict = {}

    def run(self, name: str, release: bool = True, **inputs) -> list[np.ndarray]:
        """One graph. `release` hands the pool's spare memory back after it: not between runs of the same size."""
        session = self._sessions.get(name)
        if session is None:
            graph = (self.folder / f'{name}.onnx').read_bytes()
            kwargs = {} if self.device == 'gpu' else {'providers': ['CPUExecutionProvider']}
            session = self._sessions[name] = self._ort.InferenceSession(graph, self._options, **kwargs)
        return session.run(None, inputs, self._release if release else None)

    def load(self) -> None:
        for path in sorted(self.folder.glob('*.onnx')):
            if path.stem not in self._sessions:
                kwargs = {} if self.device == 'gpu' else {'providers': ['CPUExecutionProvider']}
                self._sessions[path.stem] = self._ort.InferenceSession(path.read_bytes(), self._options, **kwargs)

    def _rows(self, name: str, x: np.ndarray, tables, tick: Callable[[int], None]) -> np.ndarray:
        """Attention over every row of x [rows, length, width], a few at a time, in place."""
        length, width = x.shape[1:]
        head = tables[0].shape[1]
        some = max(1, ROW_BYTES // (4 * (width // head) * length * length))
        for at in range(0, len(x), some):
            last = at + some >= len(x)
            x[at:at + some] = self.run(name, last, x=x[at:at + some], cos=tables[0], sin=tables[1])[0]
            tick(length * length * len(x[at:at + some]) * width)
        return x

    def work(self) -> int:
        """What tick() adds up to over one voice()."""
        slots, freqs, times, width = len(self.slots), self.info['freqs'], self.info['times'], self.info['width']
        return self.info['blocks'] * width * slots * slots * freqs * times * (times + freqs)

    def voice(self, wave: np.ndarray, cancel: Callable[[], bool], progress: Callable[[float], None]) -> np.ndarray:
        """[2, SEGMENT] -> [2, SEGMENT]."""
        slots, freqs, times, width = len(self.slots), self.info['freqs'], self.info['times'], self.info['width']
        total, done = self.work(), 0

        def tick(amount: int) -> None:
            nonlocal done
            if cancel():
                raise Cancelled()
            done += amount
            progress(min(1.0, done / total))

        samples = wave.shape[1]
        pad = padding(samples)
        streams, skip0, skip1 = self.run('encoder', spec=stft(np.pad(wave, ((0, 0), (0, pad)))))
        along_time, along_freq = rotary(slots, times, 64), rotary(slots, freqs, 64)
        for block in range(self.info['blocks']):
            x = np.ascontiguousarray(streams.transpose(1, 0, 2, 3)).reshape(freqs, slots * times, width)
            del streams
            x = self._rows(f'block{block}_time', x, along_time, tick).reshape(freqs, slots, times, width)
            y = np.ascontiguousarray(x.transpose(2, 1, 0, 3)).reshape(times, slots * freqs, width)
            del x
            y = self._rows(f'block{block}_freq', y, along_freq, tick).reshape(times, slots, freqs, width)
            streams = np.ascontiguousarray(y.transpose(1, 2, 0, 3))
            del y
            for slot in range(slots):
                streams[slot] = self.run(f'block{block}_mlp', slot == slots - 1, x=streams[slot])[0]
        x = self.run('contract', h=streams[self.slots.index(spec.VOICE)])[0]
        del streams
        for level, skip in enumerate((skip1, skip0)):
            joined = np.concatenate([x[0].transpose(1, 2, 0), skip[0].transpose(1, 2, 0)], axis=1)
            joined = self._rows(f'fuse{level}_attention', joined, rotary(2, times, 64), lambda _n: None)
            some = -(-len(joined) // MERGE_PARTS)
            merged = np.concatenate([self.run(f'fuse{level}_merge', at + some >= len(joined), x=joined[at:at + some])[0]
                                     for at in range(0, len(joined), some)])
            del joined
            if cancel():
                raise Cancelled()
            x = self.run(f'fuse{level}_up', x=np.ascontiguousarray(merged.transpose(2, 0, 1))[None])[0]
        return istft(x[0], samples + pad)[:, :samples]

    def trial(self) -> tuple[np.ndarray, float]:
        """A step of the real network on made-up numbers: what it gave, and the seconds it took."""
        slots, times, width = len(self.slots), self.info['times'], self.info['width']
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2, slots * times, width)).astype(np.float32)
        cos, sin = rotary(slots, times, 64)
        y = np.concatenate([self.run('block0_time', x=x, cos=cos, sin=sin)[0], self.run('block0_mlp', x=x)[0]])
        started = time.monotonic()
        self.run('block0_time', x=x, cos=cos, sin=sin)
        self.run('block0_mlp', x=x)
        return y, time.monotonic() - started


def agreement(right: np.ndarray, other: np.ndarray) -> float:
    """How far `other` is from `right`, in dB: higher is closer; -inf for anything not a number."""
    if not np.isfinite(other).all():
        return -math.inf
    error = float(np.square(right.astype(np.float64) - other).sum())
    return 10 * math.log10(float(np.square(right.astype(np.float64)).sum()) / error) if error else math.inf


def choose(size: spec.Size, weights: Path, threads: int, wanted: str = 'auto') -> Network:
    """The network on the device `wanted`: 'cpu', 'gpu', or 'auto' for a card that is clearly faster.

    A card whose numbers are wrong is never used, even when asked for by name.
    """
    cpu = Network(size, weights, threads)
    if wanted == 'cpu':
        return cpu
    devices = gpu_devices()
    if not devices:
        if wanted == 'gpu':
            log.warning('no graphics card to use; running on the processor')
        return cpu
    right, cpu_took = cpu.trial()
    for device in devices:
        try:
            gpu = Network(size, weights, threads, device)
            got, took = gpu.trial()
        except Exception as exc:  # noqa: BLE001 - lost device, no memory, no shader: try the next, else the processor
            log.warning('a graphics card failed its trial: %s', exc)
            continue
        close = agreement(right, got)
        log.info('graphics card %s: %.0f dB from the processor, %.2f s a step against %.2f s',
                 dict(device.device.metadata), close, took, cpu_took)
        if close < AGREE_DB:
            log.warning('that graphics card gives wrong results; not using it')
            continue
        if wanted == 'gpu' or took * CLEARLY < cpu_took:
            return gpu
    return cpu
