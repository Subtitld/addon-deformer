"""The network's own parts: spectrograms, rotary tables, the graphs, and how a device is chosen.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

The tests that need Meta's checkpoint run when DEFORMER_MODEL_DIR (or the
model cache) has deformer_s.pt; the release workflow always gives them one.
tests/data/reference.npz is what Meta's own PyTorch code gives for the same
inputs (tools/make_reference.py).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from deformer_addon import model, spec, weights

SMALL = spec.SIZES['small']
REFERENCE = Path(__file__).parent / 'data' / 'reference.npz'
needs_weights = pytest.mark.skipif(not weights.present(SMALL), reason="Meta's checkpoint is not downloaded")


def test_the_spectrogram_and_back():
    wave = np.random.default_rng(0).uniform(-0.5, 0.5, (2, spec.SEGMENT)).astype(np.float32)
    pad = model.padding(spec.SEGMENT)
    packed = model.stft(np.pad(wave, ((0, 0), (0, pad))))
    assert packed.shape == (1, 4, 2049, 174) and packed.dtype == np.float32
    assert model.agreement(wave, model.istft(packed[0], spec.SEGMENT + pad)[:, :spec.SEGMENT]) > 120


def test_every_size_has_its_graphs():
    for name in spec.SIZES:
        files = {p.stem for p in (model.graphs_dir() / name).glob('*.onnx')}
        network = model.Network(spec.SIZES[name], Path('.'), 1)
        blocks = network.info['blocks']
        assert network.info['checkpoint'] == spec.SIZES[name].file and network.slots.index(spec.VOICE) == 2
        assert files == {f'block{i}_{part}' for i in range(blocks) for part in ('time', 'freq', 'mlp')} | {
            f'fuse{i}_{part}' for i in range(2) for part in ('attention', 'merge', 'up')} | {'encoder', 'contract'}


def test_onnx_runtime_sends_nothing_to_microsoft():
    code = 'import deformer_addon, os, sys; print(os.environ["ORT_DISABLE_TELEMETRY"], "onnxruntime" in sys.modules)'
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                          cwd=Path(__file__).parents[1], env={**os.environ, 'ORT_DISABLE_TELEMETRY': '0'})
    assert done.stdout.split() == ['1', 'False']


@needs_weights
def test_the_graphics_card_here_gives_the_right_numbers():
    """Any card will do, a software one or none included: what may not happen is wrong numbers."""
    right, _took = model.Network(SMALL, weights.folder(), 4).trial()
    for device in model.gpu_devices():
        try:
            got, _took = model.Network(SMALL, weights.folder(), 4, device).trial()
        except Exception as exc:  # noqa: BLE001 - a driver that does not work is not used
            print('no result:', exc)
            continue
        assert model.agreement(right, got) >= model.AGREE_DB


@needs_weights
def test_a_checkpoint_behind_a_link_works(tmp_path):
    try:
        (tmp_path / SMALL.file).symlink_to(weights.folder() / SMALL.file)
    except OSError:
        return      # Windows, without the right to make links
    model.Network(SMALL, tmp_path, 2).run('block0_mlp', x=np.zeros((1, 2, 512), np.float32))


def test_agreement():
    a = np.arange(10.0)
    assert model.agreement(a, a) == math.inf
    assert model.agreement(a, a * np.nan) == -math.inf
    assert 39 < model.agreement(a, a * 1.01) < 41


class _Fake:
    def __init__(self, device, output, took):
        self.device, self.output, self.took = device, output, took

    def trial(self):
        if isinstance(self.output, Exception):
            raise self.output
        return self.output, self.took


RIGHT = np.linspace(-1, 1, 50)


@pytest.mark.parametrize('output, took, wanted, chosen', [
    (RIGHT, 0.1, 'auto', 'gpu'),                    # right and faster
    (RIGHT, 9.0, 'auto', 'cpu'),                    # right but slower
    (RIGHT, 0.8, 'auto', 'cpu'),                    # right, but hardly faster
    (RIGHT, 9.0, 'gpu', 'gpu'),                     # asked for by name
    (RIGHT * 1.1, 0.1, 'auto', 'cpu'),              # wrong numbers
    (RIGHT * 1.1, 0.1, 'gpu', 'cpu'),               # wrong numbers, even when asked for
    (RIGHT * np.nan, 0.1, 'auto', 'cpu'),
    (RuntimeError('device lost'), 0.1, 'gpu', 'cpu'),
    (RIGHT, 0.1, 'cpu', 'cpu'),
])
def test_a_card_is_used_only_when_it_is_right(monkeypatch, output, took, wanted, chosen):
    class Device:
        class device:  # noqa: N801
            metadata = {'Discrete': '1'}
    monkeypatch.setattr(model, 'gpu_devices', lambda: [Device])
    monkeypatch.setattr(model, 'Network', lambda size, folder, threads, device=None:
                        _Fake('gpu', output, took) if device else _Fake('cpu', RIGHT, 1.0))
    assert model.choose(SMALL, Path('.'), 1, wanted).device == chosen


@needs_weights
@pytest.mark.parametrize('name', ['time', 'freq', 'mlp', 'encoder', 'contract', 'fuse0', 'fuse1'])
def test_the_graphs_agree_with_metas_code(name):
    """Each part of the network against PyTorch's result for the same input."""
    with np.load(REFERENCE) as data:
        wanted = data[name]
        seed = int(data['seed'])
    network = model.Network(SMALL, weights.folder(), 4)
    got = model_part(network, name, np.random.default_rng(seed))
    assert model.agreement(wanted, got) > 90


def model_part(network, name, rng):
    """One part run on input made from `rng`, cut down to what the reference keeps."""
    def noise(*shape):
        return rng.standard_normal(shape).astype(np.float32)
    slots, freqs, times, width = 12, network.info['freqs'], network.info['times'], network.info['width']
    if name in ('time', 'freq'):
        tokens = times if name == 'time' else freqs
        cos, sin = model.rotary(slots, tokens, 64)
        return network.run(f'block5_{name}', x=noise(1, slots * tokens, width), cos=cos, sin=sin)[0][:, ::97, ::7]
    if name == 'mlp':
        return network.run('block5_mlp', x=noise(1, 60, width))[0][:, :, ::7]
    if name == 'encoder':
        out = network.run('encoder', spec=noise(1, 4, spec.FFT // 2 + 1, times))
        return np.concatenate([part.ravel()[::9973] for part in out])
    if name == 'contract':
        return network.run('contract', h=noise(freqs, times, width))[0].ravel()[::997]
    level = int(name[-1])
    channels, rows = ((512, 186), (256, 616))[level]
    x = noise(rows, 2 * times, channels)
    cos, sin = model.rotary(2, times, 64)
    x = network._rows(f'fuse{level}_attention', x, (cos, sin), lambda amount: None)
    x = network.run(f'fuse{level}_merge', x=x)[0]
    return network.run(f'fuse{level}_up', x=np.ascontiguousarray(x.transpose(2, 0, 1))[None])[0].ravel()[::997]
