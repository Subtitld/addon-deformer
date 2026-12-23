"""One separation: the video's sound in, the voice and the background out.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

1. ffmpeg decodes the first audio track of the input (a video or a sound
   file) to raw float samples, 44.1 kHz stereo, into the request's scratch
   folder.
2. DeFormer runs on it in windows of four seconds, each covering again the
   last spec.OVERLAP of the one before, and they are added up under a Hann
   window, as Meta's own Separator does. A silent window is not run.
3. ffmpeg writes the voice, and the mix minus the voice as the background,
   both 48 kHz mono FLAC, as Subtitld's own separator does.

Memory does not grow with the length of the video. The scratch folder holds
the decoded mix and the voice: about 42 MB a minute.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import spec
from .errors import Cancelled, Failed

OUTPUT_RATE = 48000
_FLOAT = 4


def find_ffmpeg() -> str | None:
    for name in ('SUBTITLD_FFMPEG_EXECUTABLE', 'FFMPEG_EXECUTABLE'):
        candidate = (os.environ.get(name) or '').strip()
        if candidate and (os.path.isfile(candidate) or shutil.which(candidate)):
            return candidate
    return shutil.which('ffmpeg')


def _no_window_startupinfo():
    """Keep ffmpeg from flashing a console window on Windows GUI hosts."""
    if sys.platform != 'win32':
        return None
    si = subprocess.STARTUPINFO()  # type: ignore[attr-defined]
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # type: ignore[attr-defined]
    si.wShowWindow = subprocess.SW_HIDE  # type: ignore[attr-defined]
    return si


def _child_env() -> dict | None:
    """Environment for ffmpeg, or None to inherit ours unchanged.

    The frozen Linux bootloader prepends the bundle's `_internal/` to
    LD_LIBRARY_PATH, and a system ffmpeg that inherits it loads the bundle's
    libraries instead of its own. PyInstaller saves the host value in
    LD_LIBRARY_PATH_ORIG, so restore it for the child.
    """
    if not (getattr(sys, 'frozen', False) and sys.platform.startswith('linux')):
        return None
    env = dict(os.environ)
    original = env.get('LD_LIBRARY_PATH_ORIG')
    if original is not None:
        env['LD_LIBRARY_PATH'] = original
    else:
        env.pop('LD_LIBRARY_PATH', None)
    return env


# Haiku's fork() fails with "Out of memory" once the model has run (it
# reserves room to copy what it wrote), and its posix_spawn forks too as soon
# as it has file actions to carry out; the encode comes after the model. So on
# Haiku a shell is spawned with none, sets up ffmpeg's files itself and becomes
# ffmpeg.
HAIKU = sys.platform.startswith('haiku')
_HAIKU_SCRIPT = 'err=$1; shift; exec "$@" </dev/null >/dev/null 2>"$err"'


def _ffmpeg_haiku(command: list[str], cancel: Callable[[], bool]) -> tuple[int, str]:
    """Run `command` to the end (Haiku): its exit code and what it wrote on stderr."""
    with tempfile.TemporaryDirectory(prefix='ffmpeg-') as folder:
        err = os.path.join(folder, 'errors.txt')
        pid = os.posix_spawn('/bin/sh', ['sh', '-c', _HAIKU_SCRIPT, 'sh', err, *command], os.environ)
        try:
            while True:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    break
                if cancel():
                    raise Cancelled()
                time.sleep(0.1)
        except BaseException:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise
        errors = Path(err).read_text(encoding='utf-8', errors='replace').strip() if os.path.exists(err) else ''
    return os.waitstatus_to_exitcode(status), errors


def _ffmpeg(args: list[str], cancel: Callable[[], bool], what: str) -> None:
    """Run ffmpeg to the end, killing it on a cancel. Raises Failed with its last lines."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise Failed('ffmpeg was not found. Subtitld passes the one it uses; set FFMPEG_EXECUTABLE otherwise.')
    if HAIKU:
        command = [shutil.which(ffmpeg) or ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', *args]
        returncode, errors = _ffmpeg_haiku(command, cancel)
        if returncode != 0:
            tail = ' / '.join(errors.splitlines()[-3:]) or f'exit {returncode}'
            raise Failed(f'{what}: {tail}')
        return
    process = subprocess.Popen([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', *args],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               env=_child_env(), startupinfo=_no_window_startupinfo())
    try:
        while process.poll() is None:
            if cancel():
                process.kill()
                process.wait()
                raise Cancelled()
            time.sleep(0.1)
        errors = process.stderr.read().decode('utf-8', 'replace').strip()
    finally:
        process.stderr.close()
    if process.returncode != 0:
        tail = ' / '.join(errors.splitlines()[-3:]) or f'exit {process.returncode}'
        raise Failed(f'{what}: {tail}')


def decode(input_path: str, out: Path, cancel: Callable[[], bool]) -> int:
    """The first audio track of `input_path` as raw float32 at spec.RATE x spec.CHANNELS. Returns frames."""
    _ffmpeg(['-i', input_path, '-vn', '-sn', '-dn', '-map', '0:a:0', '-ac', str(spec.CHANNELS),
             '-ar', str(spec.RATE), '-f', 'f32le', '-c:a', 'pcm_f32le', str(out)],
            cancel, f'Could not read the sound of {Path(input_path).name}')
    frames = out.stat().st_size // (_FLOAT * spec.CHANNELS) if out.is_file() else 0
    if frames == 0:
        raise Failed(f'{Path(input_path).name} has no sound to separate.')
    return frames


def starts(frames: int, window: int = spec.SEGMENT, overlap: float = spec.OVERLAP) -> list[int]:
    """Where each window starts; the last one ends with the sound."""
    hop = max(1, round(window * (1 - overlap)))
    out = list(range(0, max(frames - window, 0) + 1, hop))
    if out[-1] + window < frames:
        out.append(frames - window)
    return out


def _fade(window: int) -> np.ndarray:
    """A Hann window that never quite reaches zero: the ends of the sound lie under one window's edge."""
    return np.maximum(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(window) / window), 1e-2).astype(np.float32)


def voice(separate: Callable[[np.ndarray, Callable[[float], None]], np.ndarray], mix: Path, frames: int, out: Path,
          cancel: Callable[[], bool], progress: Callable[[float], None]) -> int:
    """The voice for the whole of `mix` into `out` (raw float32). Returns how many windows the network ran on.

    `separate(window, progress)` gives the voice of one [2, SEGMENT] window.
    """
    window, channels = spec.SEGMENT, spec.CHANNELS
    fade = _fade(window)
    total = np.zeros((channels, window), np.float32)     # what is added up so far, from `base` on
    weight = np.zeros(window, np.float32)
    places, ran = starts(frames), 0
    with mix.open('rb') as source, out.open('wb') as sink:
        def write(count: int) -> None:
            done = total[:, :count] / np.maximum(weight[:count], 1e-8)
            sink.write(np.ascontiguousarray(done.T).astype('<f4').tobytes())

        for index, start in enumerate(places):
            if cancel():
                raise Cancelled()
            source.seek(start * channels * _FLOAT)
            raw = np.frombuffer(source.read(window * channels * _FLOAT), dtype='<f4').reshape(-1, channels).T
            piece = np.zeros((channels, window), np.float32)
            piece[:, :raw.shape[1]] = raw
            if np.abs(piece).max() > spec.SILENCE:
                got = separate(piece, lambda share, index=index: progress((index + share) / len(places)))
                total += got * fade
                ran += 1
            weight += fade
            progress((index + 1) / len(places))
            if index + 1 < len(places):
                # Nothing after this window touches what lies before the next one.
                ready = places[index + 1] - start
                write(ready)
                total[:, :-ready], total[:, -ready:] = total[:, ready:].copy(), 0
                weight[:-ready], weight[-ready:] = weight[ready:].copy(), 0
            else:
                write(min(window, frames - start))
    return ran


def _pan(gains: str) -> str:
    return f'pan=mono|c0={gains},aresample={OUTPUT_RATE}'


def encode(mix: Path, voice_raw: Path, vocals: Path, background: Path, cancel: Callable[[], bool]) -> None:
    """The voice, and the mix minus the voice, as 48 kHz mono FLAC."""
    raw = ['-f', 'f32le', '-ar', str(spec.RATE), '-ac', str(spec.CHANNELS)]
    speech, rest = '0.5*c2+0.5*c3', '0.5*c0+0.5*c1-0.5*c2-0.5*c3'
    graph = (f'[0:a][1:a]amerge=inputs=2,asplit=2[a][b];'
             f'[a]{_pan(speech)}[voice];[b]{_pan(rest)}[background]')
    flac = ['-c:a', 'flac', '-sample_fmt', 's16', '-f', 'flac']
    _ffmpeg([*raw, '-i', str(mix), *raw, '-i', str(voice_raw), '-filter_complex', graph,
             '-map', '[voice]', *flac, str(vocals), '-map', '[background]', *flac, str(background)],
            cancel, 'Could not write the separated sound')
