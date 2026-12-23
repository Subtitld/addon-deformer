"""Shared fixtures: test media made by ffmpeg, and a stand-in for the network.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deformer_addon import __main__ as addon  # noqa: E402
from deformer_addon import model, spec, weights  # noqa: E402


def make_media(path: Path, seconds: float, video: bool = True, silent: bool = False) -> Path:
    """A video (or a sound file) of a tone over noise, made by ffmpeg."""
    level = 0 if silent else 1
    inputs = ['-f', 'lavfi', '-i', f'sine=frequency=330:duration={seconds}',
              '-f', 'lavfi', '-i', f'anoisesrc=color=pink:amplitude=0.05:duration={seconds}']
    graph = ['-filter_complex', f'[0:a][1:a]amix=inputs=2:normalize=0,volume={level},'
                                'aformat=channel_layouts=stereo[a]', '-map', '[a]']
    if video:
        inputs += ['-f', 'lavfi', '-i', f'color=c=black:s=64x64:r=10:d={seconds}']
        graph += ['-map', '2:v', '-c:v', 'mpeg4']
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', *inputs, *graph, '-ar', '48000', str(path)],
                   check=True)
    return path


class FakeNetwork:
    """Gives back its input as the voice: the adding up must then rebuild the mix."""

    device = 'cpu'

    def __init__(self):
        self.loads, self.calls, self.on_call, self.asked = 0, 0, None, None

    def choose(self, size, folder, threads, device='auto'):
        self.loads += 1
        self.asked = (size.name, device, threads)
        return self

    def load(self):
        pass

    def voice(self, window, cancel, progress):
        self.calls += 1
        if self.on_call is not None:
            self.on_call(self.calls)
        progress(0.5)
        return window.copy()


@pytest.fixture
def fake(monkeypatch, tmp_path):
    network = FakeNetwork()
    monkeypatch.setattr(model, 'choose', network.choose)
    monkeypatch.setattr(weights, 'present', lambda size: True)
    monkeypatch.setattr(addon.threads, 'keep_to_performance_cores', lambda: [])
    monkeypatch.setattr(addon, '_loaded', None)
    monkeypatch.setattr(addon, '_loaded_as', None)
    monkeypatch.setenv('SUBTITLD_TEMP_DIR', str(tmp_path))
    for key in ('MODEL', 'DEVICE', 'THREADS', 'MODEL_DIR'):
        monkeypatch.delenv(f'{spec.ENV_PREFIX}_{key}', raising=False)
    return network


@pytest.fixture
def run(fake, monkeypatch):
    """run(params) -> frames: one audio.separate request through the handler."""
    frames: list[dict] = []
    monkeypatch.setattr(addon, '_emit', frames.append)

    def _run(params: dict, state=None):
        frames.clear()
        addon._handle_separate(state or addon._Request('req-1'), params)
        return list(frames)
    return _run
