"""The windows, how they are added up, and the two files.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
from conftest import make_media

from deformer_addon import separate, spec
from deformer_addon.errors import Failed

SEG = spec.SEGMENT


def _never():
    return False


def test_windows_cover_everything_and_end_with_the_sound():
    assert separate.starts(1000) == [0] and separate.starts(SEG) == [0]
    for frames in (SEG + 1, 3 * SEG, 1_234_567):
        starts = separate.starts(frames)
        assert starts[0] == 0 and starts[-1] + SEG == frames
        assert all(0 < b - a <= SEG * (1 - spec.OVERLAP) for a, b in zip(starts, starts[1:]))


@pytest.mark.parametrize('frames', [5000, SEG, SEG + 777, 3 * SEG + 12345])
def test_a_voice_that_is_the_mix_is_rebuilt(tmp_path, frames):
    rng = np.random.default_rng(1)
    mix = rng.uniform(-0.5, 0.5, (frames, 2)).astype('<f4')
    (tmp_path / 'mix').write_bytes(mix.tobytes())
    seen = []
    ran = separate.voice(lambda window, progress: window.copy(), tmp_path / 'mix', frames, tmp_path / 'voice',
                         _never, seen.append)
    got = np.fromfile(tmp_path / 'voice', '<f4').reshape(-1, 2)
    assert got.shape == mix.shape and np.abs(got - mix).max() < 1e-5
    assert ran == len(separate.starts(frames)) and seen[-1] == 1.0


def test_silence_between_sounds_stays_silent(tmp_path):
    mix = np.zeros((5 * SEG, 2), '<f4')
    mix[:SEG // 2] = mix[-SEG // 2:] = 0.25
    (tmp_path / 'mix').write_bytes(mix.tobytes())
    ran = separate.voice(lambda window, progress: window.copy(), tmp_path / 'mix', len(mix), tmp_path / 'voice',
                         _never, lambda share: None)
    assert ran < len(separate.starts(len(mix)))
    assert np.abs(np.fromfile(tmp_path / 'voice', '<f4').reshape(-1, 2) - mix).max() < 1e-5


def _levels(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'f32le', '-'], capture_output=True,
                         check=True).stdout
    return np.frombuffer(raw, '<f4')


def test_the_background_is_the_mix_without_the_voice(tmp_path):
    t = np.arange(spec.RATE) / spec.RATE
    voice = np.repeat(0.3 * np.sin(2 * np.pi * 300 * t)[:, None], 2, 1).astype('<f4')
    rest = np.repeat(0.2 * np.sin(2 * np.pi * 1000 * t)[:, None], 2, 1).astype('<f4')
    (tmp_path / 'mix').write_bytes((voice + rest).tobytes())
    (tmp_path / 'voice').write_bytes(voice.tobytes())
    separate.encode(tmp_path / 'mix', tmp_path / 'voice', tmp_path / 'v.flac', tmp_path / 'b.flac', _never)
    for name, level in (('v', 0.3), ('b', 0.2)):
        got = _levels(tmp_path / f'{name}.flac')
        assert abs(len(got) - 48000) < 50
        assert abs(np.sqrt(np.mean(got[2000:-2000] ** 2)) - level / np.sqrt(2)) < 0.005


def test_decoding(tmp_path):
    frames = separate.decode(str(make_media(tmp_path / 'a.mkv', 1.0)), tmp_path / 'raw', _never)
    assert abs(frames - spec.RATE) < 3000
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=64x64:r=10:d=1', '-c:v', 'mpeg4',
                    str(tmp_path / 'mute.mkv')], check=True)
    with pytest.raises(Failed):
        separate.decode(str(tmp_path / 'mute.mkv'), tmp_path / 'raw2', _never)
