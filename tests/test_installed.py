"""The frozen, installed add-on, through the protocol, on Meta's real weights.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    DEFORMER_TEST_BINARY=/path/to/bin/deformer-addon DEFORMER_MODEL_DIR=/folder/with/deformer_s.pt \
        pytest tests/test_installed.py

DEFORMER_TEST_FULL=1 also separates one window of sound, which takes minutes
on a processor.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import pytest
from conftest import make_media

BINARY = os.environ.get('DEFORMER_TEST_BINARY')
pytestmark = pytest.mark.skipif(not BINARY, reason='DEFORMER_TEST_BINARY is not set')


@pytest.fixture
def addon(tmp_path):
    log = (tmp_path / 'stderr.txt').open('w+')
    process = subprocess.Popen([BINARY], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                               encoding='utf-8', env={**os.environ, 'SUBTITLD_TEMP_DIR': str(tmp_path)})
    process.log = log
    yield process
    process.stdin.close()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
    log.seek(0)
    print(log.read()[-6000:])


def send(process, **frame):
    process.stdin.write(json.dumps(frame) + '\n')
    process.stdin.flush()


def read(process, until):
    while True:
        line = process.stdout.readline()
        assert line, 'the add-on went away'
        frame = json.loads(line)
        if until(frame):
            return frame


def finish(process):
    return read(process, lambda f: f['type'] in ('result', 'error'))


def test_self_test():
    done = subprocess.run([BINARY, '--self-test'], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    print(done.stderr[-3000:])
    report = json.loads(done.stdout.strip().splitlines()[-1])
    print(report)
    assert report['ok'] and report['graphs'] == {'small': 26, 'medium': 44}
    assert report['trial']['small'], 'the network was not tried'
    assert 'gives wrong results' not in done.stderr


def test_hello_errors_and_a_silent_video(addon, tmp_path):
    hello = read(addon, lambda f: True)
    assert hello['type'] == 'hello' and hello['capabilities'] == [{'task': 'audio.separate'}]
    send(addon, id='1', type='audio.separate', params={'input_path': str(tmp_path / 'no.mkv'), 'output_dir': 'x'})
    assert finish(addon)['code'] == 'bad_params'
    video = make_media(tmp_path / 'quiet.mkv', 6, silent=True)
    send(addon, id='2', type='audio.separate', params={'input_path': str(video), 'output_dir': str(tmp_path / 'o')})
    final = finish(addon)
    assert final['type'] == 'result', final
    assert all(os.path.getsize(final['data'][kind]) > 0 for kind in ('vocals', 'background'))
    send(addon, type='shutdown')
    assert addon.wait(timeout=15) == 0


def test_cancel(addon, tmp_path):
    video = make_media(tmp_path / 'clip.mkv', 6)
    send(addon, id='1', type='audio.separate', params={'input_path': str(video), 'output_dir': str(tmp_path / 'o')})
    read(addon, lambda f: f['type'] == 'progress' and f['message'].startswith('Separating'))
    started = time.monotonic()
    send(addon, type='cancel', target='1')
    assert finish(addon)['code'] == 'cancelled'
    assert time.monotonic() - started < 90
    assert os.listdir(tmp_path / 'o') == []


if os.environ.get('DEFORMER_TEST_FULL'):
    def test_a_real_separation(addon, tmp_path):
        """One window. A tone over noise is no voice: nearly all of it must land in the background."""
        import numpy as np
        video = make_media(tmp_path / 'clip.mkv', 3)
        started = time.monotonic()
        send(addon, id='1', type='audio.separate', params={'input_path': str(video),
                                                           'output_dir': str(tmp_path / 'o')})
        final = finish(addon)
        assert final['type'] == 'result', final
        level = {}
        for kind, path in final['data'].items():
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-'], capture_output=True,
                                 check=True).stdout
            samples = np.frombuffer(raw, '<f4')
            assert abs(len(samples) - 3 * 48000) < 2000 and np.isfinite(samples).all()
            level[kind] = float(np.sqrt(np.mean(samples ** 2)))
        print(f'{time.monotonic() - started:.0f} s', level)
        assert level['background'] > 5 * level['vocals']
