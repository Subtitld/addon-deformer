"""audio.separate through the request handler and the frame loop, with a stand-in for the network.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import io
import json

import pytest
from conftest import make_media

from deformer_addon import ADDON_ID, spec, weights
from deformer_addon import __main__ as addon
from deformer_addon.errors import DownloadError


def _terminal(frames):
    final = [f for f in frames if f['type'] in ('result', 'error')]
    assert len(final) == 1, frames
    return final[0]


def test_missing_paths_are_refused(run, tmp_path):
    assert _terminal(run({}))['code'] == 'bad_params'
    assert _terminal(run({'input_path': str(tmp_path / 'no.mkv'), 'output_dir': str(tmp_path)}))['code'] == 'bad_params'
    video = tmp_path / 'there.mkv'
    video.write_bytes(b'x')
    assert _terminal(run({'input_path': str(video)}))['code'] == 'bad_params'
    assert _terminal(run({'input_path': str(video), 'output_dir': str(tmp_path / 'o')}))['code'] == 'bad_params'


def test_separates_a_video_into_two_files(run, fake, tmp_path):
    video, out = make_media(tmp_path / 'clip.mkv', 1.5), tmp_path / 'out'
    frames = run({'input_path': str(video), 'output_dir': str(out), 'options': {}})
    final = _terminal(frames)
    assert final['type'] == 'result', final
    names = {kind: f'clip_{ADDON_ID}_{kind}.flac' for kind in ('vocals', 'background')}
    assert final['data'] == {kind: str(out / name) for kind, name in names.items()}
    assert sorted(p.name for p in out.iterdir()) == sorted(names.values())
    values = [f['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values) and values[-1] == 1.0
    assert fake.asked[:2] == ('small', 'auto') and fake.asked[2] >= 1
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(f'{ADDON_ID}-')], 'the scratch folder stays'


def test_the_network_is_loaded_once_and_again_for_other_options(run, fake, tmp_path):
    video = make_media(tmp_path / 'clip.mkv', 0.5)
    for options in ({}, {}, {'threads': 3}, {'threads': 3, 'model': 'medium', 'device': 'cpu'}):
        assert _terminal(run({'input_path': str(video), 'output_dir': str(tmp_path / 'o'),
                              'options': options}))['type'] == 'result'
    assert fake.loads == 3 and fake.asked == ('medium', 'cpu', 3)


def test_a_cancel_leaves_no_files(run, fake, tmp_path):
    video, out = make_media(tmp_path / 'clip.mkv', 9), tmp_path / 'out'
    state = addon._Request('req-1')
    fake.on_call = lambda calls: state.cancel.set() if calls == 2 else None
    assert _terminal(run({'input_path': str(video), 'output_dir': str(out)}, state))['code'] == 'cancelled'
    assert fake.calls == 2 and list(out.iterdir()) == []


def test_a_failing_network_is_one_error(run, fake, tmp_path):
    def broken(calls):
        raise RuntimeError('boom')
    fake.on_call = broken
    video = make_media(tmp_path / 'clip.mkv', 0.5)
    final = _terminal(run({'input_path': str(video), 'output_dir': str(tmp_path / 'out')}))
    assert final['code'] == 'internal' and 'boom' in final['message']


def test_a_download_failure_is_retryable(run, monkeypatch, tmp_path):
    def offline(size, progress, cancel):
        raise DownloadError('no network')
    monkeypatch.setattr(weights, 'present', lambda size: False)
    monkeypatch.setattr(weights, 'ensure', offline)
    video = make_media(tmp_path / 'clip.mkv', 0.5)
    final = _terminal(run({'input_path': str(video), 'output_dir': str(tmp_path / 'out')}))
    assert final['code'] == 'network_unavailable' and final['retryable'] is True


def test_options_come_from_the_request_or_the_environment(monkeypatch):
    monkeypatch.delenv('DEFORMER_THREADS', raising=False)
    assert [addon._threads({'threads': v}) for v in ('', '6', 1000, 'many')] == [0, 6, 256, 0]
    monkeypatch.setenv('DEFORMER_THREADS', '5')
    assert addon._threads({}) == 5 and addon._threads({'threads': 2}) == 2
    monkeypatch.setenv('DEFORMER_MODEL', 'medium')
    sizes = tuple(spec.SIZES)
    assert addon._choice({}, 'model', sizes, 'small') == 'medium'
    assert addon._choice({'model': 'huge'}, 'model', sizes, 'small') == 'small'


def test_time_left():
    assert addon._time_left(5, 0.1) == addon._time_left(100, 0) == addon._time_left(100, 1) == '...'
    assert addon._time_left(60, 0.1) == ', about 9 min left'
    assert addon._time_left(3600, 0.25) == ', about 3.0 h left'
    assert addon._time_left(60, 0.9) == ', less than a minute left'


def test_the_frame_loop_answers_every_request(monkeypatch):
    frames: list[dict] = []
    started = []
    monkeypatch.setattr(addon, '_emit', frames.append)
    monkeypatch.setattr(addon, '_spawn', lambda req_id, target, params: started.append((req_id, params)))
    lines = [{'type': 'ready', 'host': 'test'},
             {'id': 'a', 'type': 'audio.separate', 'params': {'input_path': 'x'}},
             {'id': 'b', 'type': 'audio.separate', 'params': []},
             {'id': 'c', 'type': 'tts.synthesize', 'params': {}},
             {'type': 'cancel', 'target': 'zzz'},
             {'type': 'shutdown'}]
    stream = io.BytesIO(b'not json\n' + b''.join(json.dumps(line).encode() + b'\n' for line in lines))
    monkeypatch.setattr(addon, '_PROTO_IN', stream)
    assert addon._main_loop() == 0
    assert started == [('a', {'input_path': 'x'})]
    assert [(f['id'], f['code']) for f in frames] == [('b', 'bad_params'), ('c', 'bad_params')]


@pytest.mark.parametrize('silent', [False, True])
def test_a_silent_video_does_not_run_the_network(run, fake, tmp_path, silent):
    video = make_media(tmp_path / 'clip.mkv', 1, silent=silent)
    assert _terminal(run({'input_path': str(video), 'output_dir': str(tmp_path / 'o')}))['type'] == 'result'
    assert fake.calls == (0 if silent else 1)
