"""The download: a pinned file, resumed after an interruption, refused when it does not check out.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from deformer_addon import spec, weights
from deformer_addon.errors import Cancelled, DownloadError

DATA = bytes(range(256)) * 9000
SIZE = spec.Size('test', 'test.pt', len(DATA), hashlib.sha256(DATA).hexdigest(), 1)


class _Hub(BaseHTTPRequestHandler):
    served: dict[str, bytes] = {}
    ignore_range = False
    requests: list[tuple[str, str | None]] = []

    def do_GET(self):  # noqa: N802
        prefix = f'/{spec.REPO}/resolve/{spec.REVISION}/'
        path = self.path[len(prefix):] if self.path.startswith(prefix) else None
        data = self.served.get(path)
        self.requests.append((path, self.headers.get('Range')))
        if data is None:
            self.send_error(404)
            return
        start = 0
        wanted = self.headers.get('Range')
        if wanted and not self.ignore_range:
            start = int(wanted.split('=', 1)[1].split('-', 1)[0])
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{len(data) - 1}/{len(data)}')
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def hub(monkeypatch, tmp_path):
    _Hub.served, _Hub.ignore_range, _Hub.requests = {SIZE.file: DATA}, False, []
    server = ThreadingHTTPServer(('127.0.0.1', 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('HF_ENDPOINT', f'http://127.0.0.1:{server.server_address[1]}')
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    monkeypatch.delenv('DEFORMER_MODEL_DIR', raising=False)
    (tmp_path / 'deformer').mkdir()
    yield tmp_path / 'deformer'
    server.shutdown()


def _never():
    return False


def test_downloads_once(hub):
    seen = []
    assert weights.ensure(SIZE, lambda done, total: seen.append((done, total)), _never) == hub
    assert (hub / SIZE.file).read_bytes() == DATA and weights.present(SIZE)
    assert seen == sorted(seen) and seen[-1] == (len(DATA), len(DATA))
    _Hub.requests.clear()
    weights.ensure(SIZE, lambda *a: None, _never)
    assert _Hub.requests == []


@pytest.mark.parametrize('ignore', [False, True])
def test_an_interrupted_download_resumes(hub, ignore):
    (hub / 'test.pt.part').write_bytes(DATA[:30000])
    _Hub.ignore_range = ignore
    weights.ensure(SIZE, lambda *a: None, _never)
    assert (hub / SIZE.file).read_bytes() == DATA
    assert _Hub.requests == [(SIZE.file, 'bytes=30000-')]


def test_a_file_that_does_not_match_its_sha256_is_discarded(hub):
    _Hub.served[SIZE.file] = bytes(len(DATA))
    with pytest.raises(DownloadError, match='sha256'):
        weights.ensure(SIZE, lambda *a: None, _never)
    assert list(hub.iterdir()) == [] and not weights.present(SIZE)


def test_a_missing_file_on_the_server_is_an_error(hub):
    _Hub.served = {}
    with pytest.raises(DownloadError, match='HTTP 404'):
        weights.ensure(SIZE, lambda *a: None, _never)


def test_cancel_keeps_what_was_downloaded(hub):
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 1
    with pytest.raises(Cancelled):
        weights.ensure(SIZE, lambda *a: None, cancel)
    assert (hub / 'test.pt.part').stat().st_size > 0 and not weights.present(SIZE)


def test_a_folder_given_by_the_user_is_used_as_it_is(hub, monkeypatch, tmp_path):
    monkeypatch.setenv('DEFORMER_MODEL_DIR', str(tmp_path))
    assert weights.folder() == tmp_path
    with pytest.raises(DownloadError, match='no whole test.pt'):
        weights.ensure(SIZE, lambda *a: None, _never)
    (tmp_path / SIZE.file).write_bytes(DATA)
    assert weights.ensure(SIZE, lambda *a: None, _never) == tmp_path and _Hub.requests == []
