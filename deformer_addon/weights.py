"""Meta's checkpoints: fetched once, checked, kept in the host's model cache.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

From Hugging Face at a pinned revision into $SUBTITLD_MODELS_DIR/deformer/. An
interrupted download resumes. $HF_ENDPOINT points it at a mirror;
$DEFORMER_MODEL_DIR at a folder that already holds the files, which is then
used as it is.
"""

from __future__ import annotations

import hashlib
import logging
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import ADDON_ID, __version__, spec
from .errors import Cancelled, DownloadError

log = logging.getLogger(f'{ADDON_ID}_addon.weights')
_CHUNK = 1 << 20


def _user_folder() -> str:
    return (os.environ.get(f'{spec.ENV_PREFIX}_MODEL_DIR') or '').strip()


def folder() -> Path:
    if _user_folder():
        return Path(os.path.expanduser(_user_folder()))
    base = (os.environ.get('SUBTITLD_MODELS_DIR') or '').strip()
    root = Path(os.path.expanduser(base)) if base else Path.home() / '.cache' / 'subtitld' / 'models'
    return root / ADDON_ID


def present(size: spec.Size) -> bool:
    """True when the checkpoint is there, whole. It only gets its name once its sha256 matched."""
    path = folder() / size.file
    return path.is_file() and path.stat().st_size == size.bytes


def _ssl_context() -> ssl.SSLContext:
    # tls.configure_ca_bundle() has set SSL_CERT_FILE for the frozen Linux and
    # macOS builds; elsewhere this is the platform's own trust store.
    return ssl.create_default_context()


def _sha256(path: Path, cancel: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK * 8):
            if cancel():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, size: int, sha256: str,
           on_bytes: Callable[[int], None], cancel: Callable[[], bool]) -> None:
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {'User-Agent': f'subtitld-{ADDON_ID}-addon/{__version__}'}
        if have:
            headers['Range'] = f'bytes={have}-'
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
                if have and response.status != 206:
                    have = 0  # the server ignored the range: start over
                on_bytes(have)
                with part.open('ab' if have else 'wb') as out:
                    while chunk := response.read(_CHUNK):
                        if cancel():
                            raise Cancelled()
                        out.write(chunk)
                        on_bytes(len(chunk))
        except urllib.error.HTTPError as exc:
            raise DownloadError(f'{dest.name}: HTTP {exc.code} from {url}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DownloadError(f'{dest.name}: {getattr(exc, "reason", exc)}') from exc
    got = part.stat().st_size
    if got != size:
        raise DownloadError(f'{dest.name}: got {got:,} bytes, expected {size:,}. Try again to resume.')
    if _sha256(part, cancel) != sha256:
        part.unlink()
        raise DownloadError(f'{dest.name} does not match its pinned sha256; the download was discarded.')
    os.replace(part, dest)


def ensure(size: spec.Size, progress: Callable[[int, int], None], cancel: Callable[[], bool]) -> Path:
    """The folder with the checkpoint in it, downloaded if it was not. `progress(done, total)` is in bytes."""
    where = folder()
    if present(size):
        return where
    if _user_folder():
        raise DownloadError(f'{spec.ENV_PREFIX}_MODEL_DIR={where} has no whole {size.file}')
    where.mkdir(parents=True, exist_ok=True)
    endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
    done = 0

    def on_bytes(count: int) -> None:
        nonlocal done
        done += count
        progress(min(done, size.bytes), size.bytes)

    url = f'{endpoint}/{spec.REPO}/resolve/{spec.REVISION}/{size.file}'
    log.info('fetching %s (%s bytes)', url, f'{size.bytes:,}')
    _fetch(url, where / size.file, size.bytes, size.sha256, on_bytes, cancel)
    return where
