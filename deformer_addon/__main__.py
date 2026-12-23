"""DeFormer add-on for Subtitld: JSON-line protocol entry point.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

What this add-on is
-------------------
Serves `audio.separate`: the sound of a video split into the voice and the
background with Meta's DeFormer, run by ONNX Runtime on the graphics card or
the processor (see model.py and separate.py). Nothing leaves the machine;
Meta's checkpoint is downloaded once, on the first separation.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:deformer]` and surfaces.

    request   {input_path, output_dir, options}
    progress  {value, message}
    result    {vocals, background}: two 48 kHz mono FLAC files in output_dir

Options
-------
model (small, medium), device (auto, gpu, cpu) and threads, from the request's
`options` or, as the host sets them from Configure, DEFORMER_MODEL,
DEFORMER_DEVICE and DEFORMER_THREADS.

Limits
------
One separation at a time; a second waits for the first. A cancel stops it
within a step of the network, or stops the download, which resumes on the next
request.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

from deformer_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from deformer_addon import model, separate, spec, threads, tls, weights
from deformer_addon.errors import Cancelled, DownloadError, Failed

ADDON_VERSION = __version__
TASK = 'audio.separate'

ERR_MODEL_MISSING = 'model_missing'
ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_OOM = 'oom'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'

log = logging.getLogger(f'{ADDON_ID}_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code (ONNX
    Runtime, a graphics driver) may write to fd 1 directly. Falls back to the
    Python-level swap if the fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _option(options: dict, key: str, default: str) -> str:
    raw = options.get(key)
    if raw in (None, ''):
        raw = os.environ.get(f'{spec.ENV_PREFIX}_{key.upper()}') or default
    return str(raw).strip().lower()


def _choice(options: dict, key: str, allowed, default: str) -> str:
    value = _option(options, key, default)
    if value not in allowed:
        log.warning('%s=%r is not one of %s; using %s', key, value, ', '.join(allowed), default)
        return default
    return value


def _threads(options: dict) -> int:
    raw = _option(options, 'threads', '0')
    try:
        return max(0, min(256, int(float(raw))))
    except (ValueError, OverflowError):
        log.warning('threads=%r is not a number; picking the cores', raw)
        return 0


# ---------------------------------------------------------------------------
# The model: loaded on first use, shared by every request
# ---------------------------------------------------------------------------
_loaded: model.Network | None = None
_loaded_as: tuple | None = None
_model_lock = threading.Lock()   # held for the whole separation: one at a time


def _load_model(state: '_Request', size: spec.Size, device: str, count: int) -> model.Network:
    """Download (once) and load. The caller holds _model_lock."""
    global _loaded, _loaded_as
    if _loaded is not None and _loaded_as == (size.name, device, count):
        return _loaded
    _loaded = _loaded_as = None
    if not weights.present(size):
        last = [0.0]

        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if now - last[0] < 1.0 and done < total:
                return
            last[0] = now
            _emit_progress(state.req_id, 0.02 + 0.06 * (done / total if total else 1.0),
                           f'Downloading {spec.MODEL_NAME}, once: {done / 1e6:.0f} of {total / 1e6:.0f} MB')

        try:
            weights.ensure(size, progress, state.cancel.is_set)
        except DownloadError as exc:
            raise _AddonError(ERR_NETWORK, f'Could not download {spec.MODEL_NAME}: {exc}', retryable=True) from exc
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                raise _AddonError(ERR_DISK_FULL, f'Out of disk space downloading {spec.MODEL_NAME} to '
                                                 f'{weights.folder()} (it needs {size.bytes / 1e6:.0f} MB).') from exc
            raise
    _emit_progress(state.req_id, 0.08, f'Loading {spec.MODEL_NAME}...')
    started = time.monotonic()
    used = count
    if not used:
        used = threads.default_threads()
        threads.keep_to_performance_cores()
    network = model.choose(size, weights.folder(), used, device)
    network.load()
    log.info('%s (%s) loaded in %.1f s, on the %s, %d threads', spec.MODEL_NAME, size.name,
             time.monotonic() - started, 'graphics card' if network.device == 'gpu' else 'processor', used)
    _loaded, _loaded_as = network, (size.name, device, count)
    return network


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
def _time_left(spent: float, share: float) -> str:
    """'...', and once there is something to go by, how much longer."""
    if spent < 20 or share <= 0.0 or share >= 1.0:
        return '...'
    minutes = spent * (1 - share) / share / 60
    if minutes < 1:
        return ', less than a minute left'
    if minutes < 90:
        return f', about {minutes:.0f} min left'
    return f', about {minutes / 60:.1f} h left'


class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _handle_separate(state: _Request, params: dict) -> None:
    req_id = state.req_id
    input_path = params.get('input_path')
    output_dir = params.get('output_dir')
    options = params.get('options') if isinstance(params.get('options'), dict) else {}
    if not isinstance(input_path, str) or not input_path.strip():
        _emit_error(req_id, ERR_BAD_PARAMS, 'input_path is required')
        return
    if not os.path.isfile(input_path):
        _emit_error(req_id, ERR_BAD_PARAMS, f'The file to separate is missing: {input_path}')
        return
    if not isinstance(output_dir, str) or not output_dir.strip():
        _emit_error(req_id, ERR_BAD_PARAMS, 'output_dir is required')
        return
    size = spec.SIZES[_choice(options, 'model', tuple(spec.SIZES), spec.DEFAULT_SIZE)]
    device = _choice(options, 'device', ('auto', 'gpu', 'cpu'), 'auto')
    count = _threads(options)

    out_dir = Path(output_dir)
    stem = f'{Path(input_path).stem}_{ADDON_ID}'
    vocals, background = out_dir / f'{stem}_vocals.flac', out_dir / f'{stem}_background.flac'
    parts = [vocals.with_name(vocals.name + '.part'), background.with_name(background.name + '.part')]
    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    scratch = None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=f'{ADDON_ID}-', dir=os.environ.get('SUBTITLD_TEMP_DIR') or None))
        cancelled = state.cancel.is_set
        _emit_progress(req_id, 0.0, 'Reading the sound...')
        mix = scratch / 'mix.raw'
        frames = separate.decode(input_path, mix, cancelled)
        seconds = frames / spec.RATE
        _emit_progress(req_id, 0.02, f'Waiting for {spec.MODEL_NAME}...')
        with _model_lock:
            if cancelled():
                raise Cancelled()
            network = _load_model(state, size, device, count)
            log.info('separate %s: %s, %.1f s of sound', req_id, Path(input_path).name, seconds)
            started = time.monotonic()
            shown = [0.0, 0.0]          # the value and the time of the last progress frame

            def on_share(share: float) -> None:
                now = time.monotonic()
                value = 0.1 + 0.86 * share
                if share < 1.0 and value - shown[0] < 0.01 and now - shown[1] < 2.0:
                    return
                shown[:] = value, now
                _emit_progress(req_id, value, 'Separating the voice' + _time_left(now - started, share))

            ran = separate.voice(lambda window, progress: network.voice(window, cancelled, progress),
                                 mix, frames, scratch / 'voice.raw', cancelled, on_share)
            took = time.monotonic() - started
        _emit_progress(req_id, 0.96, 'Writing the voice and the background...')
        separate.encode(mix, scratch / 'voice.raw', parts[0], parts[1], cancelled)
        os.replace(parts[0], vocals)
        os.replace(parts[1], background)
        log.info('separate %s: %.1f s of sound in %.1f s (real-time factor %.2f), %d windows run', req_id, seconds,
                 took, took / seconds if seconds else 0.0, ran)
        outcome = ('result', {'vocals': str(vocals), 'background': str(background)})
    except Cancelled:
        log.info('separate %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except Failed as exc:
        log.warning('separate %s failed: %s', req_id, exc)
        outcome = ('error', ERR_BAD_PARAMS, str(exc), False)
    except _AddonError as exc:
        log.warning('separate %s failed: [%s] %s', req_id, exc.code, exc.message)
        outcome = ('error', exc.code, exc.message, exc.retryable)
    except MemoryError:
        outcome = ('error', ERR_OOM, f'Out of memory. {spec.MODEL_NAME} needs about {size.ram_gb:g} GB free.', False)
    except OSError as exc:
        log.exception('separate %s failed', req_id)
        if exc.errno == errno.ENOSPC:
            outcome = ('error', ERR_DISK_FULL, f'Out of disk space: {exc}', False)
        else:
            outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('separate %s failed', req_id)
        if 'out of memory' in str(exc).lower():
            outcome = ('error', ERR_OOM, f'Out of memory: {exc}', False)
        else:
            outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        for part in parts:
            try:
                part.unlink()
            except OSError:
                pass

    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'{ADDON_ID}-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{'task': TASK}],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == TASK:
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('%s without id', TASK)
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_separate, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Exercise what the frozen bundle needs to separate, short of a video.

    Loads ONNX Runtime and, where it is shipped, the graphics card provider;
    checks every graph of both sizes is there; when a checkpoint is already
    downloaded, runs a step of the network on it; and makes the TLS context a
    download uses. A library or module left out of the bundle then fails the
    build instead of the user's first separation.
    """
    import ssl

    import numpy
    import onnxruntime

    report = {
        'ok': True, 'version': ADDON_VERSION, 'numpy': numpy.__version__, 'onnxruntime': onnxruntime.__version__,
        'openssl': ssl.OPENSSL_VERSION, 'threads': threads.default_threads(),
        'gpus': [dict(d.device.metadata) for d in model.gpu_devices()], 'graphs': {}, 'trial': {},
    }
    try:
        import onnxruntime_ep_webgpu
        report['webgpu'] = os.path.basename(onnxruntime_ep_webgpu.get_library_path())
    except ImportError:
        report['webgpu'] = None
    for name, size in spec.SIZES.items():
        folder = model.graphs_dir() / name
        info = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
        graphs = len(list(folder.glob('*.onnx')))
        if info['checkpoint'] != size.file or graphs != 3 * info['blocks'] + 8:
            raise SystemExit(f'{folder} is not whole: {graphs} graphs for {info}')
        report['graphs'][name] = graphs
        if weights.present(size):
            chosen = model.choose(size, weights.folder(), threads.default_threads())
            report['trial'][name] = [chosen.device, round(chosen.trial()[1], 3)]
    weights._ssl_context()
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'{ADDON_ID}-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(os.environ.get(f'{spec.ENV_PREFIX}_ADDON_LOG_LEVEL') or 'INFO').strip().upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('%s-addon %s on %s %s, python %s', ADDON_ID,
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        stopped = _stop_workers()
    if not stopped:
        # A worker is still inside ONNX Runtime (a step, or loading the model).
        # Normal teardown could free what it is using, so leave without it.
        log.warning('a separation is still running; exiting without cleanup')
        try:
            sys.stderr.flush()
        finally:
            os._exit(rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
