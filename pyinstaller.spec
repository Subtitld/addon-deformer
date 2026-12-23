# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Subtitld DeFormer add-on.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

Produces `dist/deformer-addon/` (launcher + `_internal/`): ONNX Runtime, numpy,
its WebGPU provider, the add-on and DeFormer's graphs (models/, under 2 MB;
the weights are downloaded).
The release step copies the folder to `bin/` inside the archive, next to
manifest.json.

    pyinstaller pyinstaller.spec --noconfirm
    dist/deformer-addon/deformer-addon --self-test
"""

# ruff: noqa: F821  # PyInstaller injects Analysis/PYZ/EXE/COLLECT at runtime.

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

SPEC_ROOT = Path(SPECPATH).resolve()
PACKAGE = SPEC_ROOT / 'deformer_addon'


# ---------------------------------------------------------------------------
# libexpat sanity check (from addon-whispercpp).
#
# PyInstaller bundles whatever expat it resolved on the build host, for
# CPython's pyexpat. If that host has an OLD expat shadowing the distro one
# (for example a hand-built 2.5.0 in /usr/local/lib), the frozen binary dies
# before reaching Python:
#     Failed to load libpython3.x.so: undefined symbol: XML_SetReparseDeferralEnabled
# So verify the bundled copy exports the symbol libpython needs, and substitute
# a known-good system copy if it does not.
# ---------------------------------------------------------------------------
_EXPAT_SYMBOL = 'XML_SetReparseDeferralEnabled'


def _exports_symbol(path: str, symbol: str) -> bool:
    try:
        out = subprocess.run(['nm', '-D', '--defined-only', path],
                             capture_output=True, text=True, timeout=30)
        return symbol in out.stdout
    except Exception:
        return True  # no nm (macOS/Windows): assume fine rather than break the build


def _fix_libexpat(entries):
    if not sys.platform.startswith('linux'):
        return entries
    out = []
    for entry in entries:
        name = entry[0] if entry else ''
        src = entry[1] if len(entry) > 1 else ''
        if not os.path.basename(name).startswith('libexpat.so') or _exports_symbol(src, _EXPAT_SYMBOL):
            out.append(entry)
            continue
        for cand in ('/usr/lib/x86_64-linux-gnu/libexpat.so.1', '/usr/lib64/libexpat.so.1',
                     '/lib/x86_64-linux-gnu/libexpat.so.1'):
            if os.path.exists(cand) and _exports_symbol(cand, _EXPAT_SYMBOL):
                print(f'WARNING: {src} lacks {_EXPAT_SYMBOL}; substituting {cand}')
                out.append((name, cand) + tuple(entry[2:]))
                break
        else:
            print(f'ERROR: bundled libexpat lacks {_EXPAT_SYMBOL}; the frozen binary will not start.')
            out.append(entry)
    return out


a = Analysis(
    [str(PACKAGE / '__main__.py')],
    pathex=[str(SPEC_ROOT)],
    # The WebGPU provider: a library loaded by path, on Windows with the shader
    # compiler next to it.
    binaries=collect_dynamic_libs('onnxruntime_ep_webgpu'),
    datas=[(str(path), f'models/{path.parent.name}') for path in sorted((SPEC_ROOT / 'models').glob('*/*'))
           if path.suffix in ('.onnx', '.json')],
    # Imported inside functions, so the handshake does not wait for ONNX Runtime.
    hiddenimports=['onnxruntime_ep_webgpu'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'torch', 'scipy', 'matplotlib', 'pandas', 'IPython', 'PIL',
        'PySide6', 'PyQt6', 'PyQt5', 'tkinter', 'Tkinter', '_tkinter',
        'pytest', '_pytest', 'pluggy', 'iniconfig', 'setuptools', 'pkg_resources',
        'unittest', 'pydoc_data',
        # Standard modules the add-on never calls, reached only through
        # optional imports. Each would bring a native library, and with it a
        # licence to ship. ssl and hashlib stay, for the download.
        'bz2', '_bz2', 'lzma', '_lzma', 'compression', '_zstd',
        'sqlite3', '_sqlite3', 'decimal', '_decimal',
        'readline', 'curses', '_curses', '_curses_panel',
        # ONNX Runtime's tools, not its runtime: only onnxruntime.capi runs.
        'sympy', 'mpmath', 'coloredlogs', 'humanfriendly', 'flatbuffers', 'onnx',
        'google.protobuf', 'onnxruntime.tools', 'onnxruntime.transformers',
        'onnxruntime.quantization', 'onnxruntime.backend', 'onnxruntime.training',
    ],
    noarchive=False,
)

a.binaries = _fix_libexpat(a.binaries)
a.binaries = [entry for entry in a.binaries if not os.path.basename(entry[0]).startswith('libmvec.so')]

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='deformer-addon',
    debug=False,
    bootloader_ignore_signals=False,
    # strip=False: stripping saves little and breaks macOS code signatures.
    strip=False,
    upx=False,
    console=True,  # stdio is the protocol channel
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='deformer-addon',
)
