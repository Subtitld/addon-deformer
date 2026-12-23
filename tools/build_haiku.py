"""Build the Haiku release zip.

    python3 tools/build_haiku.py

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

On Linux, macOS and Windows the release workflow freezes the add-on with
PyInstaller, which has no Haiku bootloader. On Haiku the add-on runs from
source on HaikuPorts' Python instead. The zip holds, under the folder the
manifest's `executable` names:

    bin/deformer-addon   shell launcher (the manifest's executable)
    bin/boot.py         puts app/ on sys.path, calls main()
    bin/app/            deformer_addon/, as on the other platforms
    bin/models/         DeFormer's graphs, as in the frozen builds

plus manifest.json, LICENSE, README.md and THIRD_PARTY_LICENSES/ at the
root, as on the other platforms. numpy and ONNX Runtime come from the Haiku
packages the manifest lists in `haiku_packages`; Subtitld checks they are
installed and offers to install the missing ones with pkgman.

Nothing in it is native, so it is built anywhere: the release workflow
builds it with the others. Prove it on Haiku before tagging:

    python3.14 tools/build_haiku.py --out /tmp/z && unzip into a folder,
    then DEFORMER_TEST_BINARY=<folder>/bin/deformer-addon python3.14 -m pytest tests
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deformer_addon import __version__  # noqa: E402

PLATFORM_LABEL = 'haiku-x86_64'

LAUNCHER = '''#!/bin/sh
# Subtitld add-on launcher for Haiku: runs the add-on on HaikuPorts' Python.
# Shell builtins and the package's own path only: the add-on may be started
# with a PATH that has neither dirname nor Python on it.
case $0 in */*) here=${{0%/*}} ;; *) here=. ;; esac
here=$(cd "$here" && pwd -P)
exec /boot/system/bin/{python} -I "$here/boot.py" "$@"
'''

# -I: no PYTHONPATH, user site or script folder from whoever started us
# (Subtitld's own environment must not leak into the add-on).
BOOT = '''import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'app')]
sys.argv[0] = os.path.join(here, {exe_name!r})

from {module} import {function}

sys.exit({function}())
'''

# What the zip's manifest.json says differently from the repository's.
HAIKU_OVERRIDES = {
    'summary': ("Splits a video's sound into the voice and the background (music and effects) with Meta's DeFormer, "
                'a music separator released in December 2026 that tells twelve kinds of instruments apart. On Haiku '
                'it runs on the processor, and is very slow: many times longer than the video plays, so it suits '
                "short clips. Offline; a 184 MB model downloads on first use. Non-commercial use only. Runs on "
                "HaikuPorts' Python, numpy and ONNX Runtime."),
    'compute': 'cpu',
}

THIRD_PARTY_README = '''# Third-party licences (Haiku build)

The add-on itself is GPL-3.0-or-later (LICENSE at the root of this archive).

- `deformer-model/`: DeFormer's network as ONNX graphs, in `bin/models/`,
  CC BY-NC 4.0: not for commercial use.

Not in this archive: Python, numpy and ONNX Runtime, which come from Haiku
packages (python3.14, numpy_python3.14, onnxruntime_python3.14) under their
own licences.

The complete corresponding source is deformer-{version}-source.tar.gz in the
same release.
'''


def haiku_manifest(manifest: dict) -> dict:
    out = dict(manifest)
    out.update(HAIKU_OVERRIDES)
    # No graphics card support there, so no choice of device.
    fields = [f for f in manifest['config_schema']['fields'] if f['key'] != 'device']
    out['config_schema'] = {'fields': fields}
    return out


def _entry_point(pyproject: dict, exe_name: str) -> tuple[str, str]:
    """`module`, `function` of the console script named like the executable."""
    scripts = pyproject.get('project', {}).get('scripts', {})
    target = scripts.get(exe_name)
    if not target:
        raise SystemExit(f'FATAL: pyproject.toml has no [project.scripts] entry {exe_name!r}')
    module, _, function = target.partition(':')
    return module, function or 'main'


def _python_for(manifest: dict) -> str:
    """The HaikuPorts Python the add-on runs on, from `haiku_packages`."""
    for name in manifest.get('haiku_packages') or []:
        if name.startswith('python3.') and '_' not in name:
            return name
    raise SystemExit('FATAL: manifest.json haiku_packages names no python3.x package')


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.write_text(text, encoding='utf-8', newline='\n')
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _zip(folder: Path, archive: Path) -> None:
    """Zip `folder`'s contents, keeping Unix modes (the launcher must stay
    executable; Subtitld puts the bits back on extraction)."""
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(folder).as_posix())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT, help='where the zip goes (default: repo root)')
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    if 'haiku' not in (manifest.get('platforms') or []):
        raise SystemExit('FATAL: manifest.json platforms has no "haiku"')
    if manifest['version'] != __version__:
        raise SystemExit(f'FATAL: manifest.json is {manifest["version"]}, deformer_addon is {__version__}')
    exe_rel = Path(manifest['executable'])
    exe_name = exe_rel.name
    module, function = _entry_point(pyproject, exe_name)
    packages = pyproject.get('tool', {}).get('setuptools', {}).get('packages') or [module.split('.')[0]]

    staging = ROOT / 'release-staging-haiku'
    shutil.rmtree(staging, ignore_errors=True)
    bundle = staging / exe_rel.parent
    (bundle / 'app').mkdir(parents=True)
    for package in packages:
        shutil.copytree(ROOT / package, bundle / 'app' / package,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT / 'models', bundle / 'models')

    _write(bundle / exe_name, LAUNCHER.format(python=_python_for(manifest)), executable=True)
    _write(bundle / 'boot.py', BOOT.format(exe_name=exe_name, module=module, function=function))
    _write(staging / 'manifest.json', json.dumps(haiku_manifest(manifest), indent=2, ensure_ascii=False) + '\n')
    for name in ('LICENSE', 'README.md'):
        shutil.copy2(ROOT / name, staging / name)
    licences = staging / 'THIRD_PARTY_LICENSES'
    shutil.copytree(ROOT / 'THIRD_PARTY_LICENSES' / 'deformer-model', licences / 'deformer-model')
    _write(licences / 'README.md', THIRD_PARTY_README.format(version=__version__))

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f'{manifest["id"]}-{manifest["version"]}-{PLATFORM_LABEL}.zip'
    archive.unlink(missing_ok=True)
    _zip(staging, archive)
    print(archive)
    return 0


if __name__ == '__main__':
    sys.exit(main())
