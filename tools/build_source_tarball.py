#!/usr/bin/env python3
"""Build the GPL-3.0 Corresponding Source tarball attached to every release.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

The add-on is GPL-3.0-or-later. Its archives are downloads, so section 6(d)
applies: the Corresponding Source is offered from the same place, the GitHub
release, at no charge. (Adapted from addon-inflect's tool of the same name.)

The tarball holds:

    deformer-addon-<version>.tar.gz   the add-on: code, spec, tools, workflow (git HEAD)
    README.md

    python tools/build_source_tarball.py --out deformer-26.12.1-source.tar.gz
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from deformer_addon import __version__  # noqa: E402


def _run(args: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / f'deformer-{__version__}-source'
        staging.mkdir()
        print('Assembling the Corresponding Source...', file=sys.stderr)
        addon = f'deformer-addon-{__version__}'
        head = _run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT)
        _run(['git', 'archive', '--format=tar.gz', f'--prefix={addon}/', '-o', str(staging / f'{addon}.tar.gz'),
              'HEAD'], cwd=REPO_ROOT)

        (staging / 'README.md').write_text(f"""# Corresponding Source: Subtitld DeFormer add-on {__version__}

The complete corresponding source of the `deformer-{__version__}-*.zip`
archives on the same GitHub release, under GPL-3.0 section 6(d).

| File | What | Revision | Licence |
|---|---|---|---|
| `{addon}.tar.gz` | the add-on: code, pyinstaller.spec, tools, CI workflow | {head} | GPL-3.0-or-later |

## Rebuilding

PyInstaller freezes the add-on with `pyinstaller.spec`, the dependencies
pinned by `constraints.txt` (ONNX Runtime and numpy from PyPI). Linux builds
in an AlmaLinux 8 container (`tools/build_linux.sh`); macOS and Windows the
same way on GitHub's runners (`.github/workflows/release.yml`).

`models/` holds DeFormer's network as ONNX graphs without weights, which
`tools/export_graphs.py` writes from Meta's code and checkpoints (CC BY-NC
4.0; THIRD_PARTY_LICENSES/deformer-model/NOTICE.md names the revisions).
""", encoding='utf-8')

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.out, 'w:gz') as tar:
            tar.add(staging, arcname=staging.name)
    print(f'wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
