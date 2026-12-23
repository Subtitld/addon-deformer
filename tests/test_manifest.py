"""manifest.json, pyproject and the code agree with each other.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from pathlib import Path

from deformer_addon import ADDON_ID, __version__, spec

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO_ROOT / 'manifest.json').read_text(encoding='utf-8'))


def test_versions_agree():
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert MANIFEST['version'] == __version__ == pyproject['project']['version']
    assert re.fullmatch(r'\d\d\.\d\d\.\d+', __version__), 'versions are YY.MM.N'
    assert MANIFEST['id'] == ADDON_ID == 'deformer'


def test_manifest_lists_what_the_code_offers():
    assert MANIFEST['tasks'] == ['audio.separate'] and MANIFEST['executable'] == 'bin/deformer-addon'
    assert set(MANIFEST['platforms']) == {'linux', 'macos', 'windows', 'haiku'}
    assert MANIFEST['haiku_packages'] == ['python3.14', 'numpy_python3.14', 'onnxruntime_python3.14']
    assert 'non-commercial' in MANIFEST['license'].lower() and 'Non-commercial' in MANIFEST['summary']
    assert {m['id'] for m in MANIFEST['models']} == set(spec.SIZES)
    for entry in MANIFEST['models']:
        assert entry['repo'] == spec.REPO and entry['revision'] == spec.REVISION
        assert entry['size_mb'] == round(spec.SIZES[entry['id']].bytes / 2**20)
        assert entry['default'] == (entry['id'] == spec.DEFAULT_SIZE)


def test_settings():
    fields = {f['key']: f for f in MANIFEST['config_schema']['fields']}
    assert [o['value'] for o in fields['model']['options']] == list(spec.SIZES)
    assert fields['model']['default'] == spec.DEFAULT_SIZE
    assert [o['value'] for o in fields['device']['options']] == ['auto', 'gpu', 'cpu']


def test_the_haiku_manifest_offers_no_graphics_card():
    path = REPO_ROOT / 'tools' / 'build_haiku.py'
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location('build_haiku', path))
    module.__spec__.loader.exec_module(module)
    haiku = module.haiku_manifest(MANIFEST)
    assert haiku['compute'] == 'cpu' and [f['key'] for f in haiku['config_schema']['fields']] == ['model', 'threads']
    assert len(MANIFEST['config_schema']['fields']) == 3
