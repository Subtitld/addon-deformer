#!/usr/bin/env python3
"""Download Meta's checkpoint the way the add-on does, for the tests and the release workflow.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    python tools/fetch_weights.py [small|medium]

Into the add-on's model cache ($SUBTITLD_MODELS_DIR/deformer, else ~/.cache/subtitld/models/deformer).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deformer_addon import spec, weights  # noqa: E402

if __name__ == '__main__':
    size = spec.SIZES[sys.argv[1] if len(sys.argv) > 1 else spec.DEFAULT_SIZE]
    print(weights.ensure(size, lambda done, total: None, lambda: False) / size.file)
