"""What this add-on runs: DeFormer, in the two sizes made for use (the paper's own models score lower).

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from dataclasses import dataclass

ENV_PREFIX = 'DEFORMER'              # options arrive as DEFORMER_<KEY>
MODEL_NAME = 'DeFormer'

RATE = 44100
CHANNELS = 2
SEGMENT = 176400                     # 4 s: the only length the network takes
FFT = 4096
HOP = 1024
VOICE = 'vocals'

# How much of a window the next one covers again. Meta's own default is half.
OVERLAP = 0.25

# A window with no sample above this (-80 dBFS) has no voice to look for.
SILENCE = 1e-4

# The weights: Meta's own checkpoints, downloaded into the host's model cache on the first
# separation at a pinned revision and checked by sha256. The graphs in models/<size>/ read
# their weights at fixed offsets in these files, so no other file will do.
REPO = 'facebook/DeFormer'
REVISION = '5e8783ca563f997dc697bc10c0241a1e42d63ee7'


@dataclass(frozen=True)
class Size:
    name: str
    file: str
    bytes: int
    sha256: str
    ram_gb: float


SIZES = {
    'small': Size('small', 'deformer_s.pt', 184163829,
                  'b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718', 4),
    'medium': Size('medium', 'deformer_m.pt', 610106807,
                   '71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae', 6),
}
DEFAULT_SIZE = 'small'
