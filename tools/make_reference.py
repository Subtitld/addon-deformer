#!/usr/bin/env python3
"""Write tests/data/reference.npz: what Meta's PyTorch code gives for the inputs of tests/test_model.py.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    python tools/make_reference.py --upstream DeFormer deformer_s.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261223


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--upstream', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream))
    from deformer.inference import load_model
    net = load_model(args.checkpoint)
    neck, slot = net.bottleneck, net.cfg.sources.index('vocals')
    freqs, times = net.cfg.latent_shape()
    slots, width = net.n_slots, net.cfg.slot_width

    def noise(*shape):
        return torch.from_numpy(np.random.default_rng(SEED).standard_normal(shape).astype(np.float32))

    out = {'seed': np.int64(SEED)}
    last = neck.blocks[5]
    out['time'] = last.time_attn(noise(1, slots * times, width))[:, ::97, ::7]
    out['freq'] = last.freq_attn(noise(1, slots * freqs, width))[:, ::97, ::7]
    out['mlp'] = last.mlp(noise(1, 60, width))[:, :, ::7]
    spec = noise(1, net.cfg.dims[0], net.cfg.nfft // 2 + 1, times)
    latent, levels = net._encode(spec)
    # The streams as DeMixBottleneck.forward makes them, before its blocks.
    streams = neck.expand(latent.permute(0, 2, 3, 1)).view(1, freqs, times, slots, width)
    streams = (streams.permute(0, 3, 1, 2, 4) + neck.embed)[0]
    out['encoder'] = torch.cat([t.reshape(-1)[::9973] for t in (streams, levels[0][0], levels[1][0])])
    h = neck.contract(noise(freqs, times, width)) * neck.affine_scale[slot, 0] + neck.affine_shift[slot, 0]
    out['contract'] = h.permute(2, 0, 1).reshape(-1)[::997]
    for level, (fusion, up, (skip, sizes, sizes_in)) in enumerate(
            zip(net.fusions, net.upsamplers, reversed(levels))):
        joined = noise(skip.shape[2], 2 * times, skip.shape[1])
        x, side = (part.permute(2, 0, 1)[None] for part in joined.split(times, dim=1))
        up = up.slots[slot] if hasattr(up, 'slots') else up
        out[f'fuse{level}'] = up(fusion(x, side), sizes, sizes_in).reshape(-1)[::997]
    path = ROOT / 'tests' / 'data' / 'reference.npz'
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in out.items()})
    print(f'{path}: {path.stat().st_size / 1e3:.0f} KB')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
