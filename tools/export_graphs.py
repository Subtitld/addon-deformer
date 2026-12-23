#!/usr/bin/env python3
"""Write models/<size>/: DeFormer as small ONNX graphs whose weights stay in Meta's checkpoint.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    git clone https://github.com/facebookresearch/DeFormer     (at UPSTREAM)
    pip install torch==2.16.0 onnx numpy
    python tools/export_graphs.py --upstream DeFormer --size small deformer_s.pt
    python tools/export_graphs.py --upstream DeFormer --size medium deformer_m.pt

A checkpoint is a zip archive of uncompressed tensors. Every weight in the
graphs is an ONNX external tensor: a file name, an offset and a length inside
that checkpoint. So the graphs are a few kilobytes, they ship in the add-on,
and the one file downloaded is the one Meta publishes, byte for byte (its
sha256 is pinned in deformer_addon/spec.py; the offsets hold for that file).

The network is cut into pieces the add-on runs on as many rows at a time as it
likes: one whole graph needs tens of gigabytes. The rotary tables are inputs
(deformer_addon/model.py computes them), so the attention also runs on some of the twelve slots only. The decoder is
exported for the vocals slot alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import onnx
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = '479901744958475bca09d0c1e52ae088752fb056'
SLOT = 'vocals'
SMALL_TENSOR = 256      # bytes; smaller ones stay in the graph


def attention(q, k, v, heads: int):
    """Scaled dot-product attention, written out in MatMul and Softmax.

    Not ONNX Runtime's MultiHeadAttention: on the WebGPU provider (0.6.0, Intel
    UHD 770, Mesa) it gives wrong results from 64 tokens on, 11 to 33 dB from
    the right ones; these operators are right on every provider.
    """
    rows, length, width = q.shape
    head = width // heads
    q = q.view(rows, length, heads, head).transpose(1, 2) * head ** -0.5
    k = k.view(rows, length, heads, head).permute(0, 2, 3, 1)
    v = v.view(rows, length, heads, head).transpose(1, 2)
    return ((q @ k).softmax(-1) @ v).transpose(1, 2).reshape(rows, length, width)


class RowAttention(nn.Module):
    """x [rows, length, width], cos and sin [length, head width] -> x with its attention added."""

    def __init__(self, residual):
        super().__init__()
        self.residual = residual

    def forward(self, x, cos, sin):
        attn = self.residual.attn
        length, width = x.shape[1], x.shape[2]
        heads, head = attn.num_heads, attn.head_dim
        q, k, v = attn.qkv(self.residual.norm(x)).chunk(3, -1)

        def turned(norm, t):
            t = t.reshape(-1, length, heads, head)
            t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.scale
            pairs = t.reshape(-1, length, heads, head // 2, 2)
            quarter = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).reshape(-1, length, heads, head)
            return (t * cos[:, None] + quarter * sin[:, None]).reshape(-1, length, width)

        return x + attn.out(attention(turned(attn.q_norm, q), turned(attn.k_norm, k), v, heads))


class Encoder(nn.Module):
    """The packed spectrogram [1, 4, F, T] -> the slot streams [K, Fr, T, width] and the two skips."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spec):
        x, levels = self.model._encode(spec)
        neck = self.model.bottleneck
        streams = neck.expand(x.permute(0, 2, 3, 1)).view(x.shape[2], x.shape[3], neck.n_slots, neck.width)
        return streams.permute(2, 0, 1, 3) + neck.embed, *[level[0] for level in levels]


class Contract(nn.Module):
    def __init__(self, model, slot):
        super().__init__()
        self.neck, self.slot = model.bottleneck, slot

    def forward(self, h):
        neck, slot = self.neck, self.slot
        return (neck.contract(h) * neck.affine_scale[slot, 0] + neck.affine_shift[slot, 0]).permute(2, 0, 1)[None]


class Merge(nn.Module):
    """What a fusion layer does after its attention: [rows, 2T, C] -> [rows, T, C]."""

    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion

    def forward(self, h):
        half = h.shape[1] // 2
        h = self.fusion.mlp(h)
        return self.fusion.proj(torch.cat([h[:, :half], h[:, half:]], -1))


class Up(nn.Module):
    def __init__(self, up, sizes, sizes_out):
        super().__init__()
        self.up, self.sizes, self.sizes_out = up, sizes, sizes_out

    def forward(self, x):
        return self.up(x, self.sizes, self.sizes_out)


def tensor_offsets(checkpoint: Path) -> dict[str, tuple[int, int]]:
    """sha256 of each stored tensor -> (offset, bytes) in the file."""
    out = {}
    with zipfile.ZipFile(checkpoint) as archive, checkpoint.open('rb') as handle:
        for info in archive.infolist():
            if '/data/' not in info.filename or not info.file_size:
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                raise SystemExit(f'{info.filename} is compressed')
            handle.seek(info.header_offset)
            header = handle.read(30)
            name, extra = struct.unpack('<HH', header[26:30])
            offset = info.header_offset + 30 + name + extra
            handle.seek(offset)
            out[hashlib.sha256(handle.read(info.file_size)).hexdigest()] = (offset, info.file_size)
    return out


def point_into(graph: onnx.ModelProto, name: str, offsets: dict) -> int:
    """Turn every initializer found in the checkpoint into a reference to it. Returns bytes left inline."""
    inline = 0
    for tensor in graph.graph.initializer:
        data = onnx.numpy_helper.to_array(tensor).tobytes()
        found = offsets.get(hashlib.sha256(data).hexdigest())
        if found is None or len(data) < SMALL_TENSOR:
            inline += len(data)
            continue
        tensor.ClearField('raw_data')
        tensor.ClearField('float_data')
        tensor.data_location = onnx.TensorProto.EXTERNAL
        del tensor.external_data[:]
        for key, value in (('location', name), ('offset', found[0]), ('length', found[1])):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, str(value)
    return inline


@torch.no_grad()
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--upstream', type=Path, required=True, help='a clone of facebookresearch/DeFormer')
    parser.add_argument('--size', required=True, choices=('small', 'medium'))
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.upstream))
    from deformer.inference import load_model

    model = load_model(args.checkpoint)
    config = model.cfg
    freqs, times = config.latent_shape()
    slots, width, slot = len(config.sources), config.slot_width, config.sources.index(SLOT)
    offsets = tensor_offsets(args.checkpoint)
    folder = ROOT / 'models' / args.size
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    inline = 0

    def export(module, inputs, name, rows='', length=(), outputs=('y',)):
        nonlocal inline
        names = list(inputs)
        axes = {n: {0: 'rows', 1: 'length'} if n == rows else {0: 'length'} for n in ({rows, *length} - {''})}
        with tempfile.TemporaryDirectory() as tmp:
            path = f'{tmp}/graph.onnx'
            torch.onnx.export(module.eval(), tuple(inputs.values()), path, input_names=names,
                              output_names=list(outputs), dynamic_axes=axes, opset_version=17, dynamo=False,
                              do_constant_folding=False)
            graph = onnx.load(path)
        graph.producer_name, graph.doc_string = 'subtitld-addon-deformer', ''
        for node in graph.graph.node:
            node.doc_string = ''
        inline += point_into(graph, args.checkpoint.name, offsets)
        (folder / f'{name}.onnx').write_bytes(graph.SerializeToString())

    def rotary(residual):
        return residual.attn.rope(residual.ids)

    spec = torch.randn(1, config.dims[0], config.nfft // 2 + 1, times)
    export(Encoder(model), {'spec': spec}, 'encoder', outputs=('streams', 'skip0', 'skip1'))
    for index, block in enumerate(model.bottleneck.blocks):
        for name, residual, tokens in (('time', block.time_attn, times), ('freq', block.freq_attn, freqs)):
            cos, sin = rotary(residual)
            some = 2 * tokens
            export(RowAttention(residual), {'x': torch.randn(2, some, width), 'cos': cos[:some], 'sin': sin[:some]},
                   f'block{index}_{name}', rows='x', length=('cos', 'sin'))
        export(block.mlp, {'x': torch.randn(2, 64, width)}, f'block{index}_mlp', rows='x')
    export(Contract(model, slot), {'h': torch.randn(freqs, times, width)}, 'contract')
    _, levels = model._encode(spec)
    for index, (fusion, up, (skip, sizes, sizes_in)) in enumerate(
            zip(model.fusions, model.upsamplers, reversed(levels))):
        channels = skip.shape[1]
        cos, sin = rotary(fusion.attn)
        export(RowAttention(fusion.attn), {'x': torch.randn(2, 2 * times, channels), 'cos': cos, 'sin': sin},
               f'fuse{index}_attention', rows='x', length=('cos', 'sin'))
        export(Merge(fusion), {'x': torch.randn(2, 2 * times, channels)}, f'fuse{index}_merge', rows='x')
        up = up.slots[slot] if hasattr(up, 'slots') else up
        export(Up(up, sizes, sizes_in), {'x': torch.randn(1, channels, skip.shape[2], times)}, f'fuse{index}_up')
    (folder / 'model.json').write_text(json.dumps({
        'checkpoint': args.checkpoint.name, 'upstream': UPSTREAM, 'slots': list(config.sources),
        'width': width, 'blocks': config.n_demix_layers, 'freqs': freqs, 'times': times}, indent=2) + '\n')
    total = sum(path.stat().st_size for path in folder.iterdir())
    print(f'{folder}: {len(list(folder.iterdir()))} files, {total / 1e6:.2f} MB ({inline / 1e6:.2f} MB of tensors inline)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
