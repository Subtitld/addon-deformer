# DeFormer model

DeFormer ("DeFormer: Latent-Based Music Source Separation Beyond Four Stems",
Or Tal and Yossi Adi): https://github.com/facebookresearch/DeFormer, weights
https://huggingface.co/facebook/DeFormer. Copyright (c) Meta Platforms, Inc.
and affiliates. Licensed under Creative Commons Attribution-NonCommercial 4.0
International, in LICENSE next to this file: **not for commercial use**.

`models/small/` and `models/medium/` are adaptations of it: the network of
DeFormer-S and DeFormer-M written out as ONNX graphs, cut into pieces and
without the decoders of every stem but the vocals, by
tools/export_graphs.py from revision 479901744958475bca09d0c1e52ae088752fb056
of the code. They are under the same licence, and hold no weights.

The weights are not in this archive. The add-on downloads Meta's own file,
unchanged, from revision 5e8783ca563f997dc697bc10c0241a1e42d63ee7 of the
Hugging Face repository on the first separation:

| File | sha256 |
|---|---|
| `deformer_s.pt` | b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718 |
| `deformer_m.pt` | 71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae |
