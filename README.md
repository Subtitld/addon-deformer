# DeFormer add-on for Subtitld

Separates the voice from the background (music and effects) of a video, for
[Subtitld](https://subtitld.org), with Meta's
[DeFormer](https://github.com/facebookresearch/DeFormer) (December 2026).
Subtitld then plays the two on their own, and dubbing keeps the background
under the new voice.

DeFormer splits music into twelve stems: drums, bass, vocals, piano, acoustic
and electric guitar, wind, pitched percussion, keys, sitar, effects and
strings. Subtitld works with a voice and a background, so the add-on gives back
the vocals stem and the rest of the mix. The other stems still take part in the
separation: each claims its own sound, which keeps it out of the voice.

**DeFormer is licensed CC BY-NC 4.0: it is not for commercial use.**

## Is it for you?

It wants a graphics card. It runs on NVIDIA, AMD, Intel and Apple ones; without
a card it is very slow. On a two-core processor the small model took about four
minutes for each three seconds of sound, which makes about an hour and a half
for one minute of video; more cores shorten it. The graphics built into an Intel
desktop processor were slower still than the processor, and the add-on then
leaves them alone. Speed on a separate card has not been measured yet.

For a whole film on a processor, use the
[HTDemucs add-on](https://github.com/Subtitld/addon-htdemucs), which takes about
as long as the video plays.

It was trained on music. It treats speech as a voice, but its makers measured it
on songs, not on dialogue.

## What it needs

- **Disk:** Meta's checkpoint, 184 MB (small) or 610 MB (medium), downloads from
  Hugging Face on the first separation, at a pinned revision, checked by sha256,
  into Subtitld's model cache. An interrupted download resumes. `HF_ENDPOINT`
  points it at a mirror; `DEFORMER_MODEL_DIR` at a folder that already holds the
  file. While it separates, the decoded sound takes about 42 MB a minute of
  video in Subtitld's temporary folder.
- **Memory:** about 3 GB for the small model and 6 GB for the medium one,
  whatever the length of the video.
- **On Linux, for a graphics card:** the Vulkan loader (`libvulkan.so.1`), which
  desktop systems have.

After the download nothing leaves the machine. ONNX Runtime's own reports to
Microsoft, on by default, are switched off.

## Settings

| Setting | Default | |
|---|---|---|
| Model | Small | Medium is more accurate, and about four times the work |
| Run on | Automatic | the graphics card when it is clearly faster; or always the card, or the processor |
| CPU threads | 0 | the performance cores on a CPU that has efficiency cores too, else one per core |

## How it runs the model

[ONNX Runtime](https://onnxruntime.ai) runs it: on a graphics card through its
WebGPU provider (Vulkan, Direct3D 12 or Metal), else on the processor. That
provider is in beta. While this add-on was written, one of its operators gave
wrong numbers on an Intel card. So a card is tried first on a step of the real
network, and used only when it agrees with the processor. One that does not is
left alone, even when the settings ask for it.

The whole network in one graph needs tens of gigabytes. Here it is cut into
small graphs (`models/`, written by `tools/export_graphs.py`), which take a few
rows at a time. They hold no weights: each weight is a place in Meta's own
checkpoint, so that file is used as it was published. `tests/test_model.py`
checks each kind of graph against Meta's PyTorch code.

The sound goes through in windows of four seconds, each overlapping the one
before by a second. Silent windows are skipped. ffmpeg (Subtitld's own) reads
the video's first audio track and writes the two files, 48 kHz mono FLAC as the
built-in separator does.

On Haiku the add-on runs from source on HaikuPorts' Python, numpy and ONNX
Runtime, on the processor.

## Building

```bash
tools/build_linux.sh                      # AlmaLinux 8 container: the archive (glibc 2.28) and its sources
python tools/build_haiku.py               # the Haiku archive, on any system
```

From source:

```bash
pip install -c constraints.txt -e '.[build,dev]'
python tools/fetch_weights.py
pytest
pyinstaller pyinstaller.spec --noconfirm
```

The tests need ffmpeg on `PATH`. The release workflow builds, proves and
publishes every platform on a tag `v<version>` matching `manifest.json`; a manual
run can build only some platforms (`targets`).

## Licence

The add-on is GPL-3.0-or-later. DeFormer, its weights and the graphs made from
it are CC BY-NC 4.0, copyright Meta Platforms, Inc. and affiliates.
`THIRD_PARTY_LICENSES/` in each archive lists everything it carries.
