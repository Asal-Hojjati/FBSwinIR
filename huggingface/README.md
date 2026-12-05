---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-to-image
tags:
  - image-restoration
  - jpeg-artifact-removal
  - compression-artifacts
  - swin-transformer
  - swinir
  - fbcnn
  - grayscale
metrics:
  - psnr
  - ssim
---

# FBSwinIR: blind JPEG artifact removal with a full-resolution Swin trunk

FBSwinIR removes JPEG compression artifacts from grayscale images without being told the JPEG quality. It keeps
the two quality-aware parts of [FBCNN](https://github.com/jiaxi-jiang/FBCNN), a quality-factor (QF) predictor and
a controller, and replaces FBCNN's convolutional encoder-decoder with a small [SwinIR](https://github.com/JingyunLiang/SwinIR)-style
transformer trunk that never downsamples. One token is one pixel, so a `w × w` attention window covers exactly
`w × w` pixels and can be lined up with JPEG's 8 × 8 blocks.

The checkpoints come from a study of that alignment: the same model trained with attention windows of 4, 7, 8 and
16 pixels, with 2–3 seeds each.

## Model details

- **Developed by:** CISC 867 (Deep Learning) Group P14, Queen's University, Fall 2026
- **Model type:** image-to-image restoration network, about 1.06 M parameters
- **Input:** a decoded JPEG, grayscale, any size, as a `1 × 1 × H × W` tensor in [0, 1]
- **Output:** the restored image (same size) and the estimated quality `q̂ = (100 − QF) / 100`
- **Code:** [github.com/Asal-Hojjati/FBSwinIR](https://github.com/Asal-Hojjati/FBSwinIR). The model is defined in
  `Notebooks/FBSwinIR.ipynb`. Release [`v1.0`](https://github.com/Asal-Hojjati/FBSwinIR/tree/v1.0) is the code these
  weights were trained and evaluated with.
- **Builds on:** SwinIR's Swin Transformer layer (subclassed to add the QF conditioning; SwinIR's own code is not
  changed) and FBCNN's QF predictor and controller, made smaller
- **License:** Apache 2.0, the license of FBCNN and SwinIR

### Architecture

```
LQ ─► 3×3 conv ─► 4 residual Swin groups (4 Swin layers each) ─► norm ─► 3×3 conv ─► (+ shallow) ─► 3×3 conv ─► (+ LQ) ─► restored
         │                         ▲
         └─► QF predictor ─► q̂ ─► QF embedding ─► scale and shift of every Swin LayerNorm (adaptive LayerNorm)
```

| Setting | Value |
|---|---|
| Embedding width | 60 |
| Swin layers | 4 residual groups × 4 layers = 16 |
| Attention heads | 6 (10 channels each) |
| MLP ratio | 2 |
| Window size `w` | 4, 7, 8 or 16 (the only difference between checkpoints) |
| QF predictor | 4 conv + LeakyReLU layers (64 channels, 17 px receptive field), global average pooling, 2-layer MLP, sigmoid |
| QF embedding (controller) | Linear(1→64)–SiLU–Linear(64→64)–SiLU–Linear(64→64) |
| Conditioning | Each Swin LayerNorm computes `norm(x) · (1 + γ) + β`, with γ and β from a zero-initialised projection of the QF embedding |

Images are reflect-padded at the bottom and right edges only, so the window grid starts at pixel (0, 0), where the
JPEG block grid starts. The output is cropped back to the input size.

As in Swin and SwinIR, every second Swin layer shifts its windows by `w / 2`. At `w = 8` this means only half of the
layers have windows that coincide with JPEG blocks; at `w = 16` every layer stays on block boundaries.

**Flexible control.** By default the model uses its own quality estimate. You can pass a quality instead through
`qf_input`, as in FBCNN. At the selected checkpoints, telling the model the true quality (10) instead of a wrong one
(40) on QF-10 validation patches is worth 1.05–1.22 dB, so the controller does affect the output.

## Checkpoints

Each file is a PyTorch checkpoint (`best.pth`) holding `model` (the state dict), `config` (every setting of the run),
`iteration` and `val_psnr`. It is the checkpoint with the highest validation PSNR during training.

| File | Window | Parameters | Validation PSNR (dB) |
|---|---|---|---|
| `swin_fbcnn/w4_seed42_gray/best.pth` | 4 | 1,043,586 | 30.75 |
| `swin_fbcnn/w7_seed42_gray/best.pth` | 7 | 1,055,106 | 30.69 |
| `swin_fbcnn/w8_seed42_gray/best.pth` | 8 | 1,060,482 | 30.80 |
| `swin_fbcnn/w16_seed42_gray/best.pth` | 16 | 1,131,138 | 30.79 |

This repository holds all 11 runs of the study, in `swin_fbcnn/`. Seeds 56 and 100 follow the same naming
(`swin_fbcnn/w8_seed56_gray/best.pth`, …). Each run folder also has `last.pth`, the checkpoint for resuming training. There is no seed-100 run for `w = 16`.

SHA-256 of the seed-42 files, the checkpoints behind every result below (the repository's BSD100 notebook checks
these):

| File | SHA-256 |
|---|---|
| `swin_fbcnn/w4_seed42_gray/best.pth` | `3e242d9b892779bc786a78214ccdce45b176e965e9e1b82d2343f4cba2881efa` |
| `swin_fbcnn/w7_seed42_gray/best.pth` | `e97d6dd39ac038a08641db7699374c185d5267e859d574ad08b4e1f0f681357c` |
| `swin_fbcnn/w8_seed42_gray/best.pth` | `59f9adf40ca1db868f9b4b7a980ab8fe5d21b549a228384a03c60d7abc2a20e5` |
| `swin_fbcnn/w16_seed42_gray/best.pth` | `b9981dbb713a4d2d8d15196a3ae9343bce3ef8f9467b62e77f6c273843257916` |

**Which one to use:** `w = 8`. It ties with `w = 16` for the best accuracy and is about 3.8 times faster on CPU
(see [Speed](#speed)).

## How to use

The model code lives in a notebook, so the simplest way to load it is to read the model cells from
`Notebooks/FBSwinIR.ipynb`. This is the same approach the repository's BSD100 notebook uses. Clone release `v1.0`,
which matches these weights; later changes to the notebook can't break this code.

```bash
git clone --branch v1.0 --recurse-submodules https://github.com/Asal-Hojjati/FBSwinIR.git
pip install torch opencv-python huggingface_hub
```

```python
import ast, importlib.util, json, math
from functools import partial
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from huggingface_hub import hf_hub_download

REPO = Path("FBSwinIR")  # the cloned GitHub repository


def load_fbswinir(checkpoint):
    """Build FBSwinIR from the model cells of Notebooks/FBSwinIR.ipynb and load a checkpoint."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    spec = importlib.util.spec_from_file_location(
        "network_swinir", REPO / "third_party/SwinIR/models/network_swinir.py")
    swinir = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(swinir)
    scope = dict(nn=nn, F=F, torch=torch, math=math, partial=partial, swinir=swinir)
    notebook = REPO / "Notebooks/FBSwinIR.ipynb"
    definitions = {}
    for cell in json.loads(notebook.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(
                ("def image_to_tokens", "class ResidualSwinGroup", "class SwinFBCNN")):
            for node in ast.parse(source).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    definitions[node.name] = node
    exec(compile(ast.Module(body=list(definitions.values()), type_ignores=[]), str(notebook), "exec"), scope)
    model = scope["SwinFBCNN"](  # the model's class name from development
        in_chans=config["n_channels"], embed_dim=config["embed_dim"], depths=config["depths"],
        num_heads=config["num_heads"], window_size=config["window_size"], mlp_ratio=config["mlp_ratio"],
        qf_embed_dim=config["qf_embed_dim"], drop_path_rate=config["drop_path_rate"],
        img_range=config["img_range"], train_patch_size=config["patch_size"])
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


model = load_fbswinir(hf_hub_download("alisedighmoghadam/FBSwinIR", "swin_fbcnn/w8_seed42_gray/best.pth"))

jpeg = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)     # uint8, H x W
x = torch.from_numpy(jpeg).float().div(255)[None, None]  # 1 x 1 x H x W in [0, 1]
with torch.no_grad():
    restored, qf_hat = model(x)
    # Flexible control: give the quality instead of using the estimate
    # restored, _ = model(x, qf_input=torch.tensor([[1 - 20 / 100]]))
out = (restored[0, 0].clamp(0, 1) * 255).round().byte().numpy()
cv2.imwrite("restored.png", out)
print("Estimated JPEG quality:", round((1 - qf_hat.item()) * 100))
```

Move the model and tensor to a GPU with `.cuda()` for large images.

**Reproducing our evaluation without training.** The repository's notebooks can evaluate these checkpoints
directly. Put each `best.pth` at `checkpoints/swin_fbcnn/<run>/best.pth` (on Colab, under
`MyDrive/cisc867-project/`), set `RUN_TRAINING = False`, and run the notebook. The README's
[Skip training](https://github.com/Asal-Hojjati/FBSwinIR/tree/v1.0#skip-training-evaluate-our-checkpoints)
section gives the exact steps.

## Intended use

- Removing blocking and ringing from grayscale photographs saved as baseline JPEG at quality 10–40.
- Research on blind JPEG artifact removal, and on how attention-window size and alignment interact with JPEG's block grid.

**Out of scope:**
- **Colour images.** These checkpoints are grayscale only; converting a colour image to gray discards its colour.
- **Other degradations.** Noise, blur, downscaling or video codecs were not part of training.
- **Quality outside 10–40.** It was not tested.
- **Evidence or diagnosis.** The output is an estimate of the original, not a recovery of it. Don't use restored
  images as forensic evidence, for medical decisions, or as proof of what a compressed image showed.

## Training data

- **Images:** a 10,000-image subset of COCO train2017 (the Kaggle mirror `banuprasadb/coco-minitrain-10k`), split
  with a fixed seed into 9,000 training and 1,000 validation images. COCO images are photographs from Flickr under
  their uploaders' Creative Commons licenses.
- **Degradation:** each training sample is a random 64 × 64 grayscale patch with one of 8 flips or rotations,
  compressed in memory with Pillow at a quality drawn uniformly from {10, 20, 30, 40}. Patches are cut before
  compression, so their JPEG grid starts at the patch corner. At `w = 7` the patch is reflect-padded to 70 × 70.
- **Validation:** the centre 64 × 64 patch of each validation image, with the quality cycling through 10, 20, 30
  and 40 (250 patches each). It is the same for every run.

## Training procedure

| Setting | Value |
|---|---|
| Iterations | 100,000 |
| Batch size | 32 |
| Optimiser | Adam, β = (0.9, 0.99) |
| Learning rate | 2 × 10⁻⁴, halved at 50%, 80%, 90% and 95% of training |
| Loss | L1 reconstruction + 0.001 × L1 on the predicted quality `(100 − QF) / 100` |
| Controller input during training | The predicted quality, as in FBCNN |
| Stochastic depth | Rising linearly from 0 to 0.1 over the 16 Swin layers |
| Precision | fp16 autocast with gradient scaling |
| Checkpoint selection | Highest validation PSNR, checked every 2,000 iterations. The test sets were never used |
| Seeds | 42, 56, 100 (weights, sampling and augmentation; the data split is fixed) |
| Hardware | One NVIDIA A100 on Google Colab, sometimes shared by two runs. A `w = 8` run alone takes about 4 hours |

## Evaluation

**Protocol.** Classic5 (5 images) and LIVE1 (29 images, converted to grayscale) are compressed with OpenCV at
qualities 10, 20, 30 and 40, following FBCNN's grayscale test script. BSD100 (100 images, grayscale) is compressed
the same way. PSNR (dB), SSIM and PSNR-B (dB) are computed on the 8-bit outputs with FBCNN's `utils_image`
functions.

Each cell is **PSNR / SSIM / PSNR-B**. FBSwinIR rows are the mean over seeds. The standard deviation across seeds is
at most 0.025 dB for PSNR, 0.001 for SSIM and 0.035 dB for PSNR-B.

### Classic5

| Model | QF 10 | QF 20 | QF 30 | QF 40 |
|---|---|---|---|---|
| JPEG input | 27.82 / 0.760 / 25.21 | 30.12 / 0.834 / 27.50 | 31.48 / 0.867 / 28.94 | 32.43 / 0.885 / 29.92 |
| FBCNN (official grayscale weights) | 30.12 / 0.822 / 29.80 | 32.31 / 0.872 / 31.74 | 33.54 / 0.894 / 32.78 | 34.35 / 0.907 / 33.48 |
| FBSwinIR w = 4 (3 seeds) | 29.69 / 0.809 / 29.26 | 31.91 / 0.864 / 31.31 | 33.19 / 0.889 / 32.42 | 34.06 / 0.903 / 33.15 |
| FBSwinIR w = 7 (3 seeds) | 29.69 / 0.809 / 29.27 | 31.87 / 0.863 / 31.37 | 33.18 / 0.889 / 32.53 | 34.04 / 0.903 / 33.31 |
| FBSwinIR w = 8 (3 seeds) | 29.81 / 0.812 / 29.42 | 32.02 / 0.866 / 31.44 | 33.31 / 0.891 / 32.54 | 34.18 / 0.905 / 33.28 |
| FBSwinIR w = 16 (2 seeds) | 29.80 / 0.813 / 29.39 | 32.03 / 0.867 / 31.47 | 33.33 / 0.891 / 32.59 | 34.19 / 0.905 / 33.33 |

### LIVE1 (grayscale)

| Model | QF 10 | QF 20 | QF 30 | QF 40 |
|---|---|---|---|---|
| JPEG input | 27.77 / 0.773 / 25.33 | 30.07 / 0.851 / 27.57 | 31.41 / 0.885 / 28.92 | 32.35 / 0.904 / 29.96 |
| FBSwinIR w = 4 (3 seeds) | 29.42 / 0.817 / 28.95 | 31.79 / 0.883 / 31.15 | 33.22 / 0.911 / 32.40 | 34.23 / 0.927 / 33.31 |
| FBSwinIR w = 7 (3 seeds) | 29.39 / 0.816 / 28.92 | 31.70 / 0.880 / 31.14 | 33.18 / 0.911 / 32.44 | 34.19 / 0.927 / 33.39 |
| FBSwinIR w = 8 (3 seeds) | 29.49 / 0.819 / 29.04 | 31.88 / 0.884 / 31.24 | 33.31 / 0.913 / 32.50 | 34.32 / 0.928 / 33.41 |
| FBSwinIR w = 16 (2 seeds) | 29.50 / 0.820 / 29.03 | 31.90 / 0.885 / 31.23 | 33.33 / 0.913 / 32.52 | 34.34 / 0.928 / 33.44 |

### BSD100 (grayscale, seed 42 only)

| Model | QF 10 | QF 20 | QF 30 | QF 40 |
|---|---|---|---|---|
| JPEG input | 26.79 / 0.747 / 24.15 | 28.91 / 0.832 / 26.14 | 30.19 / 0.870 / 27.41 | 31.10 / 0.891 / 28.35 |
| DnCNN-3 (KAIR weights) | 28.02 / 0.781 / 27.58 | 30.21 / 0.857 / 29.41 | 31.53 / 0.891 / 30.56 | 32.46 / 0.909 / 31.38 |
| IRCNN + JPEG quantization projection | 26.97 / 0.738 / 26.91 | 29.04 / 0.817 / 28.87 | 30.41 / 0.858 / 30.19 | 31.38 / 0.883 / 31.10 |
| FBSwinIR w = 4 | 28.18 / 0.785 / 27.58 | 30.39 / 0.859 / 29.42 | 31.72 / 0.893 / 30.51 | 32.67 / 0.911 / 31.27 |
| FBSwinIR w = 7 | 28.14 / 0.783 / 27.54 | 30.29 / 0.856 / 29.43 | 31.66 / 0.891 / 30.55 | 32.60 / 0.911 / 31.37 |
| FBSwinIR w = 8 | 28.23 / 0.786 / 27.64 | 30.44 / 0.860 / 29.46 | 31.77 / 0.893 / 30.55 | 32.72 / 0.912 / 31.29 |
| FBSwinIR w = 16 | 28.22 / 0.786 / 27.62 | 30.43 / 0.860 / 29.45 | 31.77 / 0.893 / 30.57 | 32.73 / 0.912 / 31.33 |

### What the results show

- **Every window size helps.** PSNR rises by 1.6–2.0 dB over the JPEG input on Classic5 and LIVE1.
- **`w = 8` and `w = 16` are best, and tie.** `w = 4` and `w = 7` are 0.1–0.2 dB lower in PSNR on Classic5 and
  LIVE1, and 0.05–0.15 dB lower on BSD100. The gaps are small,
  but several times larger than the spread across seeds, and in PSNR they hold at every quality on all three
  benchmarks. PSNR-B separates the windows less clearly.
- **The official FBCNN is still ahead** by 0.16–0.32 dB PSNR on Classic5. FBCNN is a much larger CNN, trained by its
  authors on different data for longer, so this is not a like-for-like comparison.
- **On BSD100**, FBSwinIR `w = 8` scores 0.2–0.3 dB higher PSNR than DnCNN-3, with similar PSNR-B.
- **Quality estimates are close.** For `w = 8`, the estimated quality is off by 1.5 or less on average on Classic5
  and LIVE1.

### Speed

Median CPU time for one 512 × 512 grayscale image, 4 threads on an Apple Silicon Mac (10 repeats, seed-42
checkpoints):

| Window | 4 | 7 | 8 | 16 |
|---|---|---|---|---|
| Time | 9.5 s | 10.4 s | 9.6 s | 36.3 s |

Attention cost grows with the window area, so `w = 16` is much slower and uses much more memory on large images.

## Limitations and risks

- **Grayscale only, quality 10–40 only.** See [Out of scope](#intended-use).
- **Trained on everyday photographs.** COCO contains no documents, screenshots, line art or medical images; expect
  weaker results on them.
- **Block alignment matters.** The model assumes the JPEG grid starts at the image's top-left corner. Cropping a JPEG
  by an amount that isn't a multiple of 8 before restoring it shifts the grid. The effect of that shift is not
  covered by the results above.
- **Slow on CPU.** About 10 seconds per 512 × 512 image for `w ≤ 8`, so it is not suitable for real-time use without a GPU.
- **Small training budget.** 1.06 M parameters, 64 × 64 patches and 100,000 iterations on 9,000 images: a research
  model, not a production one.
- **Restoration can invent detail.** Like any learned restorer, it can smooth away real texture or add plausible
  structure that was never there.

## Citation

The project report is a course report and has not been published. If you use these checkpoints, please cite the
code repository and the two works it builds on.

```bibtex
@misc{fbswinir2026,
  title        = {{FBSwinIR}: JPEG Artifact Removal with a Frequency-Aware Swin Transformer},
  author       = {{CISC 867 Group P14}},
  year         = {2026},
  note         = {Course project, CISC 867 Deep Learning, Queen's University},
  howpublished = {\url{https://github.com/Asal-Hojjati/FBSwinIR}}
}

@inproceedings{jiang2021towards,
  title     = {Towards Flexible Blind {JPEG} Artifacts Removal},
  author    = {Jiang, Jiaxi and Zhang, Kai and Timofte, Radu},
  booktitle = {IEEE International Conference on Computer Vision},
  pages     = {4997--5006},
  year      = {2021}
}

@inproceedings{liang2021swinir,
  title     = {{SwinIR}: Image Restoration Using Swin Transformer},
  author    = {Liang, Jingyun and Cao, Jiezhang and Sun, Guolei and Zhang, Kai and Van Gool, Luc and Timofte, Radu},
  booktitle = {IEEE International Conference on Computer Vision Workshops},
  pages     = {1833--1844},
  year      = {2021}
}
```
