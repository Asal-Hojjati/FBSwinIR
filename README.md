# JPEG Artifact Removal with a Frequency-Aware Swin Transformer

CISC 867 Deep Learning · Fall 2026

Does matching attention windows to JPEG's 8 × 8 blocks help or hurt
blind artifact removal? To investigate, we replace FBCNN's convolutional
backbone with a full-resolution Swin backbone and compare 7 × 7 and
8 × 8 windows, with 4 × 4 and 16 × 16 as additional comparisons.

We use JPEG-compressed COCO images to train the Swin variants and
fine-tune FBCNN. We evaluate restoration quality on Classic5, LIVE1,
and grayscale BSD100.

**Start here.** See [Cloning](#cloning) for setup, [Notebooks](Notebooks/)
for the experiments, and [Results](results/) for the saved scores.

## Repository layout

| Path | Description |
| --- | --- |
| `Notebooks/` | Jupyter notebooks (e.g. JPEG generation pipeline) |
| `data/` | Datasets (generated quality folders `*_Q*0/` are git-ignored) |
| `src/` | Project source code |
| `third_party/FBCNN/` | Git submodule — our fork of [FBCNN](https://github.com/jiaxi-jiang/FBCNN) at [alisedighmoghadam/FBCNN](https://github.com/alisedighmoghadam/FBCNN) |
| `checkpoints/` | Pretrained model weights (git-ignored, download separately — see below) |

## Cloning

The FBCNN code lives in a submodule, so clone with `--recurse-submodules`:

```bash
git clone --recurse-submodules https://github.com/Asal-Hojjati/cisc867-project.git
cd cisc867-project
```

If you already cloned without it, `third_party/FBCNN/` will be empty. Fetch it with:

```bash
git submodule update --init --recursive
```

### Pulling updates

A plain `git pull` does not update the submodule. Use:

```bash
git pull --recurse-submodules
git submodule update --init --recursive
```

## Changing and pushing the FBCNN submodule

The parent repo only stores a pointer to a specific FBCNN commit. If you change code in `third_party/FBCNN/`, push in two steps: first the submodule, then the parent repo.

1. **Commit and push inside the submodule** (this pushes to the fork, so you need write access to `alisedighmoghadam/FBCNN`):

   ```bash
   cd third_party/FBCNN
   git checkout main          # submodules are often in "detached HEAD"; get on a branch first
   git pull                   # pick up any changes others pushed to the fork
   # ... make your changes ...
   git add <files>
   git commit -m "Describe the FBCNN change"
   git push origin main
   ```

2. **Update the pointer in the parent repo:**

   ```bash
   cd ../..                   # back to the project root
   git add third_party/FBCNN
   git commit -m "Update FBCNN submodule"
   git push
   ```

Always push the submodule **before** the parent repo. Otherwise the parent points to a commit that exists only on your machine, and other people's `git submodule update` will fail. To have git check this for you, run:

```bash
git push --recurse-submodules=check      # refuses to push if submodule commits aren't pushed
# or
git push --recurse-submodules=on-demand  # pushes the submodule automatically first
```

`git status` in the project root shows `modified: third_party/FBCNN (new commits)` when the pointer needs to be committed.

## Downloading the FBCNN checkpoint

The weights are too large for git (~288 MB), and `checkpoints/` is git-ignored. Download the pretrained color FBCNN model from the [official FBCNN v1.0 release](https://github.com/jiaxi-jiang/FBCNN/releases/tag/v1.0) into `checkpoints/`:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/fbcnn_color.pth \
  https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth
```

(or `wget -O checkpoints/fbcnn_color.pth <url>`)

Expected result:

```
checkpoints/
└── fbcnn_color.pth   # 287,755,111 bytes
```

The same release also has `fbcnn_gray.pth` and `fbcnn_gray_double.pth` for grayscale and double-JPEG experiments. Download them the same way by changing the filename in the URL.

> Note: FBCNN's own test scripts (e.g. `third_party/FBCNN/main_test_fbcnn_color.py`) look for weights in `third_party/FBCNN/model_zoo/`. When running those scripts directly, either point `model_pool` at `../../checkpoints` or symlink the file:
>
> ```bash
> mkdir -p third_party/FBCNN/model_zoo
> ln -s ../../../checkpoints/fbcnn_color.pth third_party/FBCNN/model_zoo/fbcnn_color.pth
> ```
>
> The symlink appears as an untracked file in the submodule, so don't commit it.

## BSD100 evaluation

### What the benchmark measures

The [BSD100 notebook](Notebooks/swin-bsd100-comparison.ipynb) compares
Swin-FBCNN window sizes 4, 7, 8, and 16 with DnCNN-3 (a proxy for DnCNN-QF)
and an IRCNN adaptation that enforces JPEG quantization constraints.
The Swin results use the seed-42 checkpoints selected by validation PSNR.

All methods use the same 100 grayscale references and the same OpenCV JPEG
inputs at quality factors 10, 20, 30, and 40. We report PSNR, SSIM, and PSNR-B
per image and as means across the 100 images at each quality factor. The
separate CPU test reports the median of ten forward passes after three
warm-ups, using one 512 × 512 grayscale input and four CPU threads.

### Reproduce the run

1. From the repository root, initialise FBCNN and SwinIR with
   `git submodule update --init --recursive` and install the dependencies
   with `python -m pip install -r requirements.txt`. The reported run used
   PyTorch 2.8.0 and `opencv-python==4.14.0.94`. Use the same OpenCV build
   if the notebook's JPEG verification fails.
2. Download the [BSD100 high-resolution archive](https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz)
   and place the 100 reference PNGs directly in `data/bsd100/originals/`.
   The [Berkeley dataset page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/)
   offers downloads for non-commercial research and educational use.
   Because the page does not explicitly grant redistribution permission,
   we link to the archive and keep the images out of the repository.
   The notebook generates the grayscale references and JPEGs locally.
3. Obtain the trained seed-42 checkpoints and place them under
   `checkpoints/w4_seed42_gray/`, `checkpoints/w7_seed42_gray/`,
   `checkpoints/w8_seed42_gray/`, and `checkpoints/w16_seed42_gray/`.
   Each folder should contain its `best.pth`. The notebook verifies the
   checkpoint files against the hashes recorded for the evaluated runs.
4. The submodule command in step 1 checks out the pinned KAIR revision
   under `third_party/KAIR/`. To rerun the baselines, place the released
   [DnCNN-3 weights](https://github.com/cszn/KAIR/releases/download/v1.0/dncnn3.pth)
   and [IRCNN weights](https://github.com/cszn/KAIR/releases/download/v1.0/ircnn_gray.pth)
   in `third_party/KAIR/model_zoo/`.
5. Run the notebook from the repository root or `Notebooks/`. It reuses
   completed scores from the local cache when available. To measure CPU
   latency again, set `MEASURE_CPU_LATENCY = True` in the final cell and
   run it on an idle machine.

### Results

The consolidated results are in [results/BSD100/](results/BSD100/).

| File | Contents |
| --- | --- |
| [`per_image.csv`](results/BSD100/per_image.csv) | PSNR, SSIM, and PSNR-B by method, image, and quality factor |
| [`comparison.csv`](results/BSD100/comparison.csv) | Mean scores by method and quality factor |
| [`cpu_latency.csv`](results/BSD100/cpu_latency.csv) | Median CPU inference time and parameter count for each Swin window |

Restored images and intermediate scores are saved locally in
`results/bsd100_gray/`.
