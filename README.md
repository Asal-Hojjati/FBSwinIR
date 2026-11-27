# JPEG Artifacts Removal with Frequency-Aware Swin Transformer
cisc867-project, Fall 2026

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
