# JPEG Artifact Removal with a Frequency-Aware Swin Transformer

CISC 867 Deep Learning · Fall 2026

[![Weights on Hugging Face](https://img.shields.io/badge/Hugging%20Face-FBSwinIR%20weights-yellow?logo=huggingface)](https://huggingface.co/alisedighmoghadam/FBSwinIR)

Does matching attention windows to JPEG's 8 × 8 blocks help or hurt
blind artifact removal? To investigate, we replace FBCNN's convolutional
backbone with a full-resolution Swin backbone (FBSwinIR) and compare
7 × 7 and 8 × 8 windows, with 4 × 4 and 16 × 16 as additional comparisons.
Ablations remove the shifted windows, offset the window grid against the
JPEG grid, and remove FBCNN's quality-factor heads.

We train on JPEG-compressed COCO images, fine-tune FBCNN as a baseline, and
evaluate on Classic5, LIVE1, and grayscale BSD100.

- **Code:** this repository, [github.com/Asal-Hojjati/FBSwinIR](https://github.com/Asal-Hojjati/FBSwinIR)
- **Trained weights and model card:** [huggingface.co/alisedighmoghadam/FBSwinIR](https://huggingface.co/alisedighmoghadam/FBSwinIR)

The model was called Swin-FBCNN while it was being built. That name survives in
the code and saved runs: the model class `SwinFBCNN`, the folders
`checkpoints/swin_fbcnn/` and `results/swin_fbcnn/`, and the executed
notebooks `swin-fbcnn_<run>.ipynb` of the runs already saved.

This README explains how to get the code and reproduce every result:

1. [Get the code](#1-get-the-code)
2. [Set up the environment](#2-set-up-the-environment)
3. [Get the data and pretrained weights](#3-get-the-data-and-pretrained-weights)
4. [Reproduce the results](#4-reproduce-the-results)
5. [Repository layout](#5-repository-layout)
6. [Reproducibility notes](#6-reproducibility-notes)
7. [For contributors: changing a submodule](#7-for-contributors-changing-a-submodule)

**Quick check without a GPU.** Every trained run's per-image scores are in
`results/`, so you can recompute the paper's main tables in a few seconds
([section 4.1](#41-check-the-reported-numbers-no-gpu)).

---

## 1. Get the code

The repository uses three git submodules, so clone it with `--recurse-submodules`:

```bash
git clone --recurse-submodules https://github.com/Asal-Hojjati/FBSwinIR.git
cd FBSwinIR
```

| Submodule | What it is | Used for |
| --- | --- | --- |
| `third_party/FBCNN/` | Our fork of [FBCNN](https://github.com/jiaxi-jiang/FBCNN) ([alisedighmoghadam/FBCNN](https://github.com/alisedighmoghadam/FBCNN)). It adds a COCO fine-tuning config and a COCO test script | FBCNN baselines and fine-tuning; image I/O and the PSNR, SSIM and PSNR-B code everywhere |
| `third_party/SwinIR/` | [SwinIR](https://github.com/JingyunLiang/SwinIR), unmodified ([fork](https://github.com/alisedighmoghadam/SwinIR)) | The Swin Transformer layers of FBSwinIR |
| `third_party/KAIR/` | [KAIR](https://github.com/cszn/KAIR), pinned | DnCNN-3 and IRCNN baselines on BSD100 |

If you already cloned without `--recurse-submodules`, the `third_party/`
folders are empty. Fetch them with:

```bash
git submodule update --init --recursive
```

A plain `git pull` doesn't update the submodules. To update later, run:

```bash
git pull --recurse-submodules
git submodule update --init --recursive
```

The FBSwinIR notebooks never modify `third_party/`. They load
`third_party/SwinIR/models/network_swinir.py` and
`third_party/FBCNN/utils/utils_image.py` directly by file path.

---

## 2. Set up the environment

Use Python 3.12 (see `requirements.txt`). From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyterlab       # or open the notebooks in VS Code
```

- **CUDA:** for a CUDA build of PyTorch, follow https://pytorch.org/get-started/locally/
  before installing the requirements.
- **Versions used:** the BSD100 evaluation used PyTorch 2.8.0 and
  `opencv-python==4.14.0.94`. Use that OpenCV build if the BSD100 notebook's
  JPEG check fails (section 4.6).
- **Hardware:**
  - Training needs an NVIDIA GPU. We trained on Google Colab A100s.
  - Everything else runs on a CPU, or on an Apple GPU through PyTorch's `mps`
    backend: the FBCNN baselines, the BSD100 evaluation and the table checks.
    Every notebook picks `cuda`, then `mps`, then `cpu`.
- **Working folder:** run the notebooks from the `Notebooks/` folder, which is
  where Jupyter starts them. They find the data through paths relative to it.

---

## 3. Get the data and pretrained weights

| What | Where it must go | How to get it |
| --- | --- | --- |
| COCO minitrain 10k (training) | `data/coco/coco_minitrain_10k/` | Download (below). Colab downloads it automatically |
| Classic5 (5 grayscale images) | `third_party/FBCNN/testsets/Classic5/`, copied to `data/classic5/` | Comes with the FBCNN submodule and the repo |
| LIVE1, grayscale | `third_party/FBCNN/testsets/LIVE1_gray/` | Comes with the FBCNN submodule |
| LIVE1, colour | `data/live1/` | In the repo. The clean references are the names in the first column of `data/live1/jpeginfo.txt` |
| BSD100 (grayscale evaluation) | `data/bsd100/originals/` | Download (section 4.6) |
| FBCNN pretrained weights | `checkpoints/fbcnn_color.pth`, `checkpoints/fbcnn_gray.pth` | Download (below) |
| DnCNN-3 and IRCNN weights | `third_party/KAIR/model_zoo/` | Download (section 4.6) |
| Trained FBSwinIR checkpoints | `checkpoints/swin_fbcnn/<run>/best.pth` | Download from Hugging Face ([*Skip training*](#skip-training-evaluate-our-checkpoints) in section 4.4), or train them (section 4.4). Not in git, because `checkpoints/` is git-ignored |

The notebooks generate every JPEG-compressed version (`data/*_Q10/` to
`data/*_Q40/`). These folders are git-ignored.

**COCO minitrain 10k** (Kaggle dataset [banuprasadb/coco-minitrain-10k](https://www.kaggle.com/datasets/banuprasadb/coco-minitrain-10k), about 2.3 GB):

```bash
mkdir -p data/coco
curl -L -o data/coco/coco-minitrain-10k.zip \
  https://www.kaggle.com/api/v1/datasets/download/banuprasadb/coco-minitrain-10k
unzip -q data/coco/coco-minitrain-10k.zip -d data/coco/
ls data/coco/coco_minitrain_10k/images/train2017 | wc -l   # 10000
```

If Kaggle refuses the download, log in on the dataset page and download it
there. You can also use `kagglehub.dataset_download("banuprasadb/coco-minitrain-10k")`,
which is what the Colab notebooks do. Then unzip or link it so that the
folder above exists.

**FBCNN weights** (official [v1.0 release](https://github.com/jiaxi-jiang/FBCNN/releases/tag/v1.0), about 288 MB each):

```bash
mkdir -p checkpoints
curl -L -o checkpoints/fbcnn_color.pth https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth
curl -L -o checkpoints/fbcnn_gray.pth  https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_gray.pth
```

`fbcnn_color.pth` is 287,755,111 bytes. FBCNN's own test scripts look for
weights in `third_party/FBCNN/model_zoo/`. If you run those scripts directly,
link the files there, and don't commit the links:
`ln -s ../../../checkpoints/fbcnn_color.pth third_party/FBCNN/model_zoo/`.

---

## 4. Reproduce the results

| Result in the report | Notebook or script | Hardware | Output |
| --- | --- | --- | --- |
| Main table (FBSwinIR column) and window-size table (mean ± std over seeds) | Check: section 4.1. Evaluate our checkpoints or train: `Notebooks/FBSwinIR.ipynb` (4.4) | Check: CPU. Evaluate: CPU or GPU. Train: GPU | `results/swin_fbcnn/<run>/` |
| Component ablations (shift, grid offset, QF heads) | `Notebooks/FBSwinIR-ablations.ipynb` (4.5) | GPU | `results/swin_fbcnn_ablations/<run>/` |
| BSD100 tables, BSD100 CPU latency, BSD100 crops | `Notebooks/swin-bsd100-comparison.ipynb` (4.6) | CPU or Apple GPU | `results/BSD100/` |
| FBCNN reproduction and baselines | Section 4.2 notebooks | CPU or Apple GPU | `results/fbcnn_pretrained*/`, `results/fbcnn_finetuned/` |
| FBCNN fine-tuned on COCO | Section 4.3 | GPU | `results/fbcnn_finetune_coco/` |
| GFLOPs and 256 × 256 CPU latency (complexity table) | Not in the repository yet | – | – |

### 4.1 Check the reported numbers (no GPU)

`results/swin_fbcnn/<run>/benchmark_metrics.csv` holds the per-image
Classic5 and LIVE1 scores of each of the 11 trained runs:

- windows 4, 7 and 8 with seeds 42, 56 and 100
- window 16 with seeds 42 and 56; the seed-100 run didn't finish

From the repository root:

```bash
python - <<'EOF'
import glob
import pandas as pd

runs = pd.concat([pd.read_csv(f) for f in glob.glob("results/swin_fbcnn/*/benchmark_metrics.csv")])
metrics = ["swin_psnr", "swin_ssim", "swin_psnrb"]
per_seed = runs.groupby(["benchmark", "quality", "window", "seed"])[metrics].mean()
per_window = per_seed.groupby(["benchmark", "quality", "window"])

print(per_window.agg(["mean", "std"]).round(3))                  # window-size table: mean ± std over seeds
print(per_window.mean().groupby(["benchmark", "quality"]).mean().round(3))   # main table: average of the 4 windows
EOF
```

The results match the report to within 0.001 dB. The report rounded each
run's summary to three decimals before averaging.

### 4.2 FBCNN reproduction and baselines

These need the FBCNN weights from section 3. Open each notebook in
`Notebooks/` and run all its cells:

| Notebook | What it does | Output |
| --- | --- | --- |
| `fbcnn-pretrained-grayscale-classic5.ipynb` | Grayscale FBCNN on Classic5 (OpenCV JPEG, as in `main_test_fbcnn_gray.py`), compared with the paper's table. It matches within 0.005 dB | `results/fbcnn_pretrained_gray/` |
| `jepeg-generation-pipeline.ipynb` | Compresses LIVE1 colour with Pillow at QF 10–40, then runs colour FBCNN. Skip its first two cells, which set up an environment | `data/live1_Q*/`, `results/fbcnn_pretrained/metrics.csv` |
| `fbcnn-coco-subset-test.ipynb` | Colour FBCNN on the first 50 COCO val2017 images. Needs COCO | `results/fbcnn_pretrained/coco_val_small_metrics.csv` |
| `fbcnn-finetuned-live1-test.ipynb` | The fine-tuned FBCNN (`checkpoints/65000_G.pth`, section 4.3) on LIVE1 colour | `results/fbcnn_finetuned/metrics.csv` |
| `fbcnn-learning-curves.ipynb` | Plots the fine-tuning curves from the committed CSVs | `results/fbcnn_finetune_coco/fbcnn_learning_curves.png` |

These older notebooks import FBCNN with `from utils import utils_image`.
That works locally, but on Colab an installed `utils` package hides FBCNN's
folder. Run them locally.

### 4.3 Fine-tune FBCNN on COCO

This uses FBCNN's own training script with our config,
`third_party/FBCNN/options/train_fbcnn_color_finetune.json`. The config:

- starts from `fbcnn_color.pth`
- uses 96 × 96 patches, batch size 32 and learning rate 1e-5, halved at 20k, 40k and 60k iterations
- validates on the first 50 COCO val2017 images at QF 10 every 5,000 iterations

We trained on an A100, which took about 2 hours for 65,000 iterations.

```bash
# The 50 validation images (the first 50 val2017 files, sorted)
mkdir -p data/coco/val_small
ls data/coco/coco_minitrain_10k/images/val2017/*.jpg | sort | head -n 50 | xargs -I{} cp {} data/coco/val_small/

cd third_party/FBCNN
mkdir -p deblocking/FBCNN-Color-finetune/models
cp ../../checkpoints/fbcnn_color.pth deblocking/FBCNN-Color-finetune/models/0_G.pth   # the starting point
python main_train_fbcnn.py -opt options/train_fbcnn_color_finetune.json
```

- **Workers:** set `dataloader_num_workers` in the config to your number of CPU cores.
- **Stopping:** the script runs until you stop it. We stopped it after the
  validation at iteration 65,000.
- **Afterwards:** copy `deblocking/FBCNN-Color-finetune/models/65000_G.pth` to
  `checkpoints/`. Fine-tuning changed PSNR by less than 0.03 dB.

### 4.4 Train FBSwinIR (the window-size study)

We trained on Google Colab. Outputs go to your Google Drive, so a disconnect
loses nothing.

1. **Open the notebook:**
   https://colab.research.google.com/github/Asal-Hojjati/FBSwinIR/blob/main/Notebooks/FBSwinIR.ipynb
2. **Pick a GPU:** *Runtime → Change runtime type*, choose an A100.
3. **Nothing to set up for the code.** The first setup cell clones this
   public repository with its submodules into `/content/cisc867-project`, mounts
   Google Drive and downloads COCO.
4. **Choose the run** in the *Run settings* cell at the top: `WINDOW_SIZE`
   (4, 7, 8 or 16), `SEED` (42, 56 or 100) and `N_CHANNELS = 1`. To train
   more runs at the same time on the same GPU, list them in `ALSO_RUN` as
   `(window, seed)` pairs, e.g. `ALSO_RUN = [(7, 42)]`. Use `ALSO_RUN = []`
   to train only one run.
5. **Run it:** *Runtime → Run all*, and allow Google Drive access when asked.
   The notebook downloads COCO, trains for 100,000 iterations with a progress
   bar, picks `best.pth` by validation PSNR, and evaluates on Classic5 and LIVE1.
6. **If Colab disconnects,** run all cells again. Each run resumes from its last
   checkpoint, saved every 2,000 iterations.

**Outputs:** each run writes to `MyDrive/cisc867-project/checkpoints/swin_fbcnn/<run>/`
and `MyDrive/cisc867-project/results/swin_fbcnn/<run>/`, where `<run>` is
e.g. `w8_seed42_gray`. The results folder holds:

- `config.json`, `train_log.csv` and `learning_curves.png`
- `benchmark_metrics.csv` (per image) and `benchmark_summary.csv`
- the restored images
- for background runs, also `background.log` and the executed notebook

To add a run to the repository, copy its results folder into
`results/swin_fbcnn/`, leaving out the restored images.

**Runs in the report:** windows 4, 7 and 8 with seeds 42, 56 and 100, and
window 16 with seeds 42 and 56.
- **Timing:** one w = 8 run alone took about 4 hours on an A100. Runs that
  share a GPU are slower each, and w = 16 is the slowest.
- **GPU memory:** we paired runs on one GPU. Two runs with w ≤ 8 fit on a
  40 GB A100. For pairs that include w = 16, plan on the 80 GB A100.
- **Validation checks:** each validation line reports the QF error and a
  *controller* check, the PSNR gain on QF-10 patches when the model is told
  QF 10 rather than 40. The controller check should turn positive within
  about 20,000 iterations.

**Training without Colab:**
- Open the same notebook in Jupyter on a machine with a CUDA GPU, with COCO in
  `data/coco/` (section 3), and set `ALSO_RUN = []`.
- Background runs only work on Colab.
- Outputs go to the repository's `checkpoints/swin_fbcnn/` and `results/swin_fbcnn/`.

#### Skip training: evaluate our checkpoints

Our trained checkpoints are on Hugging Face at
[huggingface.co/alisedighmoghadam/FBSwinIR](https://huggingface.co/alisedighmoghadam/FBSwinIR),
in its `swin_fbcnn/` folder, with one subfolder per run: `swin_fbcnn/w8_seed42_gray/best.pth`,
`swin_fbcnn/w7_seed42_gray/best.pth`, and so on. Each subfolder also has `last.pth`, the
checkpoint for resuming training; evaluation only needs `best.pth`.

The notebook has no setting for a checkpoint path. It looks for
`checkpoints/swin_fbcnn/<run>/best.pth`, where `<run>` is built from the *Run
settings*, e.g. `w8_seed42_gray`. So put the file exactly where training would
have saved it, keeping the folder and file names unchanged, and turn training off.

1. **Put the checkpoint in place.** For the run `w8_seed42_gray`:
   - **On Colab**, the path is
     `MyDrive/cisc867-project/checkpoints/swin_fbcnn/w8_seed42_gray/best.pth`.
     Either download `swin_fbcnn/w8_seed42_gray/best.pth` from Hugging Face and
     upload it to that folder in Google Drive,
     or add a new cell at the top of the notebook and run it once:
     ```python
     from google.colab import drive
     from huggingface_hub import snapshot_download

     drive.mount("/content/drive")
     # Keeps the Hugging Face folders, so the file lands in checkpoints/swin_fbcnn/w8_seed42_gray/
     snapshot_download("alisedighmoghadam/FBSwinIR", allow_patterns=["swin_fbcnn/w8_seed42_gray/best.pth"],
                       local_dir="/content/drive/MyDrive/cisc867-project/checkpoints")
     ```
   - **Locally**, the path is `checkpoints/swin_fbcnn/w8_seed42_gray/best.pth`
     inside the repository. From the repository root:
     ```bash
     pip install huggingface_hub
     python -c "from huggingface_hub import snapshot_download; snapshot_download('alisedighmoghadam/FBSwinIR', allow_patterns=['swin_fbcnn/w8_seed42_gray/best.pth'], local_dir='checkpoints')"
     ```
   - For all 11 runs, use `allow_patterns=["swin_fbcnn/*/best.pth"]`.
2. **Match the Run settings to the checkpoint:** `WINDOW_SIZE = 8`, `SEED = 42`,
   `N_CHANNELS = 1`. Set `ALSO_RUN = []`; otherwise, on Colab, the runs listed
   there start training in the background.
3. **Turn training off:** in the *2. Configuration* cell, set `RUN_TRAINING = False`.
4. **Run all cells.**
   - The data section still runs, so the notebook still needs COCO. Colab
     downloads it automatically; locally, see section 3.
   - Training is skipped. Section 7 evaluates `best.pth` on Classic5 and LIVE1,
     section 8 runs the flexible-control test, and section 9 measures CPU
     latency (locally only).
   - The scores are written to `results/swin_fbcnn/<run>/`, on Google Drive
     when on Colab. Locally, this overwrites the run's committed CSVs. The scores
     should match them, apart from tiny floating-point differences between machines.
   - The learning-curve plot needs the run's training log. On Colab, copy
     `results/swin_fbcnn/<run>/train_log.csv` from the repository into the run's
     results folder on Drive. Locally it is already in place.
5. **Repeat for each run** you want to evaluate. Section 10 (mean ± std over
   seeds) reads every run folder in `results/swin_fbcnn/`. On Colab that is
   the Drive folder, so it only includes the runs evaluated there. Section 4.1
   computes the same table from the committed CSVs without a GPU.

### 4.5 Ablations

`Notebooks/FBSwinIR-ablations.ipynb` is the same model and training with
three switches in its *Run settings* cell:

| Switch | Effect |
| --- | --- |
| `SHIFT = False` | No shifted-window layers |
| `GRID_OFFSET = 4` | Every layer's window grid is moved 4 px against the JPEG grid |
| `QF_HEADS = False` | No QF predictor, no controller and no QF loss |

Open it in Colab, as in section 4.4:
https://colab.research.google.com/github/Asal-Hojjati/FBSwinIR/blob/main/Notebooks/FBSwinIR-ablations.ipynb

The ablation runs in the report all use seed 42:

| Run | Run settings, or the matching `ALSO_RUN` entry |
| --- | --- |
| `w8_noshift_seed42_gray` | `WINDOW_SIZE = 8, SHIFT = False` |
| `w8_noshift_off4_seed42_gray` | `dict(window=8, shift=False, grid_offset=4)` |
| `w7_noshift_seed42_gray` | `WINDOW_SIZE = 7, SHIFT = False` |
| `w8_noheads_seed42_gray` | `dict(window=8, qf_heads=False)` |
| `w7_noheads_seed42_gray` | `dict(window=7, qf_heads=False)` |

- **Outputs:** runs save to `MyDrive/cisc867-project/{checkpoints,results}/swin_fbcnn_ablations/<run>/`.
  Each run's `benchmark_metrics.csv` gives the per-image mean ± std in the
  component-ablation table.
- **Sections 9 and 10** also need the main runs from section 4.4 on the same
  Drive. They compare every ablation with its reference run, and add two tests
  that need no training: a test-time JPEG-grid offset sweep and an oracle-QF test.
- **`EVAL_ONLY = True`** skips training and runs only sections 9 and 10. It
  needs no COCO, and it works with our checkpoints instead of your own runs.
  Section 9 counts a run as finished when it has both of these:
  - `checkpoints/swin_fbcnn/<run>/best.pth`, downloaded as in
    [*Skip training*](#skip-training-evaluate-our-checkpoints)
  - `results/swin_fbcnn/<run>/benchmark_metrics.csv`, plus that folder's
    `config.json`

  Locally, the repository already has the results folders. On Colab, copy
  each run's folder from the repository's `results/swin_fbcnn/` into
  `MyDrive/cisc867-project/results/swin_fbcnn/`. Our ablation checkpoints
  aren't published, so without your own ablation runs, section 10 has no
  ablations to compare.
- **Runtime deletion:** with `DELETE_RUNTIME_AT_END = True`, the notebook saves
  a log and a copy of itself with outputs to Drive, then deletes the Colab
  runtime when it finishes. Set it to `False` to keep the runtime.

### 4.6 BSD100 evaluation

The [BSD100 notebook](Notebooks/swin-bsd100-comparison.ipynb) compares
FBSwinIR with windows 4, 7, 8 and 16 against two baselines:

- DnCNN-3, as a proxy for DnCNN-QF
- an IRCNN adaptation that enforces JPEG quantization constraints

The Swin results use the seed-42 checkpoints selected by validation PSNR.

All methods use the same 100 grayscale references and the same OpenCV JPEG
inputs at quality factors 10, 20, 30, and 40. We report PSNR, SSIM, and PSNR-B
per image, and as means over the 100 images at each quality factor. The
separate CPU test reports the median of ten forward passes after three
warm-ups, using one 512 × 512 grayscale input and four CPU threads.

**Steps:**

1. Set up the submodules and environment (sections 1 and 2). The
   reported run used PyTorch 2.8.0 and `opencv-python==4.14.0.94`. Use the
   same OpenCV build if the notebook's JPEG verification fails.
2. **Get BSD100.** Download the [BSD100 high-resolution archive](https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz)
   and place the 100 reference PNGs directly in `data/bsd100/originals/`.
   - The [Berkeley dataset page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/)
     offers downloads for non-commercial research and educational use.
     Because the page doesn't explicitly allow redistribution, we link to
     the archive and keep the images out of the repository.
   - The notebook generates the grayscale references and JPEGs locally.
3. **Get the seed-42 checkpoints.** Place each one's `best.pth` in
   `checkpoints/w4_seed42_gray/`, `checkpoints/w7_seed42_gray/`,
   `checkpoints/w8_seed42_gray/` and `checkpoints/w16_seed42_gray/`.
   - To download ours from Hugging Face into those folders, run this from the
     repository root:
     ```bash
     python - <<'EOF'
     import shutil
     from pathlib import Path
     from huggingface_hub import hf_hub_download

     for window in (4, 7, 8, 16):
         run = f"w{window}_seed42_gray"
         Path("checkpoints", run).mkdir(parents=True, exist_ok=True)
         shutil.copy(hf_hub_download("alisedighmoghadam/FBSwinIR", f"swin_fbcnn/{run}/best.pth"),
                     Path("checkpoints", run, "best.pth"))
     EOF
     ```
     These are the files we evaluated, so they pass the hash check below.
   - This differs from where training saves them, `checkpoints/swin_fbcnn/<run>/`,
     so copy your own runs across.
   - The notebook checks each file against the SHA-256 hash of the checkpoint
     we evaluated, and with the best row of `results/swin_fbcnn/<run>/train_log.csv`.
     A checkpoint you trained yourself has different bytes. In that case:
     - update the expected hashes, best iterations and validation PSNRs in the
       `EXPECTED` table of the *Verify inputs and baselines* cell
     - copy your run's `train_log.csv` into `results/swin_fbcnn/<run>/`
4. **Get the baseline weights.** The submodule command checks out the pinned KAIR
   revision under `third_party/KAIR/`. Place the released
   [DnCNN-3 weights](https://github.com/cszn/KAIR/releases/download/v1.0/dncnn3.pth)
   and [IRCNN weights](https://github.com/cszn/KAIR/releases/download/v1.0/ircnn_gray.pth)
   in `third_party/KAIR/model_zoo/`.
5. **Run the notebook** from the repository root or `Notebooks/`.
   - It reuses completed scores from the local cache when available.
   - To force a device, set the `BSD100_DEVICE` environment variable, e.g. `cpu`.
   - To measure CPU latency again, set `MEASURE_CPU_LATENCY = True` in the
     final cell and run it on an idle machine.

The consolidated results are in [results/BSD100/](results/BSD100/):

| File | Contents |
| --- | --- |
| [`per_image.csv`](results/BSD100/per_image.csv) | PSNR, SSIM, and PSNR-B by method, image, and quality factor |
| [`comparison.csv`](results/BSD100/comparison.csv) | Mean scores by method and quality factor |
| [`cpu_latency.csv`](results/BSD100/cpu_latency.csv) | Median CPU inference time and parameter count for each Swin window |

Restored images and intermediate scores are saved locally in `results/bsd100_gray/`.

---

## 5. Repository layout

| Path | Contents |
| --- | --- |
| `Notebooks/FBSwinIR.ipynb` | FBSwinIR: model, training, Classic5 and LIVE1 evaluation, flexible-control test, aggregation over seeds |
| `Notebooks/FBSwinIR-ablations.ipynb` | Shift, grid-offset and QF-head ablations, plus the evaluation-only tests |
| `Notebooks/swin-bsd100-comparison.ipynb` | BSD100 evaluation against DnCNN-3 and IRCNN, and CPU latency |
| `Notebooks/fbcnn-*.ipynb`, `Notebooks/jepeg-generation-pipeline.ipynb` | FBCNN reproduction, baselines and fine-tuning |
| `data/` | `classic5/` and `live1/` are in the repo. COCO, BSD100 and the generated `*_Q*0/` JPEG folders are downloaded or generated, and git-ignored |
| `results/swin_fbcnn/<run>/` | Per-run config, training log, learning curves and benchmark scores for the 11 runs |
| `results/BSD100/` | BSD100 scores and CPU latency |
| `results/fbcnn_pretrained/`, `fbcnn_pretrained_gray/`, `fbcnn_finetuned/`, `fbcnn_finetune_coco/` | FBCNN baseline and fine-tuning results |
| `third_party/` | FBCNN, SwinIR and KAIR submodules (section 1) |
| `checkpoints/` | Model weights. Git-ignored |
| `requirements.txt` | Python dependencies |

---

## 6. Reproducibility notes

- **Data split.** The 10,000 COCO train2017 images are split 9,000 / 1,000 by
  image with a fixed seed (`SPLIT_SEED = 42`). The split is written to
  `data/coco_split/`. It's rebuilt identically in every session, so every run
  sees the same data and the same validation patches.
- **Seeds.** `SEED` (42, 56 or 100) sets weight initialization, patch sampling,
  augmentation and stochastic depth. cuDNN runs in deterministic mode.
- **Bit-exactness.** A run that resumes after a disconnect isn't bit-identical
  to an uninterrupted one. Different GPUs or library versions also give small
  numerical differences. So a retrained checkpoint gives nearly the same scores
  as ours, but not the same bytes.
- **JPEG encoders.** Training patches use Pillow. Classic5, LIVE1-gray and
  BSD100 use OpenCV, as in FBCNN's test protocol. LIVE1 colour uses Pillow.
  Both encoders use the standard IJG quantization tables.
- **Block-grid alignment.** Training patches are cut before compression, and
  benchmark images are compressed whole. So the JPEG block grid always starts
  at pixel (0, 0), and the model pads only the bottom and right edges, which
  keeps its window grid aligned with it.
- **Clean targets aren't perfectly clean.** COCO images are JPEGs themselves,
  so the training targets carry mild compression artifacts.

---

## 7. For contributors: changing a submodule

The parent repository only stores a pointer to a specific commit of each
submodule. If you change code in `third_party/FBCNN/`, push the submodule
first, then the parent. This needs write access to `alisedighmoghadam/FBCNN`.

```bash
cd third_party/FBCNN
git checkout main          # submodules are often in "detached HEAD"; get on a branch first
git pull
# ... make your changes ...
git add <files>
git commit -m "Describe the FBCNN change"
git push origin main

cd ../..                   # back to the project root
git add third_party/FBCNN
git commit -m "Update FBCNN submodule"
git push
```

If you push the parent first, it points to a commit that exists only on your
machine, and other people's `git submodule update` fails.
`git push --recurse-submodules=check` refuses such a push, and
`--recurse-submodules=on-demand` pushes the submodule automatically first.
