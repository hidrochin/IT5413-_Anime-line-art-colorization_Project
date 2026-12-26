# Reference-Based Anime Line-Art Colorization

A controlled comparison of a GAN, a diffusion-type model trained from scratch, and a large pretrained
diffusion model on the same task, data, and metrics: given a line-art sketch and a color reference
image of the same character, color the sketch so it matches the reference.

**Status (26 Dec 2026): all training, sampling and scoring is finished.** Every model ran on Kaggle T4 GPUs, and the
shared `scripts/evaluate.py` scored its test outputs in all three test modes (5 seeds each):

- **Model A** (GAN): 60,000 training steps (`gan`), a no-dropout ablation (`gan_nodrop`), and an SCFT cross-attention
  + SpectralNorm + EMA variant (`gan_scft`, best val LPIPS at step 38k; see
  [`docs/model_a_progress.md`](docs/model_a_progress.md)).
- **Model B** (flow matching): 120k training steps; sweeps over sampling steps (RQ2) and CFG weight (RQ1).
- **Model C** (SD1.5 + ControlNet + IP-Adapter): tuned on val, zero-shot and with a rank-8 LoRA; an IP-Adapter scale
  sweep (RQ1) and a sampling-steps sweep (RQ2).

Main findings (self_ref = the reference is a warped copy of the ground truth; cross_ref = another drawing of an unseen
character):

| | self_ref PSNR ↑ | MS-SSIM ↑ | LPIPS ↓ | FID ↓ | cross_ref FID ↓ | CLIP ↑ | s/image (T4) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GAN | 20.82 | 0.862 | 0.132 | 31.9 | 78.9 | 0.766 | 0.006 |
| GAN+SCFT | **22.92** | **0.920** | **0.083** | **23.4** | 69.1 | 0.780 | 0.008 |
| Flow | 20.38 | 0.881 | 0.114 | 24.3 | **62.2** | 0.842 | 0.39 |
| SD (zero-shot) | 11.71 | 0.567 | 0.299 | 53.1 | 71.9 | 0.814 | 2.45 |
| SD+LoRA | 16.05 | 0.755 | 0.201 | 51.5 | 62.6 | **0.851** | 2.37 |

- **Fidelity:** GAN+SCFT wins with a warped copy of the drawing. With a new drawing, Flow and SD+LoRA are best on FID
  (a tie), and SD+LoRA is best on CLIP.
- **Diversity (RQ1):** at the same LPIPS as GAN (≈ 0.13), Flow (w = 4) is 3.8× more varied (95% bootstrap interval
  3.63–3.95).
- **Speed (RQ2):** Flow reaches its best LPIPS at 4–8 Euler steps; SD is flat from 4 steps.
- **Pretrained vs task-trained (RQ3):** Flow is more faithful than SD at about 1/6 of the time. The systems differ in
  more than pretraining.
- **User study:** a pilot with 1 rater only, so it supports no claim.

Result tables: [`results/table_self_ref.md`](results/table_self_ref.md),
[`table_cross_ref.md`](results/table_cross_ref.md), [`table_shuffled_ref.md`](results/table_shuffled_ref.md).
Figures are in [`results/figures/`](results/figures/): diversity vs fidelity, quality vs steps, sample grids. Bootstrap
intervals: [`results/bootstrap_self_ref.csv`](results/bootstrap_self_ref.csv). Training logs:
`results/{gan,gan_scft,flow,controlnet_lora}_train_log.csv`.

Not run (limitations): the no-warp ablation, CLIP vs DINOv2 as the reference encoder, an anime SD1.5 base, and a LoRA
rank sweep. See
[`Reference-Based Anime Line-Art Colorization.md`](<Reference-Based Anime Line-Art Colorization.md>) for the full
design document — task definition, dataset, model architectures, evaluation plan, task assignment, and timeline.

## Using the dataset

The full dataset lives on Kaggle as the output of the private notebook
[`hydrochii/anime-colorization-data`](https://www.kaggle.com/code/hydrochii/anime-colorization-data)
(version 3, run on 27 Oct 2026). It downloaded the Hugging Face mirror
`ComputerVisionAnimeProject/AnimeFaceColorization` once, made the splits, and saved everything as the
notebook's output. You never need to download the mirror again.

**Access:** the notebook is private. Send your Kaggle username to the notebook owner, who adds you under
*Share → Collaborators*. After that it shows up when you add inputs to your own notebooks.

### What is in the output

| File | What it is |
| --- | --- |
| `AnimeFaceColorization.tar` | The whole mirror (8.6 GB, uncompressed tar): `sketch/<group>/…` and `reference/<group>/…`, 256×256 |
| `splits/train.txt`, `val.txt`, `test.txt`, `test_cross.txt` | Image ids per split |
| `splits/cross_ref_pairs.csv`, `shuffled_ref_pairs.csv` | Which reference goes with which sketch in `cross_ref` / `shuffled_ref` mode |
| `stats.txt`, `previews/*.png` | Dataset counts, and sketch / target / reference grids for each mode |

What the data contains:

| | Count |
| --- | --- |
| Sketch–color pairs | 106,134 in 30,752 groups (a group is one folder) |
| AnimeDiffusion groups | 30,579 (each: 1 original drawing + 2 deformed copies) |
| moeimouto characters | 173 (14,397 drawings; 32–161 per character, median 80) |

The splits (made by `scripts/make_splits.py` with a fixed seed; never regenerate them yourself):

| Split | Images | Used for |
| --- | --- | --- |
| `train` | 98,123 (29,133 groups, deformed copies included) | Training |
| `val` | 1,000 | All tuning and checkpoint selection |
| `test` | 579 AnimeDiffusion originals | `self_ref` and `shuffled_ref` evaluation |
| `test_cross` | 600 (40 held-out moeimouto characters × 15 drawings) | `cross_ref` evaluation |

A whole group always stays in one split, so deformed copies of a test image never appear in training,
and none of the 40 `test_cross` characters is in training.

`test` holds 579 randomly chosen AnimeDiffusion originals, not the official AnimeDiffusion test list (we
do not have it yet). When it arrives the splits are remade once with `--test-ids` and the team is told.

### In a Kaggle notebook

1. In the notebook editor: *Add Input → Notebooks →* search `anime-colorization-data` → *Add*.
2. Turn on *Internet* (needed for `git clone` and `pip`).
3. Run this setup cell first:

```python
import glob, os

!git clone -q -b main https://github.com/hidrochin/IT5413-_Anime-line-art-colorization_Project.git /kaggle/working/repo
%cd /kaggle/working/repo
!pip install -q -r requirements.txt

# Unpack the data to /kaggle/temp (not saved with the notebook, so it does not fill your output).
TAR = glob.glob("/kaggle/input/**/AnimeFaceColorization.tar", recursive=True)[0]
!mkdir -p /kaggle/temp && tar -xf {TAR} -C /kaggle/temp
os.environ["ANIME_DATA_ROOT"] = "/kaggle/temp/AnimeFaceColorization"
os.environ["ANIME_SPLITS_DIR"] = os.path.join(os.path.dirname(TAR), "splits")
```

Set the two environment variables **before** importing anything from `src`: the loader reads them at
import time. They are also passed on to `!python -m scripts.…` commands run from the same notebook.
`ANIME_SPLITS_DIR` points at the splits in the attached output. The same files are committed in `splits/`,
which is used when the variable is not set.

### Loading samples

Every script and model uses the same loader, `build_dataset(split, mode)`:

```python
from src.data import build_dataset

train = build_dataset("train", "train")      # reference = target with a random warp + flip + crop
val = build_dataset("val", "self_ref")       # fixed warp per image: use for validation
test = build_dataset("test", "self_ref")     # also "shuffled_ref"; test_cross uses "cross_ref"

x = train[0]
# x["id"]: str; x["sketch"]: (1,256,256); x["target"]: (3,256,256); x["reference"]: (3,256,256); all in [-1, 1]
```

Wrap it in a normal `torch.utils.data.DataLoader`. Every sketch already goes through the shared clean-up
(black lines on white, `src/data/sketch.py`), so do not add your own. To see what the loader returns:
`python -m scripts.preview_dataset --split train --mode train`.

### Working locally

Do not download the 8.6 GB tar to your laptop. For smoke tests, download a few folders of the mirror into
`data/AnimeFaceColorization/` (the default data root) and run against them, or run `uv run pytest -q`, which
uses fake data and downloads nothing.

## At a glance

| | |
| --- | --- |
| Task | Line-art sketch + color reference → colored anime face |
| Data | [AnimeFaceColorization (Hugging Face mirror)](https://huggingface.co/datasets/ComputerVisionAnimeProject/AnimeFaceColorization), 256×256; the committed splits in `splits/` (see [Using the dataset](#using-the-dataset)) |
| Model A | Reference-conditioned pix2pix GAN, trained from scratch |
| Model B | Latent flow-matching model with DINOv2 reference cross-attention, trained from scratch |
| Model C | Stable Diffusion 1.5 + ControlNet (line-art) + IP-Adapter, pretrained, zero-shot / optional LoRA |
| Main question | Do diffusion-type models trade fidelity for diversity better than a GAN? |
| Compute | Free Kaggle T4 GPUs, 3 team members |

## Running the models on Kaggle

Each model has one entry notebook. All of them clone this repo, attach the data notebook's output as shown above,
train with the shared loader on the committed splits, write test outputs with `scripts/sample.py` and score them
with `scripts/evaluate.py`.

| Notebook | Model | Main steps |
| --- | --- | --- |
| [`notebooks/data_kaggle.ipynb`](notebooks/data_kaggle.ipynb) | – | Download the mirror once, make splits + pair files + previews (CPU) |
| [`notebooks/gan_kaggle.ipynb`](notebooks/gan_kaggle.ipynb) | A | Smoke run → `scripts/train_gan.py` (`configs/gan.yaml`, `configs/gan_scft.yaml`) → sample with dropout on, plus the `gan_nodrop` ablation |
| [`notebooks/flow_kaggle.ipynb`](notebooks/flow_kaggle.ipynb) | B | Latent cache + VAE ceiling → `scripts/train_flow.py` (`configs/flow.yaml`) → sample, steps sweep, CFG-weight sweep |
| [`notebooks/controlnet_kaggle.ipynb`](notebooks/controlnet_kaggle.ipynb) | C | Reference check → tuning on val → sample; LoRA training (`scripts/train_lora.py`); IP-Adapter scale sweep |

How a notebook is used:

- The first code cell has `RUN_*` switches; each Kaggle session turns on only the steps it needs.
- Long jobs run over several sessions. To continue, attach the notebook's own previous version as an input:
  training resumes from its checkpoints, and existing `outputs/` and `results/` are copied in. Every step
  skips work whose files already exist.
- Only runs with a complete set of PNGs (every test id × 5 seeds) are scored. Copy the new
  `results/*.csv` (and a few sample grids) into the repo and commit them. Never commit checkpoints or
  generated images.

The same scripts run locally from the repo root as `python -m scripts.<name>` (each has `--help`).

## Repository structure

```text
.
├── README.md
├── pyproject.toml, uv.lock     # local environment (uv sync)
├── requirements.txt            # Kaggle environment (leaves torch/torchvision to Kaggle)
├── configs/                    # gan.yaml, flow.yaml, controlnet.yaml
├── splits/                     # train/val/test/test_cross.txt, cross_ref_pairs.csv, shuffled_ref_pairs.csv
├── src/
│   ├── data/                   # build_dataset, TPS warp, sketch clean-up
│   ├── models/
│   │   ├── gan/                # Model A
│   │   ├── flow/               # Model B
│   │   └── controlnet/         # Model C
│   ├── metrics/                # pixel, LPIPS/diversity, edge-F1, Lab/CLIP, FID/KID/FD-DINOv2
│   ├── colorizer.py            # shared Colorizer interface
│   └── utils/                  # checkpointing, EMA, logging, seeding, VAE
├── scripts/
│   ├── make_splits.py, make_pairs.py, preview_dataset.py
│   ├── train_gan.py, cache_latents.py, train_flow.py, tune_controlnet.py, train_lora.py
│   ├── sample.py               # writes outputs/<model>/<mode>/<id>_s<seed>.png + results/speed.csv
│   ├── evaluate.py             # all metrics -> results/<model>_<mode>.csv
│   └── make_results_table.py, plot_*.py, build_user_study.py, analyze_user_study.py
├── notebooks/                  # Kaggle entry notebooks (data + one per model)
├── tests/                      # unit tests with fake data (uv run pytest -q)
├── results/                    # CSV tables and figures (committed)
└── outputs/                    # generated images (not committed)
```

## Team

Each member owns one model end to end plus one shared technical component:

| Member | Model | Shared component |
| --- | --- | --- |
| Member 1 | Model A — Reference GAN | Data pipeline (download, splits, augmented self-reference) |
| Member 2 | Model B — Latent flow matching | Latent caching + sampling harness |
| Member 3 | Model C — SD1.5 + ControlNet + IP-Adapter | Evaluation script + plots |

## References

The full reading list (task/data, model, and evaluation papers) is in Section 12 of the design
document.
