# Reference-Based Anime Line-Art Colorization

Given a line-art sketch and a color reference image of the same character, color the sketch so that it matches the
reference. This repo compares three kinds of generative model on the same data, splits, seeds and metrics:

| Name | Model | Trained on our data | Code |
| --- | --- | --- | --- |
| **GAN** (`gan`) | Model A: pix2pix U-Net + PatchGAN, reference as extra input channels | from scratch | `src/models/gan/` |
| **GAN+SCFT** (`gan_scft`) | Model A with SCFT cross-attention, spectral norm and EMA | from scratch | `src/models/gan/` |
| **Flow** (`flow`) | Model B: latent flow matching, cross-attention on DINOv2 reference tokens | from scratch | `src/models/flow/` |
| **SD** (`controlnet`) | Model C: Stable Diffusion 1.5 + ControlNet (line art) + IP-Adapter | no (zero-shot) | `src/models/controlnet/` |
| **SD+LoRA** (`controlnet_lora`) | Model C with a rank-8 LoRA | LoRA only | `src/models/controlnet/` |

Course project for IT5413, Generative Models for Computer Vision (Group 5). The original design, with losses,
hyper-parameters and references, is in [`docs/design.md`](docs/design.md); where it differs from this README, the
README describes what was built.

## Results

Test sets: 579 images (`self_ref`) and 600 images of 40 unseen characters (`cross_ref`), 5 seeds each, 256×256, speed on
a Kaggle T4. In `self_ref` the reference is a warped copy of the ground truth; in `cross_ref` it is another drawing of
the same character, so there is no ground truth to compare with.

| | self_ref PSNR ↑ | MS-SSIM ↑ | LPIPS ↓ | FID ↓ | cross_ref FID ↓ | CLIP ↑ | s/image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GAN | 20.82 | 0.862 | 0.132 | 31.9 | 78.9 | 0.766 | 0.006 |
| GAN+SCFT | **22.92** | **0.920** | **0.083** | **23.4** | 69.1 | 0.780 | 0.008 |
| Flow | 20.38 | 0.881 | 0.114 | 24.3 | **62.2** | 0.842 | 0.39 |
| SD | 11.71 | 0.567 | 0.299 | 53.1 | 71.9 | 0.814 | 2.45 |
| SD+LoRA | 16.05 | 0.755 | 0.201 | 51.5 | 62.6 | **0.851** | 2.37 |

- **Fidelity:** GAN+SCFT is best when the reference is a warped copy of the drawing. With a new drawing, Flow and SD+LoRA
  are best on FID (a tie), and SD+LoRA is best on CLIP similarity.
- **Diversity (RQ1):** at the same LPIPS as GAN (≈ 0.13), Flow (guidance w = 4) is 3.8× more varied across seeds (95%
  bootstrap interval 3.63–3.95).
- **Speed (RQ2):** Flow reaches its best LPIPS at 4–8 sampling steps; SD is flat from 4 steps.
- **Pretrained vs task-trained (RQ3):** Flow is more faithful than SD at about 1/6 of the time. The systems also differ in
  size, resolution and reference encoder, so this is not a test of pretraining alone.

**Limitations.** The test set is 579 random AnimeDiffusion originals, not the official test list, so the numbers are not
directly comparable with published ones. Not run: training without the reference warp, CLIP instead of DINOv2 as reference
encoder, an anime SD1.5 base, and a LoRA rank sweep. The user study was a pilot with one rater and supports no claim.

Result files, generated images and trained weights are not in the repo; the steps below produce them.

## Setup

Local (Python 3.10+, [uv](https://docs.astral.sh/uv/)); the tests use fake data and download nothing:

```bash
git clone https://github.com/hidrochin/IT5413-_Anime-line-art-colorization_Project.git
cd IT5413-_Anime-line-art-colorization_Project
uv sync
uv run pytest -q
```

On Kaggle, the notebooks install `requirements.txt`, which leaves out torch so that Kaggle's CUDA build is kept.

## Data

Source: the Hugging Face mirror
[AnimeFaceColorization](https://huggingface.co/datasets/ComputerVisionAnimeProject/AnimeFaceColorization) (8.4 GB,
106,134 sketch–color pairs, 256×256).

| Split | Images | Used for |
| --- | --- | --- |
| `train` | 98,123 | training |
| `val` | 1,000 | all tuning and checkpoint selection |
| `test` | 579 | `self_ref` and `shuffled_ref` (reference = another test image) |
| `test_cross` | 600 (40 characters × 15 drawings) | `cross_ref` |

The splits and reference pairs are committed in [`splits/`](splits/). **Use them as they are**: regenerating them changes
the test set. Deformed copies of a test image and the 40 `test_cross` characters never appear in training.

All code loads data through `build_dataset(split, mode)` in `src/data`, which also applies the same sketch clean-up for
every model. It reads two environment variables, which must be set before importing `src`:

- `ANIME_DATA_ROOT`: folder holding `sketch/` and `reference/` (default `data/AnimeFaceColorization`)
- `ANIME_SPLITS_DIR`: folder with the splits (default `splits`)

## Reproduce on Kaggle

Everything was trained and scored on free Kaggle T4 GPUs. Import the notebooks from [`notebooks/`](notebooks/) and turn
Internet on.

1. **Data (CPU, once).** Run `data_kaggle.ipynb` with a Kaggle secret `HF_TOKEN` (a Hugging Face read token). Its output
   holds the dataset as one tar file plus the splits.
2. **Models (GPU T4).** Attach the data notebook's output to each notebook below. The first code cell has `RUN_*`
   switches and a table saying which ones to turn on for each session.
3. **Continue long jobs.** Kaggle stops a session after 12 hours. Attach the notebook's own previous version as an input
   and run it again: training resumes from its checkpoint and finished steps are skipped.

| Notebook | Model | Training time (T4) |
| --- | --- | --- |
| `gan_kaggle.ipynb` with `MODEL = "gan"` | GAN | 7.5 h (60k steps) |
| `gan_kaggle.ipynb` with `MODEL = "gan_scft"` | GAN+SCFT | 8.4 h (60k steps) |
| `flow_kaggle.ipynb` | Flow | 120k steps over 6 sessions |
| `controlnet_kaggle.ipynb` | SD and SD+LoRA | LoRA: 6 h (6k steps) |
| `rescore_kaggle.ipynb` (CPU) | per-image scores for the bootstrap intervals | – |

## Run the scripts directly

The notebooks only call these scripts. Run them from the repo root (each has `--help`); training and sampling need a GPU.

```bash
# Train
python -m scripts.train_gan --config configs/gan.yaml            # or configs/gan_scft.yaml
python -m scripts.cache_latents --splits train val               # once, before train_flow
python -m scripts.train_flow --config configs/flow.yaml
python -m scripts.tune_controlnet --config configs/controlnet.yaml   # optional: the config already holds the result
python -m scripts.train_lora --config configs/controlnet.yaml

# Sample: outputs/<run>/<mode>/<id>_s<seed>.png and results/speed.csv
python -m scripts.sample --config configs/gan.yaml --mode self_ref cross_ref shuffled_ref
python -m scripts.sample --config configs/flow.yaml --mode self_ref --steps 8
python -m scripts.sample --config configs/controlnet.yaml --model controlnet_lora --mode self_ref \
    --set lora_path=checkpoints/controlnet_lora/lora

# Score: results/<run>_<mode>.csv
python -m scripts.export_eval_assets --out data/eval             # once: ground truth, sketches, references
python -m scripts.evaluate --model gan --mode self_ref --per-image results/per_image/gan_self_ref.csv

# Tables and figures, from the CSVs in results/
python -m scripts.make_results_table --mode self_ref --models gan gan_scft flow controlnet controlnet_lora
python -m scripts.plot_diversity_fidelity --series gan "flow_w*" "controlnet_ip*"
python -m scripts.plot_quality_vs_steps --series "flow_steps*" "controlnet_steps*"
python -m scripts.bootstrap_ci --help
```

## How the comparison is kept fair

- Every model gets the same sketch, the same reference and the same seeds (`src/utils/seeding.py`), and outputs 256×256.
  SD works at 512 px inside, with one fixed resize in and out.
- Every model implements one interface, `Colorizer.colorize(sketch, reference, seed, steps)` (`src/colorizer.py`), and is
  sampled by the same script.
- `scripts/evaluate.py` scores PNG files only and never imports model code.
- Tuning and checkpoint selection use `val`, never the test sets.

## Repository structure

```text
configs/     one YAML per model: gan, gan_scft, flow, controlnet
splits/      image ids per split and reference pairs
src/
  colorizer.py   shared model interface
  data/          dataset, sketch clean-up, reference warp (CPU for evaluation, GPU for training)
  models/        gan, flow, controlnet
  metrics/       PSNR/SSIM, LPIPS and diversity, edge-F1, Lab color distance, CLIP, FID/KID/FD-DINOv2
  utils/         configs, checkpoints, EMA, seeding, logging, image I/O, VAE
scripts/     training, sampling, scoring, tables, plots, user study
notebooks/   Kaggle entry points
tests/       unit tests on fake data
docs/        original design document
```

## Team

| Member | Model | Shared part |
| --- | --- | --- |
| Member 1 | Model A: GAN, GAN+SCFT | Data pipeline |
| Member 2 | Model B: Flow | Latent caching and sampling |
| Member 3 | Model C: SD, SD+LoRA | Evaluation and plots |
