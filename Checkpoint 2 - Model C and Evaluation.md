# Checkpoint 2: Model C and the evaluation pipeline

IT5413, Generative Models for Computer Vision · Group 5 · Reference-Based Anime Line-Art Colorization
Part reported: Model C (SD1.5 + ControlNet + IP-Adapter) and the shared evaluation pipeline
Author: Nguyễn Hà Phú Thịnh · 29 Nov 2026 · code and results at branch `feat/nhpthinh` (state of 28 Nov)

Every number below comes from a CSV in `results/` (file given with each table). All test numbers are over the
full test set with 5 fixed seeds (`SEEDS = [0,1,2,3,4]`). All tuning was done on `val`, never on `test`.

## 1. Summary

- **Done:** Model C runs end to end on Kaggle (T4). Zero-shot and LoRA (Experiment 4, rank 8, 6,000 steps) test
  outputs exist for all three modes (self_ref, cross_ref, shuffled_ref) and are scored. The IP-Adapter scale sweep
  for RQ1 (Experiment 2, λ ∈ {0.2, 0.4, 0.6, 0.8, 1.0}) is done in self_ref. The scorer passed two sanity checks
  (ground truth vs itself, VAE ceiling).
- **Main result:** zero-shot Model C scores low: **PSNR 11.71 dB, MS-SSIM 0.567** (self_ref). The LoRA raises these
  to **16.05 dB and 0.755**. Both are far below AnimeDiffusion (25.47 dB, 0.960). In cross_ref the LoRA lowers FID
  from 71.9 to 62.6 but loses sketch lines (edge recall 0.94 → 0.66).
- **Against Model B (same scorer, same test set):** B is better than C on every self_ref fidelity metric and on
  shuffled_ref FID. In cross_ref, the realistic mode, C + LoRA ties B on FID (62.6 vs 62.2) and the two split the
  color metrics. C is about 2–4 times more diverse than B, but no C setting reaches B's fidelity, so RQ1 cannot be answered at
  equal fidelity yet (section 5.4).
- **Not done:** the steps sweep for RQ2 (Experiment 3) for C, the user study, and a second (anime) base model for
  tuning.
- **Late:** the Week-1 milestone (1 Nov) planned a first Model C run. The first run on Kaggle was on 24 Nov.

## 2. Status against the Checkpoint 1 plan

| Planned item (Checkpoint 1) | Status | Evidence |
| --- | --- | --- |
| Model C zero-shot pipeline | Done | `src/models/controlnet/`, 69 unit tests pass |
| Measure speed on T4 | Done | 2.45 s/image (zero-shot), 2.2–2.4 s/image (LoRA); 10 steps + CFG = 20 network evaluations (NFE); `results/speed.csv` |
| Tune Model C on val | Partly done | SD1.5 base only; the anime base model is not tried |
| Test outputs, 3 modes × 5 seeds | Done (zero-shot) | `results/controlnet_{self_ref,cross_ref,shuffled_ref}.csv` |
| LoRA fine-tune (Exp 4) | Done, all 3 modes scored | `results/controlnet_lora_{self_ref,cross_ref,shuffled_ref,train_log}.csv` |
| Reference check on the final LoRA (val) | Done | `results/check_controlnet.csv`, rows `tuned` and `lora`; section 5.3 |
| Evaluation code (all metrics) | Done | `scripts/evaluate.py`, `src/metrics/` |
| Scorer sanity checks | Done | `results/{gt,vae_ceiling}_self_ref.csv` |
| Exp 1 table across models (shared scorer) | Done for B and C | `results/table_{self_ref,cross_ref,shuffled_ref}.md`; section 5.4 |
| Exp 2 (λ sweep) for C, self_ref | Done: λ ∈ {0.2, 0.4, 0.6, 0.8, 1.0} | `results/controlnet_ip*_self_ref.csv`; section 5.4 |
| Exp 3 (steps sweep) for C | Not started | |
| User study (30 cases, 10+ raters) | Code ready, not run | `scripts/build_user_study.py` |

## 3. Pipeline

**Model C.** SD1.5 with ControlNet 1.1 line-art-anime (`lllyasviel/control_v11p_sd15s2_lineart_anime`) for the
lines and IP-Adapter Plus (`h94/IP-Adapter`, CLIP image tokens) for the reference colors. It uses a fixed generic
prompt, DPM-Solver++ sampling, fp16 and CLIP skip 2. Inputs are upscaled 256 → 512 and outputs downscaled
512 → 256, with the same resize for every image. This is the one exception to the 256 × 256 rule, agreed at
Checkpoint 1.

**LoRA (Experiment 4).** A rank-8 LoRA on the U-Net attention projections (`to_q/k/v/out.0`, 1.59 M trainable
parameters) uses an epsilon-prediction loss at 512 px. ControlNet and IP-Adapter stay frozen inside the training
loop, so the LoRA learns under the same conditioning used at test time. The training data is the `train` split
with randomly warped references (thin-plate-spline warp, flip, crop). Settings: learning rate 1e-4, effective batch
8, 6,000 steps (about 0.5 epoch of 98,123 pairs), 5 % reference dropout so that classifier-free guidance still
works. The IP-Adapter Plus resampler is excluded from the LoRA so the reference encoder stays frozen.

**Evaluation.** `scripts/evaluate.py` reads only the PNGs in `outputs/<model>/<mode>/` and never imports model
code, so every model goes through the same scorer.

| Metric | Modes | Notes |
| --- | --- | --- |
| PSNR, SSIM, MS-SSIM, LPIPS to ground truth (GT) | self_ref only | cross_ref has no GT |
| FID, KID, FD-DINOv2 | all | per seed: 579 outputs vs 579 GT images; reported as mean ± std over the 5 seeds |
| Diversity | all | mean pairwise LPIPS between the 5 seeds of the same input |
| Edge-F1 | all | Canny edges of the output vs the sketch, 2 px tolerance. It checks that "diversity" does not come from ignoring the lines |
| Lab color distance, CLIP similarity | cross_ref | the face/hair mask is still a placeholder (see section 6) |

**Fairness rules in code:** fixed splits committed to the repo; seeds set in one place; deterministic warped
references for self_ref; one sketch clean-up for every model; no test data used for any choice.

## 4. Development log, including failures

| Run (date) | Outcome | Cause, and what changed |
| --- | --- | --- |
| v1 (24 Nov) | Crashed | diffusers' `clip_skip` breaks on transformers 5. CLIP skip is now applied in our own code (`9e254e0`) |
| v2 (24 Nov) | Ran; lines followed (edge-F1 ≈ 0.8), but **colors ignored the reference** | Diagnosed in v5 (next row) |
| v5 (24 Nov) | **Color match with the own reference at chance level** | diffusers 0.42 repeats the IP-Adapter embeddings by the batch size, so each output mixed the references of the whole batch. Fixed, with a regression test that runs the real pipeline (`3982f2c`) |
| v6 (24 Nov) | Fix confirmed on 8 val images | Batch leak ≈ 0.003–0.006. Own-reference color match 0.50 (base) / 0.75 (Plus) vs 0.125 chance (`results/check_controlnet.csv`) |
| v7 (25 Nov, 603 min) | Tuning + all 3 test modes scored | **Low scores**, see section 5.3 |
| v9 (26 Nov) | Sanity checks done; **LoRA crashed at step 0** | peft refuses to add a LoRA when Kaggle's old torchao 0.10 is installed. The notebook now uninstalls torchao (`1056c65`) |
| v10 (26–27 Nov, 515 min) | LoRA trained to 6,000 steps; self_ref scored | `d260494` |
| v13 (27–28 Nov, 251 min) | Final-LoRA reference check; LoRA cross_ref + shuffled_ref scored | Restores the trained LoRA from v10's output instead of retraining (`03d91e6`) |
| λ sweep (28 Nov, 537 min, second kernel) | λ ∈ {0.2, 0.4, 0.8, 1.0} self_ref scored | Same code; ran in parallel on another account's GPU quota |

The bug in v2/v5 would have made every reference-based number wrong without raising an error. It was only found
because of a dedicated check (`scripts/check_controlnet.py`). That check now runs before each long run.

## 5. Results

### 5.1 Is the scorer correct?

| Run (self_ref, 579 images) | PSNR | SSIM | MS-SSIM | LPIPS | FID | FD-DINOv2 | Edge-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GT vs GT | 100 | 1.000 | 1.000 | 0.000 | ≈ 0 | ≈ 0 | 0.895 |
| VAE ceiling (GT → SD-VAE → decode) | 26.46 | 0.861 | 0.969 | 0.034 | 12.1 | 74.1 | 0.884 |

Source: `results/{gt,vae_ceiling}_self_ref.csv`. GT vs GT gives the expected limits. The edge-F1 of GT itself is
0.895, so this is the realistic maximum for that metric, not 1.0. The VAE ceiling is above AnimeDiffusion's
numbers, so latent models are not blocked from reaching them by the VAE. This ceiling is measured at 256 px; Model C
works at 512 px, so it is only an approximate ceiling for Model C.

### 5.2 Tuning on val

Coordinate search over 13 settings on 200 val images, seed 0, selected by LPIPS (`results/tune_controlnet.csv`).
Selected: IP-Adapter **Plus**, scale λ = 0.6, ControlNet scale 1.0, CFG 3.0, **10 steps** (val LPIPS 0.303).
The choice of adapter matters most (Plus 0.328 vs base 0.419). Differences between the final candidates are
small (10 steps: 0.303, 20 steps: 0.310) and were not tested for significance.

### 5.3 Test results

Self-reference (test, 579 images × 5 seeds):

| Model | PSNR ↑ | SSIM ↑ | MS-SSIM ↑ | LPIPS ↓ | FID ↓ | KID ↓ | FD-DINOv2 ↓ | Diversity | Edge P / R / F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C zero-shot | 11.71 | 0.540 | 0.567 | 0.299 | 53.1 ± 0.8 | 0.027 ± 0.001 | 221 ± 9 | 0.252 | 0.837 / 0.940 / 0.883 |
| C + LoRA | 16.05 | 0.704 | 0.755 | 0.201 | 51.5 ± 1.1 | 0.029 ± 0.002 | 168 ± 3 | 0.169 | 0.944 / 0.797 / 0.859 |
| AnimeDiffusion (reported) | 25.47 | – | 0.960 | – | 44.19* | – | – | – | – |

Other modes (shuffled_ref: 579 test images, references shuffled across the test set; cross_ref: 600 images of 40
held-out characters, reference = another drawing of the same character):

| Mode | Model | FID ↓ | KID ↓ | FD-DINOv2 ↓ | Diversity | Edge P / R / F1 | Lab dist ↓ | CLIP sim ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shuffled_ref | C zero-shot | 57.9 ± 1.5 | 0.031 ± 0.002 | 252 ± 10 | 0.273 | 0.815 / 0.952 / 0.875 | – | – |
| shuffled_ref | C + LoRA | 59.1 ± 1.5 | 0.034 ± 0.002 | 214 ± 3 | 0.211 | 0.938 / 0.821 / 0.872 | – | – |
| cross_ref | C zero-shot | 71.9 ± 1.4 | 0.034 ± 0.001 | 366 ± 17 | 0.354 | 0.769 / 0.938 / 0.841 | 0.703 | 0.814 |
| cross_ref | C + LoRA | 62.6 ± 0.8 | 0.024 ± 0.001 | 366 ± 10 | 0.313 | 0.848 / 0.660 / 0.735 | 0.616 | 0.851 |

Sources: `results/controlnet_*.csv`, `results/controlnet_lora_*.csv`. *AnimeDiffusion's FID uses shuffled
references, so it compares with our shuffled_ref rows (57.9, 59.1), not the self_ref rows. Test sets also differ;
see section 6.

**Why zero-shot Model C scores low.** On the val grid below, zero-shot outputs are much darker than the GT (mean
RGB 0.58 / 0.37 / 0.38 vs 0.74 / 0.58 / 0.53, 8 images). They add their own shading, and some miss the hair color
(5th column: blond reference, brown output). We checked that the metric code is not the cause (section 5.1).
PSNR punishes a global brightness shift heavily, which explains most of the gap. Edge recall of 0.940 is above
GT's own 0.857: zero-shot outputs draw the sketch lines more strongly than real colored images show them.

![Zero-shot, val: sketch / reference / output](results/figures/tune_controlnet_best.jpg)

**What the LoRA changed.**
- Every self_ref fidelity metric improved (PSNR +4.3 dB, LPIPS −0.10), and FD-DINOv2 dropped from 221 to 168,
  more than 5 std apart.
- FID (53.1 → 51.5) and KID (0.027 → 0.029) moved in opposite directions, each by less than 2 std. **We claim no
  change in FID or KID.**
- Edge precision rose to 0.944, the same as GT's 0.946 (fewer edges the sketch does not have). Recall dropped to
  0.797, below GT's 0.857: some sketch lines are now lost. Edge-F1 therefore fell slightly (0.883 → 0.859).
- Diversity fell by a third (0.252 → 0.169). This is the fidelity-versus-diversity trade-off that RQ1 asks
  about; one model pair is not enough to answer RQ1.
- The training loss flattened early (mean of the first 1,000 steps 0.106, last 1,000 steps 0.101), so more steps
  are unlikely to help much.
- **shuffled_ref:** FD-DINOv2 fell from 252 to 214 (about 4 zero-shot std). FID (57.9 → 59.1) and KID moved the
  other way by less than 1 std each. **We claim no change in FID**; the LoRA does not bring C closer to
  AnimeDiffusion's 44.19.
- **cross_ref:** FID fell from 71.9 to 62.6 (more than 5 std) and KID from 0.034 to 0.024; both color metrics
  improved (Lab distance 0.703 → 0.616, CLIP similarity 0.814 → 0.851). FD-DINOv2 did not change (366 vs 366).
- **cross_ref lines got worse:** edge recall fell from 0.938 to 0.660, so the LoRA drops about a third of the
  sketch lines when the reference is a different drawing. In self_ref and shuffled_ref recall stays at 0.80–0.82.
  A possible cause, **not tested**: the LoRA was trained only with warped copies of the target as references, which
  already contain the target's lines, so it may have learned to take structure from the reference. A different
  drawing then pulls the output away from the sketch. This is the main weakness of the LoRA so far.

**Reference check on the final LoRA** (8 val images, same settings, `results/check_controlnet.csv`, rows `tuned`
and `lora`). The check asks whether an output's Lab color histogram is closest to its own reference among the 8
references (chance 1/8), and, with the references rolled by one image, whether the output follows the reference it
was *given* rather than its own ground truth:

| Run | Own reference | Swapped reference | IP-Adapter off | Batch leak |
| --- | --- | --- | --- | --- |
| C zero-shot (tuned settings) | 6/8 | 5/8 | 1/8 | 0.0016 |
| C + LoRA, 6,000 steps | **8/8** | **7/8** | 0/8 | 0.0014 |

The final LoRA follows the reference more closely than zero-shot, including a reference that does not belong to
the sketch, and samples in a batch do not leak into each other. With the IP-Adapter off it matches no reference,
so its colors come from the reference and not from the sketch or the prompt. With 8 images these are indications
only, not significant results.

![Final-LoRA check, val. Columns: sketch / reference / IP off / IP on / swapped reference / output with it / GT](results/figures/check_controlnet_lora.jpg)

### 5.4 Model C against Model B (Experiment 4, RQ3)

Model B (latent flow matching, trained from scratch by Nguyễn Công Thành) was scored with the same
`scripts/evaluate.py` on the same test set. Its VAE ceiling run gives exactly our numbers, which confirms the same
test images and scorer. Default settings for B: 32 Euler steps, CFG w = 2.0. Sources: `results/flow_*.csv`.

| Mode | Model | PSNR ↑ | MS-SSIM ↑ | LPIPS ↓ | FID ↓ | FD-DINOv2 ↓ | Diversity | Edge-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_ref | B | **20.38** | **0.881** | **0.114** | **24.3 ± 0.3** | 170 ± 3 | 0.076 | 0.877 |
| self_ref | C zero-shot | 11.71 | 0.567 | 0.299 | 53.1 ± 0.8 | 221 ± 9 | 0.252 | 0.883 |
| self_ref | C + LoRA | 16.05 | 0.755 | 0.201 | 51.5 ± 1.1 | 168 ± 3 | 0.169 | 0.859 |
| shuffled_ref | B | – | – | – | **36.9 ± 0.7** | 267 ± 4 | 0.116 | 0.873 |
| shuffled_ref | C zero-shot | – | – | – | 57.9 ± 1.5 | 252 ± 10 | 0.273 | 0.875 |
| shuffled_ref | C + LoRA | – | – | – | 59.1 ± 1.5 | **214 ± 3** | 0.211 | 0.872 |
| cross_ref | B | – | – | – | **62.2 ± 1.3** | 399 ± 6 | 0.133 | 0.796 |
| cross_ref | C zero-shot | – | – | – | 71.9 ± 1.4 | 366 ± 17 | 0.354 | **0.841** |
| cross_ref | C + LoRA | – | – | – | **62.6 ± 0.8** | 366 ± 10 | 0.313 | 0.735 |

Reference colors in cross_ref (the Lab mask is a placeholder, see section 6): Lab distance B 0.557, C zero-shot
0.703, C + LoRA 0.616 (lower is better); CLIP similarity B 0.842, C zero-shot 0.814, C + LoRA 0.851 (higher is
better). No error bars exist for these two metrics yet, so we do not rank B and C + LoRA on them.

- **RQ3, so far:** the answer depends on the mode. In self_ref, the ~111 M model trained on our data (B) beats the
  pretrained ~1.2 B system (C), zero-shot and with LoRA, on PSNR, MS-SSIM, LPIPS and FID; C + LoRA only ties it on
  FD-DINOv2 (168 vs 170). In shuffled_ref, B has a much lower FID (36.9 vs 58–59), but C + LoRA has a much lower
  FD-DINOv2 (214 vs 267, more than 10 std). In cross_ref, C + LoRA ties B on FID (62.6 vs 62.2, within 1 std),
  has a lower FD-DINOv2 (366 vs 399, about 3 std), and follows the sketch less (edge-F1 0.735 vs 0.796). FID
  (Inception features) and FD-DINOv2 (DINOv2 features) disagree in two modes, so we report both and do not pick one.
  The systems also differ in size, resolution and reference encoder, so this does not show that task data alone
  causes any gap.
**RQ1 (Experiment 2), self_ref.** RQ1 asks which model is more diverse *at equal fidelity*. The curves come from
B's CFG weight w ∈ {1, 1.5, 2, 3, 4, 6} and C's IP-Adapter scale λ (all other C settings as tuned):

| C setting | LPIPS to GT ↓ | Diversity | Edge-F1 | PSNR ↑ | MS-SSIM ↑ | FID ↓ | FD-DINOv2 ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| λ = 0.2 | 0.361 | 0.327 | 0.883 | 10.40 | 0.492 | 64.8 ± 2.0 | 284 ± 18 |
| λ = 0.4 | 0.321 | 0.284 | 0.888 | 11.14 | 0.540 | 57.1 ± 0.7 | 249 ± 14 |
| λ = 0.6 (tuned on val) | 0.299 | 0.252 | 0.883 | 11.71 | 0.567 | 53.1 ± 0.8 | 221 ± 9 |
| λ = 0.8 | 0.296 | 0.234 | 0.873 | 11.97 | 0.576 | 52.6 ± 1.1 | 217 ± 6 |
| λ = 1.0 | 0.306 | 0.228 | 0.860 | 11.99 | 0.571 | 54.4 ± 1.1 | 227 ± 3 |

Sources: `results/controlnet_ip*_self_ref.csv` (the λ = 0.6 row is the zero-shot run of section 5.3).

- Raising λ trades diversity for fidelity up to λ = 0.8: diversity falls by 28 % (0.327 → 0.234) while LPIPS
  improves from 0.361 to 0.296. At λ = 1.0, LPIPS, FID and edge-F1 all get worse, so a stronger reference stops
  helping.
- λ = 0.8 is slightly better than the tuned λ = 0.6 on test (LPIPS 0.296 vs 0.299, FID within 1 std). We keep
  0.6, because it was chosen on val and choosing on test would break the protocol.
- **The curves do not overlap on either axis.** B covers LPIPS 0.113–0.148 at diversity 0.052–0.101. The best C
  setting has LPIPS 0.296, and the least diverse C run (C + LoRA, 0.169) is still more diverse than any B run.
  So diversity cannot yet be compared at equal fidelity, and **RQ1 is not answered**. What the data does show:
  edge-F1 is 0.860–0.888 for every λ (0.859 with LoRA) and 0.875–0.883 for B, so C's extra diversity does not come from
  ignoring the lines. Given C's much higher LPIPS, it may come partly from not following the reference colors.
  The LoRA moves C towards B on both axes (LPIPS 0.201, diversity 0.169) but does not close the gap.

![Diversity vs fidelity, self_ref: B's CFG sweep, C's λ sweep and C + LoRA](results/figures/diversity_fidelity.png)

## 6. Limitations and threats to validity

1. **Our test set is not the official AnimeDiffusion test set.** We have not received the official data. `test`
   is 579 random originals from the public Hugging Face mirror (fixed seed). Comparisons with AnimeDiffusion's
   numbers are only indicative until the official split arrives.
2. **Sketch clean-up differs from prior work.** All our sketches go through one binarization step (agreed by the
   team), which AnimeDiffusion does not use.
3. **FID on 579 images is biased upward.** The ± values cover only seed-to-seed variation, not test-set sampling.
   KID is reported because it is unbiased at this size.
4. **self_ref is an easy setting:** the reference is a warped copy of the GT. cross_ref is the realistic case, and
   there the conclusions change (section 5.4). The λ sweep was run only in self_ref.
5. **The LoRA was not tuned for itself.** It uses the sampling settings tuned for zero-shot. It was trained for a
   fixed number of steps with no checkpoint selection on val, so no test leakage, but possibly not its best setting.
6. **Lab color distance uses a placeholder mask** (pixels that differ from the border color). The real face/hair
   mask is not decided; cross_ref color numbers are provisional.
7. **RQ3 compares whole systems.** Models B and C differ in size, resolution and reference encoder, not only in
   training data.

## 7. Compute used (Model C, Kaggle T4)

v7 10.1 h, v9 0.2 h, v10 8.6 h, v13 4.2 h, λ sweep 9.0 h, smoke runs v1–v6 about 1–2 h: **≈ 33–34 GPU-hours,
against 27 h planned for C**. The extra ≈ 7 h comes from the shared sampling pool (20 h planned). Sampling one test
mode for 5 seeds takes about 2 h.

## 8. Next plan (to 13 Dec, experiments complete)

| When | Task | Exit criterion |
| --- | --- | --- |
| 30 Nov – 6 Dec | Add Model A to the Experiment 1 table and the RQ1 plot once its outputs exist | One table for A / B / C, same scorer, same test set |
| 30 Nov – 6 Dec | Agree with the team how to answer RQ1 when the curves do not overlap (e.g. compare diversity at matched edge-F1, or report the two fronts) | Decision written in the protocol before the final report |
| 30 Nov – 6 Dec | Look at LoRA cross_ref outputs where edge recall is lowest, to test the cause given in section 5.3 | Cause confirmed or rejected with examples |
| 3 – 6 Dec | Decide the face/hair mask; rescore cross_ref color distance | Mask method fixed and documented |
| 7 – 13 Dec | Experiment 3: steps {1, 2, 4, 8, 16, 32, 50} on a 100-image subset shared with Model B | Quality vs s/image plot (RQ2) |
| 7 – 13 Dec | User study: 30 cross_ref cases, 10+ raters | Mean rank + Friedman test |
| If budget allows | Anime SD1.5 base, selected on val | – |

Budget risk: C has used more than its planned 27 GPU-hours. Experiment 3 and the anime base model (about 4 h + 3 h)
come from the shared sampling pool (20 h planned, ≈ 7 h of it already used by C).
