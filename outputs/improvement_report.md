# RAICOM Weather Improvement Report

Generated: 2026-06-25

## Executive Summary

- Do not replace `results/model.pt` yet. I did not overwrite it.
- Best low-risk platform candidate is `epoch_004.pt` with horizontal-flip TTA via `submission/main_tta.py`.
- Local fixed validation improved from **0.960980** to **0.962665** Macro-F1 with TTA.
- Local external_test improved from **0.918289** to **0.922174** Macro-F1 with TTA.
- CPU latency roughly doubled: **18.95 ms/image -> 37.05 ms/image** on external_test, model size unchanged at **15.59 MB**.
- Stage-2 ablation A is the best training config, but its best fixed-val checkpoint has lower external_test than the TTA baseline.
- Five-fold OOF is strong (**0.968908**, calibrated **0.970149**), but three/five-fold external ensembles underperform the TTA single model and are much larger/slower.
- ConvNeXt-Tiny is not competitive in the short fixed-split probe and should not be expanded to five folds.

## Stage 1: Horizontal Flip TTA

| Candidate | Fixed Macro-F1 | External Macro-F1 | CPU ms/img | Size MB |
|---|---:|---:|---:|---:|
| epoch_004 no TTA | 0.960980 | 0.918289 | 18.95 | 15.59 |
| epoch_004 hflip TTA | 0.962665 | 0.922174 | 37.05 | 15.59 |

Implementation: `submission/main_tta.py`. It averages original and horizontal-flip logits before argmax. Optional bias loading is available through `RAICOM_BIAS_PATH`.

## Stage 2: Training Ablation

Best configuration: **A** (`lr=5e-6`, `label_smoothing=0.05`, `class_weight=sqrt_inverse`).

| Checkpoint | Fixed Macro-F1 | External Macro-F1 | Note |
|---|---:|---:|---|
| A epoch_002 | 0.964543 | 0.914330 | best fixed validation |
| A epoch_004 | 0.961537 | 0.919251 | best external among ablations |
| B best | 0.961840 | 0.913867 | weaker than A |
| C best | 0.961844 | 0.913907 | weaker than A |

Full table: `outputs/next_experiments_comparison.csv`.

## Stage 3: Five-Fold CV

Split method: local Stratified Group K-Fold with exact SHA256 grouping and pHash near-duplicate grouping (`threshold=4`).

- Samples after conflicting exact duplicate removal: **4995**
- Groups: **4761**
- Multi-image duplicate/near-duplicate groups: **194**
- Cross-label near-duplicate conflict groups: **0**
- OOF Accuracy: **0.967768**
- OOF Macro-F1: **0.968908**

Per-class OOF F1:

| Class | F1 |
|---|---:|
| cloudy | 0.965786 |
| rainy | 0.969629 |
| snowy | 0.971429 |
| sunny | 0.968790 |

Ensembles use probability/logit averaging, not hard voting:

| Ensemble | External Macro-F1 | CPU ms/img | Total Size MB |
|---|---:|---:|---:|
| 3-fold | 0.917469 | 61.98 | 46.71 |
| 5-fold | 0.917231 | 100.27 | 77.84 |

## Stage 4: Error Analysis

Generated:

- `outputs/cv5_effb0_A/suspicious_labels.csv` (161 OOF errors)
- `outputs/cv5_effb0_A/suspicious_error_grid.jpg`
- `outputs/cv5_effb0_A/duplicates/near_duplicate_groups.csv`
- `outputs/cv5_effb0_A/duplicates/cross_label_near_duplicate_conflicts.csv`

No original image was deleted or modified.

## Stage 5: Calibration

OOF class-wise logit bias search, mean-zero, bounded to `[-0.5, 0.5]`, optimized Macro-F1.

Bias file: `outputs/cv5_effb0_A/logit_bias.json`

| Metric | Before | After |
|---|---:|---:|
| OOF Macro-F1 | 0.968908 | 0.970149 |
| OOF Accuracy | 0.967768 | 0.969770 |

Bias values:

- cloudy: 0.114687
- rainy: 0.294688
- snowy: -0.169062
- sunny: -0.240313

## Stage 6: Different Architecture

ConvNeXt-Tiny uses torchvision official weights, input 224, no timm.

- Fixed split after 2 epochs: **0.92589** Macro-F1
- external_test ConvNeXt: **0.778565** Macro-F1
- B0 + ConvNeXt probability ensemble: **0.908377** Macro-F1
- ConvNeXt checkpoint size: **~107 MB**

Not competitive; do not expand to five folds.

## Recommended Upload Candidates

1. **Upload first:** `epoch_004.pt` + horizontal-flip TTA.
   - Needs user confirmation before making it official: copy `outputs/finetune_old_on_official_seed42/epoch_004.pt` to `results/model.pt` and use TTA logic as the official `main.py`.
   - This is the only candidate that improves both fixed_val and external_test while preserving small model size.

2. **Optional second platform test:** A epoch_004 without TTA.
   - `outputs/next_ablation_A_lr5e-6_ls005_sqrtinv/epoch_004.pt`
   - External_test is slightly above epoch_004 no-TTA, but fixed-val improvement is small and below TTA.

3. **Research only for now:** CV OOF + bias.
   - Strong OOF, but external ensembles do not justify upload cost.

Not recommended: ConvNeXt, B0+ConvNeXt ensemble, 3/5-fold ensembles for current CPU platform constraints.

See `outputs/improvement_comparison.csv` for candidate-level metrics.
