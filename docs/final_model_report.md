# Final Model Report

## Dataset

- Task: four-class weather image classification.
- Class order: `cloudy`, `rainy`, `snowy`, `sunny`.
- Official train directory: `data/train`.
- Raw train images: 4999.
- Class counts: cloudy 2184, rainy 446, snowy 403, sunny 1966.
- External holdout: `data/external_test`, 1324 images.
- External class counts: cloudy 399, rainy 215, snowy 100, sunny 610.

## Duplicate Handling

Training keeps the existing SHA256 exact-duplicate logic in
`raicom_weather/data.py`.

- Cross-class conflicting exact duplicates are excluded during training only.
- Original files are not deleted.
- Grouped stratified splitting keeps duplicate image contents within one split.
- Training must print `Duplicate leakage check: passed`.
- Fixed split manifest: `outputs/finetune_old_on_official_seed42/split_manifest.csv`.
- Fixed split size: train 3996, validation 999.

## Experiments Run

Syntax check passed:

```bash
conda run -n raicom_weather python -m py_compile \
  train.py \
  evaluate_manifest.py \
  evaluate_external.py \
  predict.py \
  raicom_weather/data.py \
  raicom_weather/models.py \
  raicom_weather/metrics.py \
  raicom_weather/utils.py
```

External evaluations were run on CPU because the Codex sandbox cannot access
CUDA devices. The local Conda environment contains CUDA PyTorch
(`2.5.1+cu124`), but `nvidia-smi` and `/dev/nvidia*` are not visible inside
this command environment.

## Unified Validation and External Results

Source table: `outputs/model_comparison.csv`.

| Model | Fixed val Macro-F1 | External Macro-F1 | External cloudy F1 | External rainy F1 | External snowy F1 | External sunny F1 |
|---|---:|---:|---:|---:|---:|---:|
| old_effb0 | 0.923322 | 0.922931 | 0.882966 | 0.969977 | 0.918367 | 0.920415 |
| official_effb0 | 0.934805 | 0.767784 | 0.720000 | 0.758427 | 0.838710 | 0.754000 |
| finetune_epoch_001 | 0.949560 | 0.914467 | 0.878505 | 0.949309 | 0.900990 | 0.929066 |
| finetune_epoch_002 | 0.957864 | 0.913220 | 0.874279 | 0.944186 | 0.910000 | 0.924414 |
| finetune_epoch_003 | 0.960369 | 0.916381 | 0.875713 | 0.960373 | 0.910000 | 0.919440 |
| finetune_epoch_004 | 0.960980 | 0.918289 | 0.875283 | 0.960187 | 0.919192 | 0.918493 |
| finetune_epoch_005 | 0.960976 | 0.917804 | 0.874292 | 0.960187 | 0.919192 | 0.917544 |
| finetune_epoch_006 | 0.960980 | 0.916834 | 0.872316 | 0.960187 | 0.919192 | 0.915641 |

## Final Model Choice

- Main model: `outputs/finetune_old_on_official_seed42/epoch_004.pt`.
- Submission copy: `results/model.pt`.
- Backup model: `outputs/effb0_seed42/best.pt`.

Reasoning:

- `epoch_004` has the best fixed official validation Macro-F1 among tested
  checkpoints: 0.960980.
- It is also the best external Macro-F1 among fine-tuned checkpoints:
  0.918289.
- External Macro-F1 is only 0.004643 below the old model while fixed validation
  Macro-F1 is 0.037659 higher.
- The official ImageNet-retrained model is not selected because external
  Macro-F1 drops to 0.767784 and it predicts cloudy too often.

Main risk:

- Fine-tuning shifts predictions slightly toward cloudy on external data.
  `epoch_004` predicts cloudy 483 times on 1324 external images, compared with
  464 for the old model and 676 for the rejected official model.

## Ensemble Decision

Simple old-model plus fine-tuned-model ensembling was not run. The two models
are not clearly complementary on external_test: the old model is better on
cloudy, rainy, and sunny, while `epoch_004` is only marginally better on snowy.
Using two EfficientNet-B0 models would roughly double CPU inference cost, so it
is not justified without stronger evidence.

## CPU Inference Speed

Source file: `outputs/submission_cpu_benchmark.json`.

Benchmark used `results/model.pt`, loaded `main.py` once per process, read each
external image as an RGB image, converted it to BGR NumPy input, and called
`main.predict(X)` once per image.

| Threads | Images | Total seconds | Seconds/image | Peak RSS MB |
|---:|---:|---:|---:|---:|
| 1 | 1324 | 31.643 | 0.023899 | 746.8 |
| 2 | 1324 | 25.521 | 0.019276 | 750.4 |
| 4 | 1324 | 21.466 | 0.016213 | 752.2 |
| 8 | 1324 | 25.744 | 0.019444 | 750.7 |

Best local setting: 4 CPU threads.

Model file size: 15.59 MB.

## Submission Entrypoint

Files prepared:

- `main.py`
- `results/model.pt`
- `test_submission.py`

`main.py` loads the model at module import, uses CPU only, converts OpenCV BGR
arrays to RGB, applies the training eval preprocessing
Resize -> CenterCrop -> ToTensor -> Normalize, and returns a Python string.

Smoke test passed:

```bash
RAICOM_CPU_THREADS=2 CUDA_VISIBLE_DEVICES="" \
  conda run -n raicom_weather python -c \
  'import main, torch, numpy as np; print(torch.get_num_threads()); print(main.predict(np.zeros((224,224,3), dtype=np.uint8))); print(main._MODEL_LOAD_COUNT)'
```

Output:

```text
2
cloudy
1
```

Submission test passed in this Conda environment:

```bash
CUDA_VISIBLE_DEVICES="" conda run -n raicom_weather python test_submission.py
```

Output:

```text
cv2 is not available; using PIL fallback for local test.
Submission test passed.
Model load count: 1
/home/dyj/Desktop/raicom_weather_2026/data/train/cloudy/cloudy_00001.jpg -> cloudy
/home/dyj/Desktop/raicom_weather_2026/data/train/cloudy/cloudy_00001.jpg -> cloudy
/home/dyj/Desktop/raicom_weather_2026/data/train/cloudy/cloudy_00001.jpg -> cloudy
/home/dyj/Desktop/raicom_weather_2026/data/train/rainy/rainy_00001.jpg -> rainy
```

The current `raicom_weather` environment does not have `cv2`, so the local
test used a PIL fallback to construct the same BGR NumPy input. When OpenCV is
available, `test_submission.py` uses `cv2.imread` directly. No OpenCV/PyTorch
packages were installed or replaced.

## Reproduction Commands

External evaluation for fine-tuned checkpoints:

```bash
for ckpt in initial epoch_001 epoch_002 epoch_003 epoch_004 epoch_005 epoch_006; do
  conda run -n raicom_weather python evaluate_external.py \
    --checkpoint "outputs/finetune_old_on_official_seed42/${ckpt}.pt" \
    --data-dir data/external_test \
    --device cpu \
    --batch-size 64 \
    --workers 0 \
    --output "outputs/finetune_old_on_official_seed42/external_${ckpt}.json"
done
```

Fixed-manifest evaluation:

```bash
conda run -n raicom_weather python evaluate_manifest.py \
  --checkpoint outputs/finetune_old_on_official_seed42/epoch_004.pt \
  --manifest outputs/finetune_old_on_official_seed42/split_manifest.csv \
  --split val \
  --device cpu \
  --batch-size 64 \
  --workers 0 \
  --output outputs/fixed_manifest_eval/ft_epoch_004.json
```

GPU-only follow-up experiments to run in a normal terminal:

```bash
conda run -n raicom_weather python train.py \
  --data-dir data/train \
  --model efficientnet_b0 \
  --init-checkpoint outputs/effb0_seed42/best.pt \
  --epochs 4 \
  --scheduler-epochs 4 \
  --lr 5e-6 \
  --weight-decay 1e-4 \
  --label-smoothing 0.05 \
  --class-weight sqrt_inverse \
  --seed 42 \
  --device cuda \
  --batch-size 32 \
  --workers 4 \
  --save-every-epoch \
  --output-dir outputs/finetune_lr5e-6_seed42

conda run -n raicom_weather python train.py \
  --data-dir data/train \
  --model efficientnet_b0 \
  --init-checkpoint outputs/effb0_seed42/best.pt \
  --epochs 4 \
  --scheduler-epochs 4 \
  --lr 2e-5 \
  --weight-decay 1e-4 \
  --label-smoothing 0.05 \
  --class-weight sqrt_inverse \
  --seed 42 \
  --device cuda \
  --batch-size 32 \
  --workers 4 \
  --save-every-epoch \
  --output-dir outputs/finetune_lr2e-5_seed42

conda run -n raicom_weather python train.py \
  --data-dir data/train \
  --model efficientnet_b0 \
  --init-checkpoint outputs/effb0_seed42/best.pt \
  --epochs 4 \
  --scheduler-epochs 4 \
  --lr 1e-5 \
  --weight-decay 1e-4 \
  --label-smoothing 0.00 \
  --class-weight sqrt_inverse \
  --seed 42 \
  --device cuda \
  --batch-size 32 \
  --workers 4 \
  --save-every-epoch \
  --output-dir outputs/finetune_ls0_seed42

conda run -n raicom_weather python train.py \
  --data-dir data/train \
  --model efficientnet_b0 \
  --init-checkpoint outputs/effb0_seed42/best.pt \
  --epochs 4 \
  --scheduler-epochs 4 \
  --lr 1e-5 \
  --weight-decay 1e-4 \
  --label-smoothing 0.05 \
  --class-weight none \
  --seed 42 \
  --device cuda \
  --batch-size 32 \
  --workers 4 \
  --save-every-epoch \
  --output-dir outputs/finetune_no_class_weight_seed42
```

Each follow-up experiment must be evaluated on both the fixed manifest and
`data/external_test` before it can replace `results/model.pt`.
