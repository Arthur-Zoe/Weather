# 2026 RAICOM 智海算法调优——四类天气图像分类

这是一套可直接训练、验证、生成预测结果并进行 CPU 推理测速的 PyTorch 工程。目标类别为多云、雨天、雪天、晴天；程序不强制类别文件夹的具体名称，而是按照训练数据中的类别目录自动建立并保存类别顺序。
## 1. 设计选择

- 默认模型：`EfficientNet-B0`。参数量和计算量较小，通常比 ResNet18 有更好的精度潜力，适合本题的 Macro-F1 与 CPU 推理约束。
- 速度备选：`MobileNetV3-Large`。
- 调试基线：`ResNet18`。
- 训练指标：按四类分别计算 F1 后取平均，即 Macro-F1。
- 默认启用 ImageNet 预训练、轻度天气图像增强、类别平衡权重、标签平滑和 EMA。
- 推理只依赖 PyTorch、TorchVision 和 Pillow，不依赖 sklearn、timm 或网络 API。

## 2. 推荐数据目录

```text
data/train/
├── cloudy/        # 多云，文件夹名称以官方数据为准
├── rain/          # 雨天
├── snow/          # 雪天
└── sunny/         # 晴天
```

程序按文件夹名称排序生成类别编号，并将真实顺序写入权重文件。不要手工猜测 0、1、2、3 的含义。

CSV 格式也受支持：

```csv
filename,label
0001.jpg,cloudy
0002.jpg,rain
```

## 3. 安装

```bash
python -m pip install -r requirements.txt
```

在比赛环境中若已安装 PyTorch，不要无必要地升级环境。

## 4. 第一步：检查数据

文件夹形式：

```bash
python analyze_data.py --data-dir data/train
```

CSV 形式：

```bash
python analyze_data.py \
  --csv data/train.csv \
  --image-root data/images
```

结果位于 `outputs/data_analysis/`，包括类别数量、尺寸范围、损坏图片和逐图片信息。

## 5. 第二步：训练验证模型

RTX 4050/常规 GPU 建议从下面命令开始：

```bash
python train.py \
  --data-dir data/train \
  --model efficientnet_b0 \
  --epochs 30 \
  --batch-size 32 \
  --workers 4 \
  --output-dir outputs/effb0_seed42
```

Windows PowerShell 可写成一行：

```powershell
python train.py --data-dir data/train --model efficientnet_b0 --epochs 30 --batch-size 32 --workers 4 --output-dir outputs/effb0_seed42
```

重要输出：

- `best.pt`：验证集 Macro-F1 最高的 EMA 权重；
- `best_metrics.json`：每类 F1 和混淆矩阵；
- `history.csv`：每个 epoch 的损失、准确率和 Macro-F1；
- `classes.json`：类别顺序。

显存不足时先将 `--batch-size` 改为 16。Mo 平台 DataLoader 不稳定时将 `--workers` 改为 0 或 2。

## 6. 三组必要实验

保持数据划分、随机种子和训练参数一致，只改变模型：

```bash
python train.py --data-dir data/train --model resnet18 --epochs 25 --output-dir outputs/resnet18
python train.py --data-dir data/train --model efficientnet_b0 --epochs 30 --output-dir outputs/effb0
python train.py --data-dir data/train --model mobilenet_v3_large --epochs 30 --output-dir outputs/mobilenetv3
```

优先按照验证 Macro-F1 选择模型；差距很小时再比较 CPU 推理速度。

## 7. 类别不均衡和 MixUp

默认使用较温和的 `sqrt_inverse` 类别权重。若四类数量接近，可测试：

```bash
--class-weight none
```

只有基础模型稳定后再测试 MixUp：

```bash
--mixup-alpha 0.2
```

一次只改变一个设置，避免无法判断分数变化原因。

## 8. 在全部训练数据上重训最终模型

先从验证实验确定最佳 epoch，例如 `best.pt` 显示最佳 epoch 为 18。然后使用全部训练数据重训固定 18 个 epoch：

```bash
python train.py \
  --data-dir data/train \
  --model efficientnet_b0 \
  --epochs 18 \
  --val-ratio 0 \
  --output-dir outputs/effb0_full
```

最终权重为 `outputs/effb0_full/final.pt`。完整数据重训只应在模型和参数已确定后进行。

## 9. 本地批量推理

```bash
python predict.py \
  --checkpoint outputs/effb0_seed42/best.pt \
  --input-dir data/test \
  --output-csv outputs/submission.csv \
  --device cpu \
  --batch-size 64 \
  --threads 4
```

默认 CSV 列为 `filename,label`。正式比赛必须按照官方 baseline 的列名、类别编号和函数接口调整。可用参数：

- `--output-label class_index`：输出类别编号；
- `--path-mode relative`：保留相对路径；
- `--save-probabilities`：保存四类概率，用于本地分析；
- `--tta-hflip`：水平翻转 TTA，会使模型计算量约翻倍，默认关闭。

## 10. CPU 推理测速

模型本身测速：

```bash
python benchmark_cpu.py \
  --checkpoint outputs/effb0_seed42/best.pt \
  --batch-size 32 \
  --batches 30
```
- 权重文件大小限制；
- CPU 核数、内存和批大小上限。

这些内容只能以开赛时答题界面的 baseline 为准。
