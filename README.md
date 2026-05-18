# CIFAR-100 图像分类模型基准测试

在 CIFAR-100 数据集上对 10 种深度学习模型进行基准测试，从简单 CNN 到现代架构。

## 实验结果

| 排名 | 实验 | 模型 | 最佳验证准确率 | 参数量 | 训练时间 |
|:----:|-----------|-------|:----------:|--------|------|
| 1 | e6_wrn | **WideResNet-28-10** | **79.80%** | 36.5M | 63.3 min |
| 2 | e7_resnet50 | ResNet-50 | 73.36% | 23.7M | 25.2 min |
| 3 | e10_densenet169 | DenseNet-169 | 72.08% | 12.6M | 33.9 min |
| 4 | e4_resnet | ResNet-34 | 71.82% | 21.3M | 11.9 min |
| 5 | e9_densenet121 | DenseNet-121 | 71.56% | 7.0M | 29.0 min |
| 6 | e8_seresnet50 | SE-ResNet-50 | 70.54% | 28.7M | 33.1 min |
| 7 | e5_resnet_se | SE-ResNet-34 | 70.28% | 21.5M | 12.7 min |
| 8 | e3_baseline_aug | BaselineCNN (+BN, +aug) | 65.20% | 10.0M | 4.5 min |
| 9 | e2_baseline_bn | BaselineCNN (+BN) | 57.56% | 10.0M | 3.6 min |
| 10 | e1_baseline | BaselineCNN (无BN, 无aug) | 46.50% | 10.0M | 3.3 min |

所有实验使用相同配置：batch_size=512，AdamW + CosineAnnealingLR（WRN 使用 SGD），100 epoch（WRN 为 150 epoch），混合精度训练（AMP）。

## 关键发现

### WideResNet 最优
WRN-28-10 以 **79.80%** 的准确率大幅领先，比第二名高出 6.4 个百分点。其宽度优先设计（widen_factor=10）在 CIFAR-100 上极为有效。

### ResNet-50 vs ResNet-34
ResNet-50（73.36%）比 ResNet-34（71.82%）提升 1.5 个百分点，参数仅增加约 10%。Bottleneck 结构带来了有意义的收益。

### SE 注意力模块适得其反
SE-ResNet-34（70.28%）低于 ResNet-34（71.82%），SE-ResNet-50（70.54%）同样低于 ResNet-50（73.36%）。在 CIFAR 尺度上，Squeeze-and-Excitation 似乎增加了噪声而非有用的信号。

### DenseNet 参数效率最高
DenseNet-121 仅用 **7.0M** 参数达到 71.56%——是高级模型中参数最少的。DenseNet-169 以 12.6M 参数达到 72.08%。

### 消融验证：BN > 数据增广
e1→e2→e3 序列确认了各组件的贡献：
- BatchNorm：+11.1%（46.50% → 57.56%）
- 数据增广：+7.6%（57.56% → 65.20%）

## 对比图表

### 1. 训练与验证 Loss

![Loss 曲线](outputs/figures/comparison_loss.png)

### 2. 训练与验证准确率

![准确率曲线](outputs/figures/comparison_accuracy.png)

### 3. 验证准确率全景对比

![Val 准确率](outputs/figures/val_accuracy_all.png)

### 4. 最佳验证准确率排名

![排名柱状图](outputs/figures/best_val_acc_bar.png)

## 实验配置

| 实验 | 模型 | 优化器 | 学习率 | Epoch | 数据增广 | Cutout |
|-----------|-------|-----------|----|:-----:|:---:|:------:|
| e1_baseline | BaselineCNN | AdamW | 1e-3 | 100 | 否 | 否 |
| e2_baseline_bn | BaselineCNN +BN | AdamW | 1e-3 | 100 | 否 | 否 |
| e3_baseline_aug | BaselineCNN +BN | AdamW | 1e-3 | 100 | 是 | 否 |
| e4_resnet | ResNet-34 | AdamW | 1e-3 | 100 | 是 | 否 |
| e5_resnet_se | SE-ResNet-34 | AdamW | 1e-3 | 100 | 是 | 否 |
| e6_wrn | WideResNet-28-10 | SGD | 1e-1 | 150 | 是 | 是 |
| e7_resnet50 | ResNet-50 | AdamW | 1e-3 | 100 | 是 | 否 |
| e8_seresnet50 | SE-ResNet-50 | AdamW | 1e-3 | 100 | 是 | 否 |
| e9_densenet121 | DenseNet-121 | AdamW | 1e-3 | 100 | 是 | 否 |
| e10_densenet169 | DenseNet-169 | AdamW | 1e-3 | 100 | 是 | 否 |

## 复现指南

### 环境要求

- Python 3.10+
- CUDA 12.4
- NVIDIA GPU（推荐 8GB+ 显存）
- 操作系统：Linux（推荐）或 Windows

### 1. 克隆仓库

```bash
git clone https://github.com/AlexDrives/cv_hw2.git
cd cv_hw2
```

### 2. 创建环境并安装依赖

```bash
conda create -n cv_hw python=3.10 -y
conda activate cv_hw

# PyTorch (CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 其他依赖
pip install scikit-learn pandas seaborn wandb tqdm matplotlib numpy pyyaml
```

### 3. 准备数据

CIFAR-100 数据集会在首次训练时自动下载到 `data/` 目录。也可手动下载：

```bash
mkdir -p data
python -c "from torchvision import datasets; datasets.CIFAR100(root='data', train=True, download=True); datasets.CIFAR100(root='data', train=False, download=True)"
```

### 4. 训练

训练单个实验：

```bash
python scripts/train.py --exp e4_resnet --wandb
```

一次性训练全部 10 个实验：

```bash
# 前 6 个实验
bash run_all.sh

# 后 4 个实验（ResNet-50, SE-ResNet-50, DenseNet-121, DenseNet-169）
bash run_new.sh
```

`--wandb` 标志用于启用 Weights & Biases 日志记录（需要先 `wandb login`）。

### 5. 评估

在测试集上评估训练好的模型：

```bash
python scripts/eval.py --exp e4_resnet
```

### 6. 生成对比图表

所有实验完成后：

```bash
python scripts/plot_results.py
```

### 训练速度优化

默认配置针对 NVIDIA L40（46GB）优化：
- `batch_size=512`：适合 8GB+ 显存
- `num_workers=8`：适合 8 核以上 CPU

可根据硬件调整 `configs/experiments.yaml` 中的这两个参数。

## 模型架构

### BaselineCNN
3 阶段卷积网络（64→128→256 通道）+ 最大池化，后接 2 层 MLP 分类器。可配置宽度倍数和 BatchNorm。

### ResNet-34 / ResNet-50
CIFAR 适配版 ResNet：3×3 stride=1 首层卷积（替代标准 7×7+maxpool，适配 32×32 输入）。
- ResNet-34：BasicBlock（两个 3×3 卷积），layers [3,4,6,3]
- ResNet-50：Bottleneck（1×1→3×3→1×1），layers [3,4,6,3]

### SE-ResNet-34 / SE-ResNet-50
带 Squeeze-and-Excitation 通道注意力的 ResNet。降维比 = 8。

### WideResNet-28-10
widen_factor=10，dropout=0.3。残差块采用 BN-ReLU-Conv 顺序。

### DenseNet-121 / DenseNet-169
DenseNet-BC，growth_rate=32，compression=0.5，bottleneck=4。
- DenseNet-121：block layers [6,12,24,16]
- DenseNet-169：block layers [6,12,32,32]

## 项目结构

```
cv_hw2/
├── configs/
│   └── experiments.yaml      # 10 个实验配置
├── scripts/
│   ├── train.py              # 训练入口
│   ├── eval.py               # 测试集评估
│   ├── plot_results.py       # 生成对比图表
│   └── upload_wandb.py       # 上传历史数据到 wandb
├── src/
│   ├── config.py             # YAML 配置加载
│   ├── data.py               # CIFAR-100 数据加载 + Cutout 增广
│   ├── engine.py             # 训练/验证循环 + AMP 混合精度
│   ├── utils.py              # 工具函数
│   ├── plots.py              # matplotlib 绘图
│   └── models/
│       ├── baseline.py       # BaselineCNN
│       ├── resnet.py         # ResNet-18/34/50
│       ├── se_resnet.py      # SE-ResNet-18/34/50
│       ├── wrn.py            # WideResNet-28-10
│       └── densenet.py       # DenseNet-121/169
└── outputs/                  # 训练输出（不在版本控制中）
    └── figures/              # 对比图表
```

## Wandb

训练日志实时同步至 Weights & Biases：
https://wandb.ai/alex20160117-sjtu-hpc-center/cv_hw
