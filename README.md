# ROSELIA: Robust Optimization for Small-sample Extraction via Low-high Integrated Attention in Wavelet-Decoupled Fetal Ultrasound Quality Assessment

*(Code repository for the Wavelet-Decoupled Convolutional Network, WDCNet)*

> 🇨🇳 [中文版说明](#中文版说明) | 🇬🇧 [English](#english)

---

## English

[![KBS](https://img.shields.io/badge/Knowledge--Based_Systems-Accepted-2a6f97?style=flat-square)](https://www.sciencedirect.com/journal/knowledge-based-systems)
[![GitHub](https://img.shields.io/badge/GitHub-Cooing--code%2FWDCNet-181717?style=flat-square&logo=github)](https://github.com/Cooing-code/WDCNet)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

A **lightweight, frequency-decoupled** architecture for fetal ultrasound **Nuchal Translucency (NT) plane quality assessment**.  
WDCNet explicitly encodes Haar DWT frequency decomposition into a **triple-stream encoder** design, achieving **89.10% accuracy** with only **6.06 M parameters** and **0.43 GFLOPs** — matching DenseNet-169 (103.84 M) and EfficientNet-B0 (35.21 M) at a fraction of the cost.

> **Paper**: "ROSELIA: Robust Optimization for Small-sample Extraction via Low-high Integrated Attention in Wavelet-Decoupled Fetal Ultrasound Quality Assessment"  
> Accepted by **Knowledge-Based Systems** (KNOSYS-D-26-09642)

---

### Architecture Overview

![WDCNet overall dataflow](docs/images/WDCNet_Dataflow.png)

WDCNet processes each ultrasound image through four stages:

1. **Haar DWT Decomposition** — A single-level Haar wavelet transform decomposes the input into three complementary views: low-frequency approximation (LL), raw spatial signal, and high-frequency detail (LH / HL / HH).  
2. **Frequency-Specific Encoding** — Three independent WRPB (Wavelet Residual Pyramid Block) encoder branches extract semantics tailored to each frequency band.  
3. **PyramidFusion** — Stage-adaptive cross-frequency aggregation: lightweight ECA attention at shallow stages and bidirectional cross-attention at deep semantic stages.  
4. **Classification with Consistency Regularization** — Global average pooling → linear classifier, jointly optimized with a Teacher–Student consistency objective.

![WRPB block detail](docs/images/WRPB.png)

---

### Key Results

#### Efficiency–Accuracy Pareto Frontier

| Model | Params (M) | GFLOPs | Accuracy |
|---|---|---|---|
| **WDCNet (Ours)** | **6.06** | **0.43** | **89.10%** |
| EfficientNet-B0 | 35.21 | 1.06 | 89.10% |
| DenseNet-169 | 103.84 | 8.36 | 89.10% |
| ResNet-152 | 252.52 | 20.70 | 84.62% |
| SEMC | 151.52 | 76.07 | 71.71% |
| EchoCare | 95.16 | 79.48 | 63.44% |

> WDCNet reaches the same accuracy as EfficientNet-B0 and DenseNet-169 while being **5.8× / 17.1×** smaller and **2.5× / 19.4×** cheaper in computation.

#### Performance on Private NT Dataset

| Metric | Value |
|---|---|
| Accuracy | **89.10%** |
| ROC-AUC | **92.09%** |
| Parameters | 6.06 M |
| GFLOPs | 0.43 |

---

### Quick Start

#### Installation

```bash
pip install -r requirements.txt
# Wavelet transform support
pip install pytorch_wavelets
```

#### Expected Dataset Layout

Default private dataset config assumes a binary directory:

```text
data/private_ultrasound_qc/
  Abn/
  Nor/
```

If you use pre-defined split files:

```text
data/private_ultrasound_qc/splits/
  train_normal.txt   train_abnormal.txt
  val_normal.txt     val_abnormal.txt
  test_normal.txt    test_abnormal.txt
```

Each text file contains one image path per line, relative to `image_root` or as an absolute path.

#### Train an Experiment

```bash
# Stage 0 — Supervised baseline (single-stream ResNet)
python scripts/train.py --config configs/experiments/stage0_baseline.yaml

# Stage 3A — Full WDCNet with Mean Teacher consistency (main paper result)
python scripts/train.py --config configs/experiments/stage3_A_mean_teacher.yaml
```

#### Evaluation

```bash
python scripts/evaluate.py --checkpoint output/<timestamp>_<experiment>/best.pt
```

Training outputs are saved to `output/<timestamp>_<experiment_name>/`.

---

### Ablation Experiment Stages

| Stage | Purpose | Config |
|---|---|---|
| **0** | Supervised baseline — single-stream ResNet | `stage0_baseline.yaml` |
| **1A** | Single-stream encoding only | `stage1_A_single_stream.yaml` |
| **1B** | Multi-stream (3-branch) encoding | `stage1_B_multi_stream.yaml` |
| **2A** | Multi-stream with standard ResNet blocks | `stage2_A_resnet_blocks.yaml` |
| **2B** | Multi-stream with WRPB blocks | `stage2_B_wrpb_blocks.yaml` |
| **3A** | Full WDCNet + Mean Teacher consistency | `stage3_A_mean_teacher.yaml` |

---

### Project Structure

```
WDCNet/
├── src/wdcnet/           # Core source
│   ├── api/              # Abstract base classes (BaseModel, BaseEncoder, BaseFusion)
│   ├── models/           # Model implementations
│   │   ├── encoders/     # ResNet, WRPBResNet encoders
│   │   ├── fusion/       # PyramidFusion, SimpleConcatFusion
│   │   ├── components/   # WRPB, MWPT, MWPA, GDFN blocks
│   │   └── wdc_net.py    # WDCNet assembly + factory
│   ├── engine/           # Training pipeline
│   │   ├── pipeline.py   # Unified entry for all experiments
│   │   ├── trainer.py    # Supervised & MT training loops
│   │   ├── mean_teacher.py
│   │   ├── losses/       # Supervised & consistency losses
│   │   └── ema.py        # Exponential Moving Average
│   ├── data/             # Dataset & transforms
│   │   ├── datasets.py   # UltrasoundSplitDataset, K-Fold builder
│   │   └── transforms/   # WaveletDecomposition, augmentation, normalization
│   └── utils/            # Config, checkpoint, metrics, logging, visualization
├── configs/
│   ├── datasets/         # Dataset paths & splits
│   ├── experiments/      # One-click runnable ablation configs (Stage 0–3A)
│   ├── model/            # Architecture configs
│   └── train/            # Optimizer, dataloader, Mean Teacher settings
├── scripts/
│   ├── train.py          # Training CLI
│   └── evaluate.py       # Evaluation
└── docs/images/          # Architecture and qualitative figures
```

---

### Visualizations

**Preprocessing Samples**

![Preprocessing examples](docs/images/preprocessing_sample.png)

**Grad-CAM Activation Maps**

![Grad-CAM examples](docs/images/gradcam_sample.png)

**Efficiency–Accuracy Pareto Frontier**

![Pareto frontier](docs/images/pareto_frontier.png)

---

### Notes

- The private fetal ultrasound dataset is **not** distributed with this repository.
- This is a **research release** aligned with the paper, not a production package.
- Some auxiliary config files may remain in the tree for internal comparison purposes.

---

### Citation

If you find this work useful, please cite:

```bibtex
@article{zhao2026roselia,
  title   = {ROSELIA: Robust Optimization for Small-sample Extraction via Low-high Integrated Attention in Wavelet-Decoupled Fetal Ultrasound Quality Assessment},
  author  = {Zhao, Lili and Luo, Bowen and Xu, Jian and Xu, Yuanyuan},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {Accepted}
}
```

---

### License

Released under the MIT License. See [LICENSE](LICENSE) for details.

---

---

## 中文版说明

[![KBS](https://img.shields.io/badge/知识系统-已接受-2a6f97?style=flat-square)](https://www.sciencedirect.com/journal/knowledge-based-systems)
[![GitHub](https://img.shields.io/badge/GitHub-Cooing--code%2FWDCNet-181717?style=flat-square&logo=github)](https://github.com/Cooing-code/WDCNet)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)

WDCNet 是一个面向**胎儿超声颈项透明层（NT）平面图像质量评估**的轻量级频率解耦卷积网络。  
该网络将 Haar 离散小波变换（DWT）显式嵌入**三流编码器**架构，仅以 **6.06 M 参数** 和 **0.43 GFLOPs** 的计算代价达到 **89.10% 准确率**，与参数量高出 17 倍的 DenseNet-169 和 5.8 倍的 EfficientNet-B0 持平。

> **论文**：《ROSELIA: 面向小波解耦胎儿超声质量评估的低高频聚合注意力小样本鲁棒优化》  
> 已被 **Knowledge-Based Systems**（KNOSYS-D-26-09642）录用

---

### 网络架构

![WDCNet 整体数据流](docs/images/WDCNet_Dataflow.png)

WDCNet 对每张超声图像执行四个阶段的处理：

1. **Haar DWT 频率解耦** — 单级 Haar 小波变换将输入分解为低频近似（LL）、原始空间和高频细节（LH / HL / HH）三路视图。  
2. **频率专用编码** — 三条独立的 WRPB（小波残差金字塔块）编码器分支分别提取各频带的语义特征。  
3. **PyramidFusion 金字塔融合** — 浅层使用轻量 ECA 注意力，深层使用双向跨频率注意力，逐阶段融合互补信息。  
4. **分类 + 一致性正则** — 全局平均池化 → 线性分类器，并通过 Teacher–Student 一致性目标联合优化。

![WRPB 模块细节](docs/images/WRPB.png)

---

### 核心结果

#### 效率–精度 Pareto 前沿对比

| 模型 | 参数量 (M) | GFLOPs | 准确率 |
|---|---|---|---|
| **WDCNet（本文）** | **6.06** | **0.43** | **89.10%** |
| EfficientNet-B0 | 35.21 | 1.06 | 89.10% |
| DenseNet-169 | 103.84 | 8.36 | 89.10% |
| ResNet-152 | 252.52 | 20.70 | 84.62% |
| SEMC | 151.52 | 76.07 | 71.71% |
| EchoCare | 95.16 | 79.48 | 63.44% |

> WDCNet 在达到与 EfficientNet-B0 / DenseNet-169 **相同精度**的前提下，参数量分别减少 **5.8× / 17.1×**，计算量分别减少 **2.5× / 19.4×**。

#### 私有 NT 数据集性能

| 指标 | 数值 |
|---|---|
| 准确率 | **89.10%** |
| ROC-AUC | **92.09%** |
| 参数量 | 6.06 M |
| 计算量 | 0.43 GFLOPs |

---

### 快速开始

#### 安装依赖

```bash
pip install -r requirements.txt
# 小波变换支持
pip install pytorch_wavelets
```

#### 数据集目录结构

默认私有数据集配置假设二分类目录布局：

```text
data/private_ultrasound_qc/
  Abn/
  Nor/
```

如使用预定义划分文件：

```text
data/private_ultrasound_qc/splits/
  train_normal.txt   train_abnormal.txt
  val_normal.txt     val_abnormal.txt
  test_normal.txt    test_abnormal.txt
```

每个文件每行一条图像路径（相对于 `image_root` 或绝对路径均可）。

#### 运行实验

```bash
# Stage 0 — 监督基线（单流 ResNet）
python scripts/train.py --config configs/experiments/stage0_baseline.yaml

# Stage 3A — 完整 WDCNet + Mean Teacher 一致性正则（论文主实验）
python scripts/train.py --config configs/experiments/stage3_A_mean_teacher.yaml
```

#### 评估

```bash
python scripts/evaluate.py --checkpoint output/<时间戳>_<实验名>/best.pt
```

训练输出保存至 `output/<时间戳>_<实验名>/`。

---

### 消融实验阶段说明

| 阶段 | 目的 | 配置文件 |
|---|---|---|
| **0** | 监督基线——单流 ResNet | `stage0_baseline.yaml` |
| **1A** | 仅使用单流编码 | `stage1_A_single_stream.yaml` |
| **1B** | 多流（三分支）编码 | `stage1_B_multi_stream.yaml` |
| **2A** | 多流 + 标准 ResNet 块 | `stage2_A_resnet_blocks.yaml` |
| **2B** | 多流 + WRPB 块 | `stage2_B_wrpb_blocks.yaml` |
| **3A** | 完整 WDCNet + Mean Teacher 一致性 | `stage3_A_mean_teacher.yaml` |

---

### 项目结构

```
WDCNet/
├── src/wdcnet/           # 核心代码
│   ├── api/              # 抽象基类（BaseModel / BaseEncoder / BaseFusion）
│   ├── models/           # 模型实现
│   │   ├── encoders/     # ResNet、WRPBResNet 编码器
│   │   ├── fusion/       # PyramidFusion、SimpleConcatFusion
│   │   ├── components/   # WRPB、MWPT、MWPA、GDFN 模块
│   │   └── wdc_net.py    # WDCNet 组装与工厂方法
│   ├── engine/           # 训练流水线
│   │   ├── pipeline.py   # 所有实验统一入口
│   │   ├── trainer.py    # 监督 & MT 训练循环
│   │   ├── mean_teacher.py
│   │   ├── losses/       # 监督损失 & 一致性损失
│   │   └── ema.py        # 指数移动平均
│   ├── data/             # 数据集与变换
│   │   ├── datasets.py   # UltrasoundSplitDataset、K-Fold 构建器
│   │   └── transforms/   # 小波分解、数据增强、归一化
│   └── utils/            # 配置、检查点、指标、日志、可视化
├── configs/
│   ├── datasets/         # 数据集路径与划分配置
│   ├── experiments/      # 可直接运行的消融实验配置（Stage 0–3A）
│   ├── model/            # 网络架构配置
│   └── train/            # 优化器、数据加载器、Mean Teacher 设置
├── scripts/
│   ├── train.py          # 训练命令行入口
│   └── evaluate.py       # 评估脚本
└── docs/images/          # 架构图与定性分析图
```

---

### 可视化展示

**预处理示例**

![预处理示例](docs/images/preprocessing_sample.png)

**Grad-CAM 激活图**

![Grad-CAM 激活图](docs/images/gradcam_sample.png)

**效率–精度 Pareto 前沿**

![Pareto 前沿](docs/images/pareto_frontier.png)

---

### 注意事项

- 私有胎儿超声数据集**不随本仓库分发**。
- 本仓库为**研究性发布**，面向论文对齐的训练与复现，非生产包。
- 部分辅助配置文件保留于目录树中，仅供内部对比参考。

---

### 引用

如本工作对您有帮助，请引用：

```bibtex
@article{zhao2026roselia,
  title   = {ROSELIA: Robust Optimization for Small-sample Extraction via Low-high Integrated Attention in Wavelet-Decoupled Fetal Ultrasound Quality Assessment},
  author  = {Zhao, Lili and Luo, Bowen and Xu, Jian and Xu, Yuanyuan},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {Accepted}
}
```

---

### 开源协议

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。
