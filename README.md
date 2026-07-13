# WDCNet — Multi-domain Wavelet-Decoupled Convolutional Network 

[![KBS](https://img.shields.io/badge/Knowledge--Based_Systems-Accepted-2a6f97?style=flat-square)](https://www.sciencedirect.com/journal/knowledge-based-systems)
[![GitHub](https://img.shields.io/badge/GitHub-Cooing--code%2FWDCNet-181717?style=flat-square&logo=github)](https://github.com/Cooing-code/WDCNet)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

A **lightweight, frequency-decoupled** architecture for fetal ultrasound **Nuchal Translucency (NT) plane quality assessment**.  
WDCNet explicitly encodes Haar DWT frequency decomposition into a **triple-stream encoder** design, achieving **89.10% accuracy** with only **6.06 M parameters** and **0.43 GFLOPs** — matching DenseNet-169 (103.84 M) and EfficientNet-B0 (35.21 M) at a fraction of the cost.

> **Paper**: "Multi-domain Wavelet-Decoupled Convolutional Network for Fetal Ultrasound Nuchal Translucency Quality Assessment"  
> Accepted by **KBS (Knowledge-Based Systems)** 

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
@article{zhao2026wdcnet,

  title   = {Multi-domain wavelet-decoupled convolutional network for fetal ultrasound nuchal translucency quality assessment},
  author  = {Zhao, Lili and Luo, Bowen and Xu, Jian and Xu, Yuanyuan},
  journal = {Knowledge-Based Systems},
  volume  = {351},
  pages   = {116628},
  year    = {2026},
  issn    = {0950-7051},
  doi     = {10.1016/j.knosys.2026.116628},
  url     = {https://doi.org/10.1016/j.knosys.2026.116628}
} 
```

---

### License

Released under the MIT License. See [LICENSE](LICENSE) for details.
