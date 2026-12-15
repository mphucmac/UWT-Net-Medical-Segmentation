# UWT-Net: Medical Image Segmentation through Multi-Frequency Feature Extraction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mphucmac/UWT-Net-Medical-Segmentation/blob/main/demo/GlaS_Result_Demo.ipynb)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-blue)](https://github.com/mphucmac/UWT-Net-Medical-Segmentation/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An analysis, reproducible Kaggle training pipeline, and interactive Colab/local segmentation demo for **UWT-Net** (*UWT-Net: Mining low-frequency feature information for medical image segmentation*, Zhang et al., MICCAI 2025).

Prepared by **Group 2** — School of Information and Communication Technology, Hanoi University of Science and Technology (HUST), Vietnam.

---

## Project Team

- **Lê Tiến Hưng** (`202517000`)
- **Phạm Gia Khiêm** (`202517016`)
- **Mạc Minh Phúc** (`202517046`)
- **Đoàn Anh Quân** (`202517048`)
- **Hoàng Vinh Bảo** (`202516962`)
- **Supervisor:** Assoc. Prof. Pham Van Hai

---

## Overview

Medical image segmentation requires capturing both global anatomical context and fine boundary details under weak contrast or noisy acquisition conditions. **UWT-Net** integrates **Wavelet Convolutions (`WTConv2d`)** inside **IMFIE (Image Multi-Frequency Feature Information Extraction)** blocks within a U-Net encoder–decoder architecture:

- **Haar Wavelet Decomposition (`db1`)**: Recursively decomposes feature maps into low-frequency (`LL`) and directional high-frequency (`LH`, `HL`, `HH`) subbands across multiple wavelet levels (`wave_level = 2` by default).
- **Large Effective Receptive Field**: Filtering subbands at coarser scales expands receptive coverage exponentially with wavelet depth while parameter count grows linearly.
- **IMFIE Block**: Combines `WTConv2d` (multi-frequency depthwise spatial filtering + inverse wavelet reconstruction) with a standard convolution + BatchNorm + LeakyReLU to mix channel features.
- **Loss Function**: Combined Binary Cross-Entropy and Soft Dice loss (`BCEDiceLoss`).

### Reported Benchmarks (MICCAI 2025 Paper)

From [our technical report](docs/UWT-Net_for_Medical_Segmentation_Report.pdf) summarizing Zhang et al. (MICCAI 2025):

| Method | BUSI (IoU / F1 %) | GlaS (IoU / F1 %) | CVC-ClinicDB (IoU / F1 %) | Average (IoU / F1 %) |
| :--- | :---: | :---: | :---: | :---: |
| U-Net | 63.90 / 77.50 | 87.49 / 93.04 | 83.71 / 91.05 | 78.36 / 87.20 |
| Att-U-Net | 64.19 / 78.26 | 88.05 / 93.42 | 83.57 / 90.94 | 78.60 / 87.54 |
| U-Net++ | 57.41 / 72.11 | 87.07 / 92.96 | 84.61 / 91.53 | 76.36 / 85.53 |
| U-NeXt | 60.19 / 74.94 | 84.32 / 91.48 | 74.25 / 84.92 | 72.92 / 83.78 |
| Rolling-UNet | 63.74 / 77.64 | 87.74 / 93.46 | 81.31 / 89.48 | 77.60 / 86.86 |
| U-Mamba | 61.81 / 75.55 | 87.01 / 93.02 | 84.79 / 91.63 | 77.87 / 86.73 |
| U-KAN | 63.38 / 76.40 | 87.64 / 93.37 | 85.05 / 91.88 | 78.69 / 87.22 |
| **UWT-Net** | **66.57 / 79.65** | **88.26 / 93.76** | **86.08 / 92.46** | **80.30 / 88.62** |

---

## Repository Structure

```text
UWT-Net-Medical-Segmentation/
├── docs/
│   └── UWT-Net_for_Medical_Segmentation_Report.pdf   # Technical report (Group 2)
├── demo/
│   ├── GlaS_Result_Demo.ipynb                        # Interactive Colab / Kaggle / local inference notebook
│   ├── README_GLAS_DEMO.md                           # Detailed demo & recording guide
│   ├── README_DEMO.txt
│   ├── segmentation_demo.py                          # Inference & 4-panel visualization engine
│   ├── UWTNet.py                                     # UWT-Net & WTConv2d model definition
│   ├── glas_demo_bundle.json                         # Bundle manifest & sample metadata
│   ├── glas_UWTNet/
│   │   └── config.yml                                # GlaS mid model config (512x512, wave_level=2)
│   └── inputs/                                       # 8 GlaS + 8 CVC sample image/mask pairs
├── training/
│   ├── Kaggle_UWTNet.ipynb                           # Reproducible Kaggle GPU training notebook
│   ├── README_KAGGLE.md                              # Kaggle setup, resume & experiment guide
│   ├── reproduce.py                                  # Training & evaluation protocol runner
│   ├── UWTNet.py                                     # UWT-Net & WTConv2d model definition
│   ├── dataset.py                                    # Dataset loader
│   ├── losses.py                                     # BCEDiceLoss implementation
│   ├── metrics.py                                    # IoU & Dice evaluation metrics
│   ├── requirements.txt                              # Pinned Kaggle dependencies (Python 3.10–3.13)
│   └── kaggle_bundle.json                            # SHA-256 verification manifest
├── .gitignore
├── LICENSE
└── README.md
```

---

## Large Assets & Downloads (GitHub Releases)

Large binary artifacts (trained weights, full dataset upload archives, presentation slides, and demo video) are excluded from Git history and hosted in **[GitHub Release `v1.0.0`](https://github.com/mphucmac/UWT-Net-Medical-Segmentation/releases/tag/v1.0.0)**:

| Asset | Size | Description |
| :--- | :---: | :--- |
| `glas_UWTNet_model.pth` | ~112.8 MB | Trained GlaS reference checkpoint (`mid`, `wave_level=2`, `512×512`) |
| `glas_demo_bundle.zip` | ~111.6 MB | Complete Colab-ready demo bundle (checkpoint + code + sample pairs) |
| `kaggle_upload.zip` | ~179.5 MB | Complete Kaggle training bundle (source code + 612 CVC & 165 GlaS pairs) |
| `Demo_video.mov` | ~50.0 MB | Screen-recorded GlaS segmentation walkthrough video |
| `UWT-Net_for_Medical_Segmentation_Slides.pptx` | ~5.0 MB | Group 2 presentation slides |

---

## Quick Start

### 1. Run the GlaS Segmentation Demo

#### Option A: Google Colab (1-Click, Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mphucmac/UWT-Net-Medical-Segmentation/blob/main/demo/GlaS_Result_Demo.ipynb)

1. Click the **Open in Colab** badge above to launch [`demo/GlaS_Result_Demo.ipynb`](demo/GlaS_Result_Demo.ipynb) directly from this repository.
2. Select a GPU runtime (**Runtime → Change runtime type → GPU**).
3. Run the cells in order — the setup cell automatically downloads `glas_demo_bundle.zip` from [Release `v1.0.0`](https://github.com/mphucmac/UWT-Net-Medical-Segmentation/releases/tag/v1.0.0) (with a manual upload fallback if needed).

#### Option B: Local Environment
1. Download `glas_UWTNet_model.pth` from [Release `v1.0.0`](https://github.com/mphucmac/UWT-Net-Medical-Segmentation/releases/tag/v1.0.0) and place it at:
   ```text
   demo/glas_UWTNet/model.pth
   ```
2. Install dependencies (`torch`, `PyWavelets`, `PyYAML`, `tifffile`, `opencv-python-headless`, `numpy`, `Pillow`).
3. Open and run [`demo/GlaS_Result_Demo.ipynb`](demo/GlaS_Result_Demo.ipynb) from the `demo/` directory (see [`demo/README_GLAS_DEMO.md`](demo/README_GLAS_DEMO.md) for full instructions).

### 2. Reproduce Training on Kaggle

1. Download `kaggle_upload.zip` from [Release `v1.0.0`](https://github.com/mphucmac/UWT-Net-Medical-Segmentation/releases/tag/v1.0.0) and upload it as a **private Kaggle Dataset**.
2. Import [`training/Kaggle_UWTNet.ipynb`](training/Kaggle_UWTNet.ipynb) into Kaggle, attach the Dataset, and enable **GPU** + **Internet**.
3. Follow [`training/README_KAGGLE.md`](training/README_KAGGLE.md) for `DATASET` (`"cvc"` or `"glas"`), `SPLIT_SEED` (`2981`, `6142`, `1187`), AMP/offload settings, and multi-session checkpoint resume.

> **Note on `training/kaggle_bundle.json`:** Do not modify files inside `training/` before packaging a Kaggle bundle if you rely on the notebook's SHA-256 integrity verification (`code_sha256`).

---

## Acknowledgments & License

- **Upstream Paper & Code:** Pengcheng Zhang, Xiaocao Ouyang, and Ran Peng, *"UWT-Net: Mining low-frequency feature information for medical image segmentation"*, MICCAI 2025 ([Official Repository](https://github.com/zpc2002zpc/UWT-Net)).
- **License:** Distributed under the [MIT License](LICENSE).
