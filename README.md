# 🧠 Brain Tumor MRI Classification using a Custom CNN (PyTorch)

A deep learning project that builds, trains, and evaluates a custom **Convolutional Neural Network (CNN) from scratch** in PyTorch for classifying brain MRI scans. Designed and trained on Google Colab (Tesla T4 GPU), the notebook covers the full workflow from automated dataset ingestion and exploratory data analysis to overfitting diagnostics and per-class evaluation.

---

## 📋 Table of Contents
- [Dataset Overview](#-dataset-overview)
- [Data Preprocessing & Augmentation](#-data-preprocessing--augmentation)
- [Model Architecture](#-model-architecture)
- [Training Configuration](#-training-configuration)
- [Results & Performance](#-results--performance)
- [Key Findings & Known Limitations](#-key-findings--known-limitations)
- [Getting Started](#-getting-started)
- [Future Improvements](#-future-improvements)

---

## 📂 Dataset Overview

The dataset is downloaded automatically via `gdown` from Google Drive and extracted into class subdirectories. In total, `ImageFolder` loads **30,196 MRI images** across **3 subdirectories**:

| Class Label | Image Count | Share |
| :--- | :---: | :---: |
| `No Tumor` | 13,273 | 43.96% |
| `Tumor(Augmented)` | 13,252 | 43.89% |
| `Tumor(Original)` | 3,671 | 12.16% |
| **Total** | **30,196** | **100%** |

### Stratified Dataset Split (70 / 15 / 15)
Using `train_test_split` with `SEED = 42` for reproducibility:
- **Training Set:** 21,137 images (70%) — *augmented*
- **Validation Set:** 4,529 images (15%) — *clean*
- **Test Set:** 4,530 images (15%) — *clean*

---

## ⚙️ Data Preprocessing & Augmentation

All MRI scans are resized to **128 × 128 RGB** and normalized to `[-1, 1]` using `mean = [0.5, 0.5, 0.5]` and `std = [0.5, 0.5, 0.5]`.

To improve generalization, online data augmentation is applied **only to the training set**:
- Random Horizontal Flip (`p = 0.5`)
- Random Rotation (`±15°`)
- Color Jitter (`brightness = 0.2`, `contrast = 0.2`, `saturation = 0.1`)

---

## 🏗️ Model Architecture

`BrainTumorCNN` is a custom VGG-inspired convolutional network built from scratch without pre-trained weights:

```text
Input (3 × 128 × 128)
 ├── Block 1: [Conv3×3(32) → BN → ReLU] × 2 → MaxPool2×2  → (32 × 64 × 64)
 ├── Block 2: [Conv3×3(64) → BN → ReLU] × 2 → MaxPool2×2  → (64 × 32 × 32)
 ├── Block 3: [Conv3×3(128) → BN → ReLU] × 2 → MaxPool2×2 → (128 × 16 × 16)
 ├── Block 4: [Conv3×3(256) → BN → ReLU] × 2 → MaxPool2×2 → (256 × 8 × 8)
 ├── Block 5: [Conv3×3(512) → BN → ReLU] × 2 → MaxPool2×2 → (512 × 4 × 4)
 ├── Global Average Pooling (AdaptiveAvgPool2d(1))         → (512 × 1 × 1)
 └── Classifier: Flatten → Dropout(0.5) → Linear(512 → 3)  → Output Logits
