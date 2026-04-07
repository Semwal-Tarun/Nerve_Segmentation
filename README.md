# Nerve Segmentation - Medical Image Segmentation with Attention U-Net

**Optimized for High Dice Score with Proper Generalization**

This project implements an Attention U-Net model for detecting and segmenting nerves in ultrasound images. The model is optimized specifically for medical imaging applications with focus on:
- ✅ **High Dice Score** (primary metric for segmentation)
- ✅ **Proper Generalization** (dropout + L2 regularization + augmentation)
- ✅ **Handling Class Imbalance** (many images have no nerves)

---

## 📁 Project Structure

```
Nerve_Segmentation/
├── src/                          # All source code
│   ├── config.py                # Centralized configuration
│   ├── models.py                # Attention U-Net architecture  
│   ├── data_loader.py           # Data loading pipeline
│   ├── losses.py                # Custom Dice loss (primary)
│   ├── metrics.py               # Evaluation metrics (Dice, IoU, etc)
│   ├── train.py                 # Training script
│   ├── inference.py             # Prediction pipeline
│   ├── utils.py                 # Helper functions
│   ├── README.md                # Detailed documentation
│   └── requirements.txt          # Dependencies
│
├── notebooks/                    # Jupyter notebooks
│   ├── NERVE_SEGMENTATION_PIPELINE.ipynb  # Demo notebook
│   ├── DBUU_Nerve_Project.ipynb           # Original notebook
│   └── Model_Training.ipynb               # Colab training reference
│
├── ready_data/                   # Preprocessed training data
│   ├── images/                  # 5635 ultrasound images (256x256)
│   └── masks/                   # 5635 nerve segmentation masks
│
├── test/                         # 5508 test images (unlabeled)
├── train/                        # Raw training data (11270 files)
├── logs/                         # Training logs & TensorBoard data
├── outputs/                      # Model artifacts & results
├── models/                       # Saved model weights
├── experiments/                  # Experiment tracking
│
├── requirements.txt              # Root level dependencies
└── .gitignore                    # Git ignore rules
```

---

## 🎯 Key Features for High Dice Score

### 1. **Dice Loss (Not Binary Crossentropy)**
- Primary loss function for segmentation is `Dice Loss`
- Directly optimizes for Dice coefficient
- Better handles class imbalance (many empty images)

### 2. **Regularization for Generalization**
- **Dropout**: 30% dropout in all conv blocks
- **L2 Regularization**: Weight penalty to prevent overfitting
- **Data Augmentation**: Rotation, shifts, flips, zoom
- **Batch Normalization**: Stable training

### 3. **Dataset Understanding**
```
Ready Data Statistics:
- Total images: 5,635
- Image size: 256×256 pixels (grayscale)
- Nerve coverage: 0-4% of pixels per image
- Many images (40%+) have NO nerves (empty images)
- This is HIGHLY IMBALANCED data
```

### 4. **Class Weighting**
- Positive class (nerve): weight = 10.0
- Negative class (background): weight = 1.0
- Penalizes missing nerves more heavily

### 5. **Training Configuration**
```
Optimizations for high Dice:
- Loss: Dice Loss (custom)
- Metric: Dice Coefficient (primary)
- Epochs: 30 (more time for convergence)
- Batch Size: 16 (balanced training)
- Learning Rate: 1e-4 (stable)
- Early Stopping: patience=8 (more generous)
- Augmentation: ENABLED (prevent overfitting)
```

---

## 🚀 Quick Start

### Installation
```bash
cd c:\Users\Tarun\OneDrive\Desktop\Nerve_Segmentation

# Install dependencies
pip install -r src/requirements.txt
```

### Training
```bash
# From project root
python src/train.py

# Model trains on ready_data/ and saves to models/nerve_segmentation_model.h5
# Logs saved to logs/
# Artifacts saved to outputs/
```

### Inference
```python
from src.inference import NerveSegmentationPredictor

predictor = NerveSegmentationPredictor()
mask = predictor.predict("ready_data/images/image_001.tif")
```

### Evaluation
```python
from src.metrics import SegmentationMetrics

metrics = SegmentationMetrics.evaluate_all(y_true, y_pred)
print(f"Dice: {metrics['dice']:.4f}")
print(f"IoU: {metrics['jaccard']:.4f}")
```

---

## 📊 Model Architecture

**Attention U-Net with Regularization:**

```
Input (256×256×1)
    ↓
Encoder 1: Conv+BN+ReLU+Dropout → 64 filters → MaxPool
    ↓ (skip)
Encoder 2: Conv+BN+ReLU+Dropout → 128 filters → MaxPool
    ↓ (skip)
Encoder 3: Conv+BN+ReLU+Dropout → 256 filters → MaxPool
    ↓ (skip)
Encoder 4: Conv+BN+ReLU+Dropout → 512 filters → MaxPool
    ↓
Bottleneck: Conv+BN+ReLU+Dropout → 1024 filters
    ↓
Decoder 4: UpSample + Attention + Skip (512) + Conv
    ↓
Decoder 3: UpSample + Attention + Skip (256) + Conv
    ↓
Decoder 2: UpSample + Attention + Skip (128) + Conv
    ↓
Decoder 1: UpSample + Attention + Skip (64) + Conv
    ↓
Output: Conv (1 filter) + Sigmoid
    ↓
Output (256×256×1) - Binary Nerve Mask
```

**Key Components:**
- **Attention Gates**: Focus on nerve regions, suppress noise
- **Skip Connections**: Preserve fine details from encoder
- **Dropout (30%)**: Prevent co-adaptation of neurons
- **L2 Regularization**: Penalize large weights
- **Batch Normalization**: Stable training

---

## 📈 Expected Performance

**With proper Dice optimization:**
- Train Dice: 0.85-0.92
- Validation Dice: 0.80-0.88  
- Test Dice: 0.78-0.85

**Note:** Class imbalance means lower absolute numbers are expected, but Dice handles this properly.

---

## 🔧 Configuration (src/config.py)

All settings in one place:

```python
# Loss Function - DICE (primary)
LOSS_FUNCTION = "dice"

# Epochs - more time for Dice convergence
EPOCHS = 30

# Augmentation - ENABLED to prevent overfitting
USE_AUGMENTATION = True

# Regularization
MODEL_DROPOUT_RATE = 0.3
L2_REGULARIZATION = 1e-5

# Class weighting for imbalance
CLASS_WEIGHT = {0: 1.0, 1: 10.0}
```

---

## 📁 File Organization

✅ **ALL files are in folders** - no loose files in root:
- `src/` - all Python code and configs
- `notebooks/` - all Jupyter notebooks  
- `ready_data/` - training images and masks
- `test/` - test images
- `train/` - raw data
- `logs/`, `outputs/`, `models/` - training artifacts
- `experiments/` - experiment tracking

---

## 🎓 Key Concepts

### Why Dice Loss Over BCE?
- **BCE**: Treats all pixels equally
- **Dice**: Focuses on overlap between prediction and ground truth
- **Better for**: Segmentation with class imbalance

### Why Dropout and L2?
- Prevents overfitting by reducing co-adaptation
- Ensures model generalizes to unseen test data
- Critical for medical imaging where generalization is essential

### Why Data Augmentation?
- Increases effective training set size
- Teaches model robustness to variations
- Realistic augmentations (rotations, shifts) mimic probe movements

---

## 📚 References

- **Attention U-Net**: [Arxiv 1804.03999](https://arxiv.org/abs/1804.03999)
- **Dice Loss**: Standard metric for medical segmentation
- **Focal Tversky Loss**: Available in `src/losses.py` for harder cases

---

## 🐛 Troubleshooting

**Q: GPU memory error?**
A: Reduce `BATCH_SIZE` in `src/config.py`

**Q: Model not converging?**
A: Check data quality, try lower `LEARNING_RATE`

**Q: Low Dice score?**
A: Enable `USE_AUGMENTATION=True` in config, increase `EPOCHS`

---

**Dataset**: 5,635 ultrasound images with nerve segmentation masks  
**Status**: Production Ready ✅  
**Last Updated**: April 2026
