# Nerve Segmentation - Refactored Project

A professional, production-ready implementation of an **Attention U-Net** model for nerve segmentation in ultrasound images.

## 📋 Project Overview

This project detects and segments nerves in ultrasound images using a deep learning approach. The model uses an **Attention U-Net** architecture which combines:
- **U-Net**: Encoder-decoder with skip connections for precise localization
- **Attention Gates**: Focus on important regions while suppressing irrelevant areas

**Key Features:**
- ✅ Modular, maintainable code structure
- ✅ Professional data loading with validation
- ✅ Comprehensive metrics (Dice, IoU, Precision, Recall, F1)
- ✅ Advanced inference with confidence maps and safety buffers
- ✅ Production-ready training pipeline with callbacks
- ✅ Medical-grade visualization tools

## 🗂️ Project Structure

```
Nerve_Segmentation/
├── config.py                      # Centralized configuration
├── models.py                      # Model architecture (Attention U-Net)
├── data_loader.py                 # Data loading & preprocessing
├── train.py                       # Training pipeline
├── inference.py                   # Inference & prediction
├── metrics.py                     # Evaluation metrics
├── utils.py                       # Helper functions
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── nerve_segmentation_model.h5    # Pre-trained weights
├── ready_data/
│   ├── images/                    # Training images
│   └── masks/                     # Training masks
├── test/                          # Test images
├── train/                         # Raw training data
├── logs/                          # Training logs & TensorBoard
└── outputs/                       # Model artifacts & results
```

## 🚀 Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv nerve_env
source nerve_env/bin/activate  # On Windows: nerve_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Training

```bash
# Train from scratch
python train.py

# Model will:
# - Load data from ready_data/images/ and ready_data/masks/
# - Train for 15 epochs with batch size 16
# - Save best model automatically
# - Generate training history plots
```

### 3. Inference

```python
from inference import NerveSegmentationPredictor
from pathlib import Path

# Initialize predictor with trained model
predictor = NerveSegmentationPredictor()

# Predict single image
image_path = "path/to/image.tif"
mask = predictor.predict(image_path)

# Get confidence scores (heatmap)
mask, confidence = predictor.predict(image_path, return_confidence=True)

# Visualize results
predictor.visualize_prediction(image_path, mask, confidence)

# Batch predict multiple images
image_paths = list(Path("test/").glob("*.tif"))
results = predictor.batch_predict(image_paths, save_results=True, output_dir="predictions/")
```

### 4. Evaluation

```python
from metrics import SegmentationMetrics, print_metrics_table

# Calculate metrics for single prediction
y_true = ground_truth_mask
y_pred = predicted_mask

metrics = SegmentationMetrics.evaluate_all(y_true, y_pred)
print(metrics)  # {'dice': 0.85, 'jaccard': 0.75, ...}

# Batch evaluation
all_metrics = SegmentationMetrics.batch_evaluate(masks_true, masks_pred)
print_metrics_table(all_metrics)
```

## ⚙️ Configuration

All hyperparameters are centralized in `config.py`:

```python
# Data Configuration
IMAGE_SIZE = 256                    # Input image size
IMAGE_CHANNELS = 1                  # Grayscale
TRAIN_VAL_SPLIT = 0.2              # 80% train, 20% validation

# Model Configuration
ENCODER_FILTERS = [64, 128, 256, 512]
BOTTLENECK_FILTERS = 1024

# Training Configuration
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3

# Inference Configuration
PREDICTION_THRESHOLD = 0.5          # Binary mask threshold
SAFETY_BUFFER_DISTANCE = 10         # Pixels for safety margin
```

Modify `config.py` to adjust any settings without changing code elsewhere.

## 📊 Model Architecture

**Attention U-Net with 4-level encoder-decoder:**

```
Input (256×256×1)
    ↓
Encoder Block 1 (64 filters) → Skip Connection
    ↓
Encoder Block 2 (128 filters) → Skip Connection
    ↓
Encoder Block 3 (256 filters) → Skip Connection
    ↓
Encoder Block 4 (512 filters) → Skip Connection
    ↓
Bottleneck (1024 filters)
    ↓
Decoder Block 4 (512 filters) + Attention Gate + Skip
    ↓
Decoder Block 3 (256 filters) + Attention Gate + Skip
    ↓
Decoder Block 2 (128 filters) + Attention Gate + Skip
    ↓
Decoder Block 1 (64 filters) + Attention Gate + Skip
    ↓
Output Convolution → Sigmoid Activation
    ↓
Output (256×256×1) - Binary Segmentation Mask
```

**Key Components:**
- **Attention Gates**: Weight skip connection features to focus on nerve regions
- **Double Convolution**: Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU
- **Skip Connections**: Preserve fine-grained details from encoder
- **Spatial Dimensions**: Preserved through careful padding and upsampling

## 📈 Available Metrics

The `metrics.py` module provides comprehensive evaluation:

| Metric | Range | Formula | Use Case |
|--------|-------|---------|----------|
| **Dice** | [0, 1] | 2\*TP/(2\*TP+FP+FN) | Primary metric for seg. |
| **Jaccard (IoU)** | [0, 1] | TP/(TP+FP+FN) | Stricter overlap measure |
| **Precision** | [0, 1] | TP/(TP+FP) | False positive control |
| **Recall** | [0, 1] | TP/(TP+FN) | False negative control |
| **F1 Score** | [0, 1] | 2\*(P\*R)/(P+R) | Harmonic mean |
| **Specificity** | [0, 1] | TN/(TN+FP) | True negative rate |
| **Hausdorff Distance** | [0, ∞) | Max boundary distance | Shape similarity |

Where: TP=True Positive, FP=False Positive, TN=True Negative, FN=False Negative

## 🔍 Inference Features

### Confidence Maps
See raw confidence scores (0-1) showing model certainty:
```python
mask, confidence = predictor.predict(image, return_confidence=True)
```

### Safety Buffers
Add medical safety margins around detected nerves:
```python
safe_mask = predictor.add_safety_buffer(mask, buffer_distance=10)
```

### Batch Processing
Efficiently predict on multiple images:
```python
results = predictor.batch_predict(image_paths, save_results=True)
```

### Visualization
High-quality plots with original, mask, and confidence map:
```python
predictor.visualize_prediction(
    image_path,
    save_path="output.png",
    title="Nerve Segmentation Result"
)
```

## 📝 Training Details

**Data Processing:**
- Images and masks loaded on-the-fly (memory efficient)
- Grayscale normalization: pixel values → [0, 1]
- Automatic train/val split: 80/20 ratio
- Batch shuffling for better convergence

**Optimization:**
- Optimizer: Adam with learning rate 1e-4
- Loss: Binary Crossentropy (suitable for binary segmentation)
- Callbacks:
  - **ModelCheckpoint**: Save best weights automatically
  - **EarlyStopping**: Stop if validation loss plateaus (patience=5)
  - **ReduceLROnPlateau**: Reduce learning rate if stuck
  - **TensorBoard**: Real-time visualization

**Expected Training Time:**
- GPU (NVIDIA V100): ~2 hours (15 epochs)
- GPU (RTX 3080): ~1.5 hours
- CPU: Not recommended

## 🧪 Testing

Test on validation set:
```python
from data_loader import create_data_loader
from inference import NerveSegmentationPredictor
from metrics import SegmentationMetrics

# Load data
data_loader = create_data_loader()
val_images, val_masks = data_loader.get_val_data()

# Predict
predictor = NerveSegmentationPredictor()
predictions = [predictor.predict(img) for img in val_images]

# Evaluate
metrics = SegmentationMetrics.batch_evaluate(val_masks, predictions)
```

## 📋 Data Format

**Input Images:**
- Format: TIFF (.tif)
- Size: 256×256 pixels (configurable)
- Channels: Grayscale (1 channel)
- Values: 0-255 (automatically normalized to 0-1)

**Ground Truth Masks:**
- Format: TIFF (.tif)
- Size: 256×256 pixels (match input size)
- Channels: Grayscale (1 channel)
- Values: 0 (background), 255 (nerve)

**Expected Directory Structure:**
```
ready_data/
├── images/
│   ├── image_001.tif
│   ├── image_002.tif
│   └── ...
└── masks/
    ├── image_001.tif
    ├── image_002.tif
    └── ...
```

## 🛠️ Troubleshooting

### "Model not found" Error
```python
# The code auto-detects backup locations:
predictor = NerveSegmentationPredictor()  # Finds model automatically
```

### Out of Memory (OOM)
Reduce batch size in `config.py`:
```python
BATCH_SIZE = 8  # Reduce from 16
```

### Poor Accuracy
Check:
1. Data quality: Are masks correctly labeled?
2. Image preprocessing: Are images normalized properly?
3. Training: Is loss decreasing? Check `logs/training.log`
4. Hyperparameters: Try lower learning rate or more epochs

Check TensorBoard:
```bash
tensorboard --logdir=logs/
```

## 📦 Dependencies

- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Image processing
- **NumPy**: Numerical computing
- **scikit-learn**: ML utilities (train/val split)
- **Matplotlib**: Visualization
- **Pandas**: Data handling
- **scipy**: Scientific computing

See `requirements.txt` for exact versions.

## 🎓 Model Training History

The model was originally trained on ~5,500 nerve ultrasound images with binary segmentation masks using:
- Dataset: [Ultrasound Nerve Segmentation from Kaggle]
- Training environment: Google Colab (TPU)
- Original notebook: Model_Training.ipynb
- Pre-trained weights: nerve_segmentation_model.h5

This refactored version maintains the architecture while adding:
- Modular code structure
- Professional training pipeline
- Comprehensive evaluation metrics
- Production-ready inference

## 📄 License

This project is provided as-is for educational and research purposes.

## 👤 Author

Refactored and documented for production use.

---

**Last Updated:** 2024
**Status:** Production Ready ✅
