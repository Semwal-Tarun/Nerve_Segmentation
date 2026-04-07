"""
Configuration file for Nerve Segmentation Project
Centralized settings to avoid hardcoded values
"""
import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent  # Go up to main project folder
DATA_DIR = PROJECT_ROOT / "ready_data"
TRAIN_IMAGES_DIR = DATA_DIR / "images"
TRAIN_MASKS_DIR = DATA_DIR / "masks"
TEST_DIR = PROJECT_ROOT / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [MODELS_DIR, OUTPUTS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# ============================================================================
# DATA CONFIGURATION
# ============================================================================
IMAGE_SIZE = 256
IMAGE_CHANNELS = 1
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, IMAGE_CHANNELS)

TRAIN_VAL_SPLIT = 0.2
RANDOM_STATE = 42

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
MODEL_NAME = "AttentionUNet"
MODEL_WEIGHTS = MODELS_DIR / "nerve_segmentation_model.h5"
MODEL_WEIGHTS_BACKUP = PROJECT_ROOT / "nerve_segmentation_model.h5"  # Original location

# Model architecture
ENCODER_FILTERS = [64, 128, 256, 512]
DECODER_FILTERS = [512, 256, 128, 64]
BOTTLENECK_FILTERS = 1024

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 30  # Increased for better convergence with Dice loss
OPTIMIZER = "adam"

# Loss function: Dice loss is ideal for segmentation with class imbalance
LOSS_FUNCTION = "dice"  # Primary metric for medical imaging

# Metrics: Dice coefficient is the primary metric for segmentation
METRICS = ["dice_coefficient"]  # Will add custom dice metric

# Class weighting for imbalanced data (many images have no nerves)
CLASS_WEIGHT = {0: 1.0, 1: 10.0}  # Weight positive class more heavily

# Callbacks
EARLY_STOPPING_PATIENCE = 8  # More patience with Dice loss
REDUCE_LR_PATIENCE = 4
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-7

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================
PREDICTION_THRESHOLD = 0.5  # Confidence threshold for nerve detection
MIN_THRESHOLD = 0.1  # Minimum threshold for visualization
SAFETY_BUFFER_DISTANCE = 10  # pixels for safety margin around nerve

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
LOG_LEVEL = "INFO"
SAVE_PLOTS = True
PLOT_FORMAT = "png"

# ============================================================================
# DATA AUGMENTATION - ENABLED for preventing overfitting
# ============================================================================
USE_AUGMENTATION = True  # Enable augmentation to improve generalization
AUGMENTATION_CONFIG = {
    "rotation_range": 15,  # Small rotations (ultrasound varies in orientation)
    "width_shift_range": 0.15,  # Shift to handle different probe positioning
    "height_shift_range": 0.15,
    "horizontal_flip": True,  # Nerve can be on either side
    "vertical_flip": False,  # Keep vertical orientation
    "zoom_range": 0.15,  # Handle different depths
    "elastic_deformation": False,  # Can add later if needed
}

# Dropout and regularization in model will help with generalization
MODEL_DROPOUT_RATE = 0.3
L2_REGULARIZATION = 1e-5

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================
USE_GPU = True
MIXED_PRECISION = False  # Enable for faster training on compatible GPUs

# ============================================================================
# REPRODUCIBILITY
# ============================================================================
SEED = 42


def get_config_summary():
    """Print configuration summary"""
    config_dict = {
        "Image Size": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        "Batch Size": BATCH_SIZE,
        "Learning Rate": LEARNING_RATE,
        "Epochs": EPOCHS,
        "Train/Val Split": f"{(1-TRAIN_VAL_SPLIT)*100:.0f}/{TRAIN_VAL_SPLIT*100:.0f}",
        "Loss Function": LOSS_FUNCTION,
        "Model Weights Path": str(MODEL_WEIGHTS),
    }
    return config_dict


if __name__ == "__main__":
    print("=== Configuration Summary ===")
    for key, value in get_config_summary().items():
        print(f"{key}: {value}")
    print(f"\nTrain Images Dir: {TRAIN_IMAGES_DIR}")
    print(f"Train Masks Dir: {TRAIN_MASKS_DIR}")
