"""
NERVE SEGMENTATION - GOOGLE COLAB TRAINING SCRIPT
Just copy this to a Google Colab cell and run!
It will train your model in 4-6 hours (way faster than laptop)
"""

# ============================================================================
# STEP 1: SETUP & MOUNT GOOGLE DRIVE
# ============================================================================

from google.colab import drive
drive.mount('/content/drive')
print("✓ Google Drive mounted")

# ============================================================================
# STEP 2: INSTALL DEPENDENCIES
# ============================================================================

import subprocess
subprocess.run(['pip', 'install', '-q', 'tensorflow>=2.15.0', 'opencv-python', 'scikit-learn', 'pandas', 'matplotlib'], check=True)
print("✓ Dependencies installed")

# ============================================================================
# STEP 3: IMPORT LIBRARIES
# ============================================================================

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path

print("TensorFlow version:", tf.__version__)

# ============================================================================
# STEP 4: SETUP PATHS (Edit the path to your ready_data folder)
# ============================================================================

# IMPORTANT: Update this path to where your ready_data.zip is extracted in Drive
# Example: /content/drive/MyDrive/Nerve_Segmentation_Project/ready_data
DATA_DIR = "/content/drive/MyDrive/Nerve_Segmentation_Project/ready_data"  # CHANGE THIS!

TRAIN_IMAGES_DIR = f"{DATA_DIR}/images"
TRAIN_MASKS_DIR = f"{DATA_DIR}/masks"
OUTPUT_DIR = "/content/drive/MyDrive/trained_model"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Looking for data in: {DATA_DIR}")
print(f"Images exist: {os.path.exists(TRAIN_IMAGES_DIR)}")
print(f"Masks exist: {os.path.exists(TRAIN_MASKS_DIR)}")

# ============================================================================
# STEP 5: LOAD & PREPARE DATA
# ============================================================================

from glob import glob

all_images = sorted(glob(os.path.join(TRAIN_IMAGES_DIR, "*.tif")))
all_masks = sorted(glob(os.path.join(TRAIN_MASKS_DIR, "*.tif")))

print(f"Found {len(all_images)} images and {len(all_masks)} masks")

# Split: 80% train, 20% validation
train_x, val_x, train_y, val_y = train_test_split(
    all_images, all_masks, test_size=0.2, random_state=42
)

print(f"Training on: {len(train_x)} images")
print(f"Validating on: {len(val_x)} images")

# ============================================================================
# STEP 6: DATA GENERATOR WITH AUGMENTATION
# ============================================================================

def augment_image(image):
    """Random augmentation for training"""
    # Random rotation
    image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    # Random flip
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    return image

def create_dataset(image_paths, mask_paths, batch_size=16, augment=True):
    """Create tf.data pipeline"""
    def load_image(img_path, mask_path):
        # Load image
        img = tf.io.read_file(img_path)
        img = tf.image.decode_tiff(img, channels=1)
        img = tf.cast(img, tf.float32) / 255.0
        
        # Load mask
        mask = tf.io.read_file(mask_path)
        mask = tf.image.decode_tiff(mask, channels=1)
        mask = tf.cast(mask, tf.float32) / 255.0
        
        # Augmentation
        if augment:
            img = augment_image(img)
            mask = augment_image(mask)
        
        return img, mask
    
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset

train_dataset = create_dataset(train_x, train_y, batch_size=16, augment=True)
val_dataset = create_dataset(val_x, val_y, batch_size=16, augment=False)

print("✓ Data pipeline created")

# ============================================================================
# STEP 7: DEFINE LOSS & METRICS
# ============================================================================

def dice_coefficient(y_true, y_pred, smooth=1.0):
    """Dice coefficient metric"""
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice

def dice_loss(y_true, y_pred, smooth=1.0):
    """Dice loss function"""
    return 1.0 - dice_coefficient(y_true, y_pred, smooth)

print("✓ Loss functions defined")

# ============================================================================
# STEP 8: BUILD ATTENTION U-NET MODEL
# ============================================================================

def attention_gate(g, s, inter_shape):
    """Attention Gate Module"""
    theta_x = layers.Conv2D(inter_shape, (1, 1), strides=(1, 1), padding='same')(s)
    phi_g = layers.Conv2D(inter_shape, (1, 1), strides=(1, 1), padding='same')(g)
    f = layers.Activation('relu')(layers.add([theta_x, phi_g]))
    psi = layers.Conv2D(1, (1, 1), padding='same')(f)
    psi = layers.Activation('sigmoid')(psi)
    return layers.multiply([s, psi])

def conv_block(x, num_filters, block_name):
    """Convolutional block with regularization"""
    x = layers.Conv2D(num_filters, 3, padding="same", name=f"{block_name}_conv1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Conv2D(num_filters, 3, padding="same", name=f"{block_name}_conv2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    
    return x

def encoder_block(x, num_filters, block_name):
    """Encoder block"""
    skip = conv_block(x, num_filters, block_name)
    pool = layers.MaxPool2D((2, 2))(skip)
    return skip, pool

def decoder_block(x, s, num_filters, block_name):
    """Decoder block with attention"""
    x = layers.UpSampling2D((2, 2))(x)
    s = attention_gate(x, s, num_filters)
    x = layers.Concatenate()([x, s])
    x = conv_block(x, num_filters, block_name)
    return x

def build_attention_unet():
    """Build Attention U-Net"""
    inputs = layers.Input((256, 256, 1))
    
    # Encoder
    s1, p1 = encoder_block(inputs, 64, "encoder_1")
    s2, p2 = encoder_block(p1, 128, "encoder_2")
    s3, p3 = encoder_block(p2, 256, "encoder_3")
    s4, p4 = encoder_block(p3, 512, "encoder_4")
    
    # Bridge
    b1 = conv_block(p4, 1024, "bridge")
    
    # Decoder
    d1 = decoder_block(b1, s4, 512, "decoder_1")
    d2 = decoder_block(d1, s3, 256, "decoder_2")
    d3 = decoder_block(d2, s2, 128, "decoder_3")
    d4 = decoder_block(d3, s1, 64, "decoder_4")
    
    # Output
    outputs = layers.Conv2D(1, 1, padding="same", activation="sigmoid")(d4)
    
    model = models.Model(inputs, outputs, name="Attention_UNet")
    return model

model = build_attention_unet()
print("✓ Model built")
print(model.summary())

# ============================================================================
# STEP 9: COMPILE MODEL
# ============================================================================

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4, clipvalue=1.0),
    loss=dice_loss,
    metrics=[dice_coefficient]
)
print("✓ Model compiled with Dice loss")

# ============================================================================
# STEP 10: SETUP CALLBACKS
# ============================================================================

checkpoint = callbacks.ModelCheckpoint(
    f'{OUTPUT_DIR}/best_model.h5',
    monitor='val_loss',
    save_best_only=True,
    mode='min'
)

early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7
)

print("✓ Callbacks configured")

# ============================================================================
# STEP 11: TRAIN MODEL
# ============================================================================

print("\n" + "="*80)
print("STARTING TRAINING ON GOOGLE COLAB")
print("="*80)

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=30,
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

print("\n" + "="*80)
print("TRAINING COMPLETED!")
print("="*80)

# ============================================================================
# STEP 12: SAVE MODEL & HISTORY
# ============================================================================

# Save final model
model.save(f'{OUTPUT_DIR}/nerve_segmentation_model.h5')
print(f"✓ Model saved to: {OUTPUT_DIR}/nerve_segmentation_model.h5")

# Save training history
import json
history_dict = {
    'loss': [float(x) for x in history.history['loss']],
    'val_loss': [float(x) for x in history.history['val_loss']],
    'dice_coefficient': [float(x) for x in history.history['dice_coefficient']],
    'val_dice_coefficient': [float(x) for x in history.history['val_dice_coefficient']]
}

with open(f'{OUTPUT_DIR}/training_history.json', 'w') as f:
    json.dump(history_dict, f)
print(f"✓ History saved to: {OUTPUT_DIR}/training_history.json")

# ============================================================================
# STEP 13: PLOT RESULTS
# ============================================================================

plt.figure(figsize=(15, 5))

# Loss
plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid()

# Dice Coefficient
plt.subplot(1, 3, 2)
plt.plot(history.history['dice_coefficient'], label='Train Dice')
plt.plot(history.history['val_dice_coefficient'], label='Val Dice')
plt.title('Dice Coefficient Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Dice Score')
plt.legend()
plt.grid()

# Learning Rate (approximate)
plt.subplot(1, 3, 3)
plt.plot(history.history['loss'], label='Training Loss Trend')
plt.title('Training Convergence')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/training_graphs.png', dpi=150, bbox_inches='tight')
print(f"✓ Graphs saved to: {OUTPUT_DIR}/training_graphs.png")
plt.show()

print("\n" + "="*80)
print("ALL DONE! CHECK YOUR GOOGLE DRIVE FOR THE TRAINED MODEL")
print("="*80)
print(f"\nDownload these files from: {OUTPUT_DIR}")
print("  1. best_model.h5 (trained model)")
print("  2. nerve_segmentation_model.h5 (final model)")
print("  3. training_history.json (metrics)")
print("  4. training_graphs.png (visualization)")
