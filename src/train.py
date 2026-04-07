"""
Training Script for Nerve Segmentation Model
Optimized for high Dice score with proper generalization
"""
import os
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, optimizers
from tensorflow.keras.metrics import Precision, Recall, AUC

from .config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, LOSS_FUNCTION, METRICS,
    MODEL_WEIGHTS, LOGS_DIR, OUTPUTS_DIR,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR, MIN_LR,
    INPUT_SHAPE, SEED, CLASS_WEIGHT
)
from .models import build_attention_unet
from .data_loader import create_data_loader
from .losses import dice_loss, dice_coefficient
from .utils import plot_training_history


def setup_callbacks(log_dir):
    """
    Setup training callbacks
    
    Args:
        log_dir: Directory for tensorboard logs
    
    Returns:
        List of callbacks
    """
    callback_list = [
        # Save best model
        callbacks.ModelCheckpoint(
            str(MODEL_WEIGHTS),
            monitor='val_loss',
            verbose=1,
            save_best_only=True,
            mode='min',
            save_freq='epoch'
        ),
        
        # Early stopping to prevent overfitting
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            verbose=1,
            restore_best_weights=True
        ),
        
        # Reduce learning rate on plateau
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LR,
            verbose=1
        ),
        
        # TensorBoard logging
        callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        ),
        
        # CSV logging
        callbacks.CSVLogger(
            str(LOGS_DIR / "training_log.csv"),
            separator=',',
            append=True
        ),
    ]
    
    return callback_list


def compile_model(model):
    """
    Compile model with Dice loss (optimized for segmentation)
    
    Args:
        model: Keras model instance
    
    Returns:
        Compiled model
    """
    # Optimizer with learning rate scheduling
    optimizer = optimizers.Adam(learning_rate=LEARNING_RATE, clipvalue=1.0)
    
    # Metrics - Dice coefficient is primary for medical imaging
    metrics_list = [
        dice_coefficient,  # Custom Dice metric
        Precision(name='precision'),
        Recall(name='recall'),
    ]
    
    # Compile with Dice loss (better than BCE for segmentation with imbalance)
    model.compile(
        optimizer=optimizer,
        loss=dice_loss,  # Dice loss instead of BCE
        metrics=metrics_list
    )
    
    return model


def train_model(model, data_loader, epochs=EPOCHS):
    """
    Train the model
    
    Args:
        model: Keras model instance
        data_loader: DataLoader instance
        epochs: Number of training epochs
    
    Returns:
        Training history
    """
    print("\n" + "="*80)
    print("STARTING MODEL TRAINING")
    print("="*80)
    
    # Get data generators
    train_gen = data_loader.train_generator(batch_size=BATCH_SIZE)
    val_gen = data_loader.val_generator(batch_size=BATCH_SIZE)
    
    # Calculate steps
    steps_per_epoch = data_loader.get_steps_per_epoch(BATCH_SIZE)
    validation_steps = data_loader.get_val_steps(BATCH_SIZE)
    
    print(f"\n📊 Training Configuration:")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs: {epochs}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Steps per Epoch: {steps_per_epoch}")
    print(f"  Validation Steps: {validation_steps}")
    print(f"  Loss Function: {LOSS_FUNCTION}\n")
    
    # Setup callbacks
    log_dir = LOGS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    callback_list = setup_callbacks(log_dir)
    
    # Train
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=epochs,
        callbacks=callback_list,
        verbose=1
    )
    
    return history


def save_training_info(model, history, data_loader):
    """
    Save training information and metrics
    
    Args:
        model: Trained keras model
        history: Training history object
        data_loader: DataLoader instance
    """
    print("\n" + "="*80)
    print("SAVING TRAINING ARTIFACTS")
    print("="*80)
    
    # Save model architecture
    architecture_file = OUTPUTS_DIR / "model_architecture.json"
    with open(architecture_file, 'w') as f:
        f.write(model.to_json())
    print(f"✅ Model architecture saved: {architecture_file}")
    
    # Save training config
    config_file = OUTPUTS_DIR / "training_config.json"
    config_dict = {
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "loss_function": LOSS_FUNCTION,
        "metrics": METRICS,
        "data_split": {"train": 1 - data_loader.val_split, "val": data_loader.val_split},
        "total_samples": len(data_loader.train_images) + len(data_loader.val_images),
    }
    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=4)
    print(f"✅ Training config saved: {config_file}")
    
    # Save training history
    history_file = OUTPUTS_DIR / "training_history.json"
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(history_file, 'w') as f:
        json.dump(history_dict, f, indent=4)
    print(f"✅ Training history saved: {history_file}")
    
    # Generate plots
    print("\n📊 Generating training plots...")
    plot_training_history(history, OUTPUTS_DIR)


def main():
    """Main training pipeline"""
    
    print("\n" + "="*80)
    print("NERVE SEGMENTATION MODEL TRAINING PIPELINE")
    print("="*80)
    
    # Set random seed for reproducibility
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    
    try:
        # 1. Create data loader
        print("\n[LOADING] Loading data...")
        data_loader = create_data_loader()
        print("\n Data Summary:")
        for key, value in data_loader.get_data_summary().items():
            print(f"   {key}: {value}")
        
        # 2. Build model
        print("\n[BUILDING] Building model...")
        model = build_attention_unet(INPUT_SHAPE)
        model = compile_model(model)
        print("[OK] Model built and compiled successfully!")
        
        # 3. Train model
        history = train_model(model, data_loader, epochs=EPOCHS)
        
        # 4. Save artifacts
        save_training_info(model, history, data_loader)
        
        print("\n" + "="*80)
        print("[OK] TRAINING COMPLETED SUCCESSFULLY")
        print("="*80)
        
        # Print final metrics
        print(f"\n[RESULTS] Final Metrics:")
        print(f"  Final Train Loss: {history.history['loss'][-1]:.4f}")
        print(f"  Final Val Loss: {history.history['val_loss'][-1]:.4f}")
        print(f"  Best Val Loss: {min(history.history['val_loss']):.4f}")
        print(f"  Model saved to: {MODEL_WEIGHTS}\n")
        
    except Exception as e:
        print(f"\n[ERROR] Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
