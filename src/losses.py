"""
Custom loss functions optimized for medical image segmentation
Specifically designed for high Dice score with class imbalance
"""
import tensorflow as tf
from tensorflow import keras


def dice_coefficient(y_true, y_pred, smooth=1.0):
    """
    Dice coefficient (F1 score) - metric
    
    Args:
        y_true: Ground truth mask
        y_pred: Predicted mask
        smooth: Smoothing constant to avoid division by zero
    
    Returns:
        Dice coefficient (0-1)
    """
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice


def dice_loss(y_true, y_pred, smooth=1.0):
    """
    Dice loss - for training
    Primary loss function for medical image segmentation
    
    Advantages:
    - Directly optimizes for Dice coefficient
    - Handles class imbalance well
    - More suitable for segmentation than BCE
    
    Args:
        y_true: Ground truth mask (0-1)
        y_pred: Predicted mask probabilities (0-1)
        smooth: Smoothing constant
    
    Returns:
        Dice loss (0-2)
    """
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice  # Loss = 1 - Dice (want to minimize)


def focal_tversky_loss(y_true, y_pred, alpha=0.5, beta=0.5, gamma=2.0, smooth=1.0):
    """
    Focal Tversky Loss - combines Tversky index with focal loss
    Good for handling class imbalance and false negatives
    
    Args:
        y_true: Ground truth
        y_pred: Predictions
        alpha: Weight of false positives
        beta: Weight of false negatives
        gamma: Focal parameter (higher = focus more on hard examples)
        smooth: Smoothing constant
    
    Returns:
        Loss value
    """
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    
    # True positives, false positives, false negatives
    true_pos = tf.reduce_sum(y_true * y_pred)
    false_pos = tf.reduce_sum((1.0 - y_true) * y_pred)
    false_neg = tf.reduce_sum(y_true * (1.0 - y_pred))
    
    # Tversky index
    tversky = (true_pos + smooth) / (true_pos + alpha * false_pos + beta * false_neg + smooth)
    
    # Focal Tversky loss
    return tf.pow(1.0 - tversky, gamma)


def weighted_bce_dice_loss(y_true, y_pred, bce_weight=0.25):
    """
    Combined weighted Binary Crossentropy + Dice Loss
    Uses both losses for better convergence
    
    Args:
        y_true: Ground truth
        y_pred: Predictions
        bce_weight: Weight of BCE (0-1), rest goes to Dice
    
    Returns:
        Combined loss
    """
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    
    return bce_weight * bce + (1.0 - bce_weight) * dice


class DiceCallback(keras.callbacks.Callback):
    """
    Custom callback to monitor Dice coefficient during training
    """
    def __init__(self, validation_data, verbose=1):
        super().__init__()
        self.validation_data = validation_data
        self.verbose = verbose
        self.best_dice = 0.0
    
    def on_epoch_end(self, epoch, logs=None):
        """Calculate Dice at end of each epoch"""
        val_losses = []
        val_dices = []
        
        for val_images, val_masks in self.validation_data:
            predictions = self.model.predict(val_images, verbose=0)
            
            for pred, mask in zip(predictions, val_masks):
                dice = dice_coefficient(mask, pred).numpy()
                val_dices.append(dice)
        
        mean_dice = tf.reduce_mean(val_dices).numpy()
        
        if self.verbose:
            print(f"  Epoch {epoch+1} - Val Dice: {mean_dice:.4f}")
        
        if logs is not None:
            logs['val_dice'] = mean_dice


if __name__ == "__main__":
    print("Loss functions loaded successfully")
