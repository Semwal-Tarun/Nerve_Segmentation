"""
Plotting utilities for training visualization
"""
from pathlib import Path
import matplotlib.pyplot as plt


def plot_training_history(history, output_dir=None):
    """
    Plot training history (loss and metrics)
    
    Args:
        history: Keras history object from model.fit()
        output_dir: Directory to save plots
    """
    history_dict = history.history
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Loss
    axes[0, 0].plot(history_dict['loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history_dict['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    if 'accuracy' in history_dict:
        axes[0, 1].plot(history_dict['accuracy'], label='Train Accuracy', linewidth=2)
        axes[0, 1].plot(history_dict['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[0, 1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Precision
    if 'precision' in history_dict:
        axes[1, 0].plot(history_dict['precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(history_dict['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].set_title('Model Precision', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Recall
    if 'recall' in history_dict:
        axes[1, 1].plot(history_dict['recall'], label='Train Recall', linewidth=2)
        axes[1, 1].plot(history_dict['val_recall'], label='Val Recall', linewidth=2)
        axes[1, 1].set_title('Model Recall', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save if output_dir provided
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / "training_history.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved: {save_path}")
    
    plt.show()


def plot_sample_predictions(images, masks, predictions, num_samples=3, save_path=None):
    """
    Plot sample predictions vs ground truth
    
    Args:
        images: List of input images
        masks: List of ground truth masks
        predictions: List of predicted masks
        num_samples: Number of samples to display
        save_path: Path to save figure
    """
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        # Original image
        axes[idx, 0].imshow(images[idx], cmap='gray')
        axes[idx, 0].set_title(f"Image {idx+1}")
        axes[idx, 0].axis('off')
        
        # Ground truth
        axes[idx, 1].imshow(masks[idx], cmap='gray')
        axes[idx, 1].set_title(f"Ground Truth {idx+1}")
        axes[idx, 1].axis('off')
        
        # Prediction
        axes[idx, 2].imshow(predictions[idx], cmap='gray')
        axes[idx, 2].set_title(f"Prediction {idx+1}")
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved: {save_path}")
    
    plt.show()

