"""
Metrics Module
Comprehensive evaluation metrics for medical image segmentation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
import seaborn as sns


class SegmentationMetrics:
    """Calculate and track segmentation metrics"""
    
    def __init__(self):
        """Initialize metrics tracker"""
        self.metrics_history = []
    
    @staticmethod
    def dice_coefficient(y_true, y_pred, smooth=1e-6):
        """
        Dice Coefficient (F1 Score)
        Range: [0, 1], higher is better
        
        Args:
            y_true: Ground truth mask (binary)
            y_pred: Predicted mask (binary or probabilities)
            smooth: Smoothing constant to avoid division by zero
        
        Returns:
            Dice score
        """
        y_pred = (y_pred > 0.5).astype(np.float32)
        y_true = y_true.astype(np.float32)
        
        intersection = np.sum(y_true * y_pred)
        union = np.sum(y_true) + np.sum(y_pred)
        
        dice = (2 * intersection + smooth) / (union + smooth)
        return dice
    
    @staticmethod
    def jaccard_index(y_true, y_pred, smooth=1e-6):
        """
        Jaccard Index (IoU - Intersection over Union)
        Range: [0, 1], higher is better
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
            smooth: Smoothing constant
        
        Returns:
            IoU score
        """
        y_pred = (y_pred > 0.5).astype(np.float32)
        y_true = y_true.astype(np.float32)
        
        intersection = np.sum(y_true * y_pred)
        union = np.sum(y_true) + np.sum(y_pred) - intersection
        
        iou = (intersection + smooth) / (union + smooth)
        return iou
    
    @staticmethod
    def precision_score(y_true, y_pred, smooth=1e-6):
        """
        Precision: Of predicted positive pixels, how many are actually positive
        Range: [0, 1], higher is better
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
            smooth: Smoothing constant
        
        Returns:
            Precision score
        """
        y_pred = (y_pred > 0.5).astype(np.float32)
        y_true = y_true.astype(np.float32)
        
        true_positives = np.sum(y_true * y_pred)
        predicted_positives = np.sum(y_pred)
        
        precision = (true_positives + smooth) / (predicted_positives + smooth)
        return precision
    
    @staticmethod
    def recall_score(y_true, y_pred, smooth=1e-6):
        """
        Recall (Sensitivity): Of actual positive pixels, how many are detected
        Range: [0, 1], higher is better
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
            smooth: Smoothing constant
        
        Returns:
            Recall score
        """
        y_pred = (y_pred > 0.5).astype(np.float32)
        y_true = y_true.astype(np.float32)
        
        true_positives = np.sum(y_true * y_pred)
        actual_positives = np.sum(y_true)
        
        recall = (true_positives + smooth) / (actual_positives + smooth)
        return recall
    
    @staticmethod
    def f1_score(y_true, y_pred, smooth=1e-6):
        """
        F1 Score: Harmonic mean of precision and recall
        Range: [0, 1], higher is better
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
            smooth: Smoothing constant
        
        Returns:
            F1 score
        """
        precision = SegmentationMetrics.precision_score(y_true, y_pred)
        recall = SegmentationMetrics.recall_score(y_true, y_pred)
        
        f1 = (2 * precision * recall + smooth) / (precision + recall + smooth)
        return f1
    
    @staticmethod
    def specificity_score(y_true, y_pred):
        """
        Specificity: Of actual negative pixels, how many are correctly identified
        Range: [0, 1], higher is better
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
        
        Returns:
            Specificity score
        """
        y_pred = (y_pred > 0.5).astype(np.float32)
        y_true = y_true.astype(np.float32)
        
        true_negatives = np.sum((1 - y_true) * (1 - y_pred))
        actual_negatives = np.sum(1 - y_true)
        
        if actual_negatives == 0:
            return 0.0
        
        specificity = true_negatives / actual_negatives
        return specificity
    
    @staticmethod
    def hausdorff_distance(y_true, y_pred):
        """
        Hausdorff Distance: Maximum distance between boundaries
        Lower is better. Used to measure shape similarity.
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
        
        Returns:
            Hausdorff distance
        """
        from scipy.spatial.distance import directed_hausdorff
        
        y_pred = (y_pred > 0.5).astype(np.uint8)
        y_true = y_true.astype(np.uint8)
        
        # Get coordinates of edge pixels
        true_coords = np.argwhere(y_true > 0)
        pred_coords = np.argwhere(y_pred > 0)
        
        if len(true_coords) == 0 or len(pred_coords) == 0:
            return np.inf
        
        # Calculate Hausdorff distance
        distance = max(
            directed_hausdorff(true_coords, pred_coords)[0],
            directed_hausdorff(pred_coords, true_coords)[0]
        )
        
        return distance
    
    @staticmethod
    def evaluate_all(y_true, y_pred, include_hausdorff=False):
        """
        Calculate all metrics at once
        
        Args:
            y_true: Ground truth mask
            y_pred: Predicted mask
            include_hausdorff: Whether to calculate Hausdorff distance (slow)
        
        Returns:
            Dictionary with all metrics
        """
        metrics = {
            'dice': SegmentationMetrics.dice_coefficient(y_true, y_pred),
            'jaccard': SegmentationMetrics.jaccard_index(y_true, y_pred),
            'precision': SegmentationMetrics.precision_score(y_true, y_pred),
            'recall': SegmentationMetrics.recall_score(y_true, y_pred),
            'f1': SegmentationMetrics.f1_score(y_true, y_pred),
            'specificity': SegmentationMetrics.specificity_score(y_true, y_pred),
        }
        
        if include_hausdorff:
            metrics['hausdorff'] = SegmentationMetrics.hausdorff_distance(y_true, y_pred)
        
        return metrics
    
    @staticmethod
    def batch_evaluate(y_true_list, y_pred_list, include_hausdorff=False):
        """
        Evaluate a batch of predictions
        
        Args:
            y_true_list: List of ground truth masks
            y_pred_list: List of predicted masks
            include_hausdorff: Whether to calculate Hausdorff distance
        
        Returns:
            Dictionary with aggregated metrics (mean, std, per-sample)
        """
        all_metrics = []
        
        for y_true, y_pred in zip(y_true_list, y_pred_list):
            metrics = SegmentationMetrics.evaluate_all(y_true, y_pred, include_hausdorff)
            all_metrics.append(metrics)
        
        # Aggregate metrics
        aggregated = {}
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics]
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_min'] = np.min(values)
            aggregated[f'{key}_max'] = np.max(values)
        
        aggregated['per_sample'] = all_metrics
        aggregated['num_samples'] = len(y_true_list)
        
        return aggregated
    
    @staticmethod
    def plot_metrics_comparison(metrics_dict, title="Segmentation Metrics", save_path=None):
        """
        Plot metrics comparison
        
        Args:
            metrics_dict: Dictionary with metric names and values
            title: Plot title
            save_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        names = list(metrics_dict.keys())
        values = list(metrics_dict.values())
        
        # Filter out non-numeric values
        numeric_metrics = [(n, v) for n, v in zip(names, values) if isinstance(v, (int, float))]
        names, values = zip(*numeric_metrics)
        
        bars = ax.bar(names, values, color='steelblue', alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.4f}', ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Plot saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            y_true: Ground truth mask (flattened or 2D)
            y_pred: Predicted mask (flattened or 2D)
            save_path: Optional path to save figure
        """
        y_pred_binary = (y_pred > 0.5).astype(int)
        y_true_binary = y_true.astype(int)
        
        # Flatten if needed
        y_true_flat = y_true_binary.flatten()
        y_pred_flat = y_pred_binary.flatten()
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true_flat, y_pred_flat)
        
        # Plot
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Background', 'Nerve'],
                    yticklabels=['Background', 'Nerve'])
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Plot saved: {save_path}")
        
        plt.show()


def print_metrics_table(metrics_dict, include_std=True):
    """
    Print metrics in a formatted table
    
    Args:
        metrics_dict: Dictionary with metrics (from batch_evaluate)
        include_std: Whether to include standard deviation
    """
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)
    print(f"Number of Samples: {metrics_dict['num_samples']}\n")
    
    metric_names = [k.replace('_mean', '') for k in metrics_dict.keys() 
                   if k.endswith('_mean')]
    
    header = f"{'Metric':<15} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}"
    print(header)
    print("-" * 70)
    
    for metric in sorted(metric_names):
        mean = metrics_dict.get(f'{metric}_mean', 0)
        std = metrics_dict.get(f'{metric}_std', 0)
        min_val = metrics_dict.get(f'{metric}_min', 0)
        max_val = metrics_dict.get(f'{metric}_max', 0)
        
        if include_std:
            print(f"{metric:<15} {mean:>12.4f} {std:>12.4f} {min_val:>12.4f} {max_val:>12.4f}")
        else:
            print(f"{metric:<15} {mean:>12.4f}")
    
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Example usage
    print("Metrics module loaded successfully")
    
    # Create example masks
    y_true = np.random.randint(0, 2, (256, 256))
    y_pred = np.random.rand(256, 256)
    
    # Calculate all metrics
    metrics = SegmentationMetrics.evaluate_all(y_true, y_pred)
    print("\nExample metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
