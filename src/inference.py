"""
Inference and Prediction Module
Handles model inference, visualization, and result generation
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tensorflow as tf

from .config import (
    PREDICTION_THRESHOLD, MIN_THRESHOLD, SAFETY_BUFFER_DISTANCE,
    IMAGE_SIZE, MODEL_WEIGHTS, MODEL_WEIGHTS_BACKUP, OUTPUTS_DIR
)
from .data_loader import DataLoader


class NerveSegmentationPredictor:
    """Handles inference and predictions for nerve segmentation"""
    
    def __init__(self, model_path=None):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to model weights file
        """
        self.model_path = model_path or MODEL_WEIGHTS
        
        # Check if model exists at primary location, otherwise use backup
        if not Path(self.model_path).exists() and Path(MODEL_WEIGHTS_BACKUP).exists():
            self.model_path = MODEL_WEIGHTS_BACKUP
            print(f"⚠️  Using backup model: {self.model_path}")
        
        self.model = self._load_model()
        print(f"✅ Model loaded from: {self.model_path}")
    
    def _load_model(self):
        """Load trained model"""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found at: {self.model_path}")
        
        model = tf.keras.models.load_model(self.model_path)
        return model
    
    @staticmethod
    def preprocess_image(image):
        """
        Preprocess image for inference
        
        Args:
            image: Input image as numpy array or file path
        
        Returns:
            Preprocessed image with batch dimension
        """
        if isinstance(image, str) or isinstance(image, Path):
            image = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to load image: {image}")
        
        # Resize
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        # Add channel and batch dimensions: (H, W) -> (1, H, W, 1)
        image = np.expand_dims(image, axis=(0, -1))
        
        return image
    
    def predict(self, image, threshold=PREDICTION_THRESHOLD, return_confidence=False):
        """
        Predict nerve segmentation mask
        
        Args:
            image: Input image (path, numpy array, or tensor)
            threshold: Confidence threshold for binary mask
            return_confidence: Return raw confidence scores
        
        Returns:
            Binary mask (uint8) or tuple of (binary_mask, confidence_map)
        """
        # Preprocess image
        if not isinstance(image, np.ndarray) or image.ndim == 2:
            processed_image = self.preprocess_image(image)
        else:
            processed_image = image
        
        # Get predictions
        confidence_map = self.model.predict(processed_image, verbose=0)[0].squeeze()
        
        # Binary mask
        binary_mask = (confidence_map > threshold).astype(np.uint8) * 255
        
        if return_confidence:
            return binary_mask, confidence_map
        return binary_mask
    
    def get_confidence_map(self, image):
        """
        Get raw confidence scores (heatmap)
        
        Args:
            image: Input image
        
        Returns:
            Confidence map (values between 0 and 1)
        """
        processed_image = self.preprocess_image(image)
        confidence_map = self.model.predict(processed_image, verbose=0)[0].squeeze()
        return confidence_map
    
    def add_safety_buffer(self, mask, buffer_distance=SAFETY_BUFFER_DISTANCE):
        """
        Add safety buffer around detected nerve (dilate boundaries)
        
        Args:
            mask: Binary mask from prediction
            buffer_distance: Distance in pixels for safety margin
        
        Returns:
            Mask with safety buffer applied
        """
        # Distance transform
        dist_map = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_5x5)
        
        # Create safety zone: pixels within buffer_distance but outside nerve
        safety_zone = np.logical_and(
            dist_map > 0,
            dist_map <= buffer_distance
        ).astype(np.uint8) * 127  # Gray (medium confidence)
        
        # Combine nerve (255) + safety zone (127)
        result = np.maximum(mask, safety_zone)
        
        return result.astype(np.uint8)
    
    def visualize_prediction(self, image, mask=None, confidence=None, 
                            title="Nerve Segmentation Result", save_path=None):
        """
        Visualize image, prediction, and (optionally) confidence map
        
        Args:
            image: Original input image
            mask: Binary prediction mask
            confidence: Confidence/heatmap
            title: Plot title
            save_path: Path to save figure (optional)
        """
        # Load original image if path was provided
        if isinstance(image, str) or isinstance(image, Path):
            original_image = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        else:
            original_image = image
        
        # Get predictions if not provided
        if mask is None:
            mask, confidence = self.predict(image, return_confidence=True)
        
        # Handle different image dimensions
        if original_image is not None and original_image.shape != (IMAGE_SIZE, IMAGE_SIZE):
            original_image = cv2.resize(
                original_image, 
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR
            )
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title("Original Ultrasound")
        axes[0].axis('off')
        
        # Prediction mask
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title("Predicted Nerve Mask")
        axes[1].axis('off')
        
        # Confidence map
        if confidence is not None:
            im = axes[2].imshow(confidence, cmap='hot')
            axes[2].set_title("Confidence Heatmap")
            axes[2].axis('off')
            plt.colorbar(im, ax=axes[2], label='Confidence')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Figure saved: {save_path}")
        
        plt.show()
    
    def batch_predict(self, image_paths, save_results=False, output_dir=None):
        """
        Batch predict multiple images
        
        Args:
            image_paths: List of image file paths
            save_results: Whether to save results
            output_dir: Directory to save results
        
        Returns:
            Dictionary with predictions
        """
        results = {
            'images': [],
            'masks': [],
            'confidences': []
        }
        
        for idx, image_path in enumerate(image_paths):
            try:
                print(f"Processing {idx+1}/{len(image_paths)}: {Path(image_path).name}")
                
                # Predict
                mask, confidence = self.predict(image_path, return_confidence=True)
                
                # Store results
                results['images'].append(str(image_path))
                results['masks'].append(mask)
                results['confidences'].append(confidence)
                
                # Save if requested
                if save_results and output_dir:
                    output_dir = Path(output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Save mask
                    mask_name = f"{Path(image_path).stem}_mask.png"
                    cv2.imwrite(str(output_dir / mask_name), mask)
                    
            except Exception as e:
                print(f"⚠️  Error processing {image_path}: {e}")
                continue
        
        print(f"\n✅ Batch prediction completed: {len(results['images'])} images processed")
        return results


def create_submission_file(predictor, test_image_paths, output_file):
    """
    Create submission file with predictions
    
    Args:
        predictor: NerveSegmentationPredictor instance
        test_image_paths: List of test image paths
        output_file: Path to save submission CSV
    """
    import pandas as pd
    
    print(f"\n📝 Creating submission file...")
    
    rows = []
    for image_path in test_image_paths:
        # Get predictions
        mask = predictor.predict(image_path)
        
        # Encode mask (RLE or base64)
        # For now, just save mask info
        image_name = Path(image_path).stem
        rows.append({
            'image': image_name,
            'mask_shape': mask.shape,
            'nerve_pixels': (mask > 0).sum()
        })
    
    # Save to CSV
    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    print(f"✅ Submission file saved: {output_file}")


if __name__ == "__main__":
    # Example usage
    print("=" * 80)
    print("NERVE SEGMENTATION INFERENCE")
    print("=" * 80)
    
    try:
        # Initialize predictor
        predictor = NerveSegmentationPredictor()
        
        # Get a sample image from data loader
        data_loader = DataLoader()
        val_images, val_masks = data_loader.get_val_data()
        
        if len(val_images) > 0:
            # Predict first validation image
            sample_image = val_images[0]
            print(f"\nTesting inference on: {Path(sample_image).name}")
            
            # Predict
            mask, confidence = predictor.predict(sample_image, return_confidence=True)
            
            print(f"✅ Prediction successful!")
            print(f"  Mask shape: {mask.shape}")
            print(f"  Confidence range: [{confidence.min():.3f}, {confidence.max():.3f}]")
            print(f"  Nerve pixels detected: {(mask > 0).sum()}")
            
            # Visualize
            predictor.visualize_prediction(sample_image, mask, confidence)
        
    except Exception as e:
        print(f"❌ Error: {e}")
