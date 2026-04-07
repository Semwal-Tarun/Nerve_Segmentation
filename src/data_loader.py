"""
Data Loading and Preprocessing Module
Handles image/mask loading, normalization, and batch generation
"""
import os
import cv2
import numpy as np
from glob import glob
from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from .config import (
    TRAIN_IMAGES_DIR, TRAIN_MASKS_DIR,
    IMAGE_SIZE, TRAIN_VAL_SPLIT, RANDOM_STATE,
    BATCH_SIZE, USE_AUGMENTATION
)


class DataLoader:
    """
    Handles data loading, preprocessing, and batch generation
    """
    
    def __init__(self, 
                 images_dir=TRAIN_IMAGES_DIR,
                 masks_dir=TRAIN_MASKS_DIR,
                 image_size=IMAGE_SIZE,
                 val_split=TRAIN_VAL_SPLIT,
                 random_state=RANDOM_STATE):
        """
        Initialize DataLoader
        
        Args:
            images_dir: Path to images directory
            masks_dir: Path to masks directory
            image_size: Target image size (will be resized to this)
            val_split: Validation split ratio (0.2 = 20%)
            random_state: Random seed for reproducibility
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.val_split = val_split
        self.random_state = random_state
        
        # Lists to store file paths
        self.train_images = []
        self.train_masks = []
        self.val_images = []
        self.val_masks = []
        
        self._validate_directories()
        self._load_file_paths()
    
    def _validate_directories(self):
        """Validate that directories exist"""
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")
    
    def _load_file_paths(self):
        """Load and match image/mask file paths"""
        # Get all image files
        image_files = sorted(glob(str(self.images_dir / "*.tif")))
        mask_files = sorted(glob(str(self.masks_dir / "*.tif")))
        
        if len(image_files) == 0:
            raise FileNotFoundError(f"No .tif files found in {self.images_dir}")
        if len(mask_files) == 0:
            raise FileNotFoundError(f"No .tif files found in {self.masks_dir}")
        
        if len(image_files) != len(mask_files):
            print(f"⚠️  Warning: Image count ({len(image_files)}) != Mask count ({len(mask_files)})")
        
        print(f"✅ Loaded {len(image_files)} images and {len(mask_files)} masks")
        
        # Split into train and validation
        train_images, val_images, train_masks, val_masks = train_test_split(
            image_files,
            mask_files,
            test_size=self.val_split,
            random_state=self.random_state
        )
        
        self.train_images = train_images
        self.train_masks = train_masks
        self.val_images = val_images
        self.val_masks = val_masks
        
        print(f"📊 Train: {len(self.train_images)} | Val: {len(self.val_images)}")
    
    @staticmethod
    def load_and_preprocess_image(image_path):
        """
        Load and preprocess image
        
        Args:
            image_path: Path to image file
        
        Returns:
            Preprocessed image as numpy array (normalized to [0, 1])
        """
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Resize to target size
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add channel dimension: (H, W) -> (H, W, 1)
        image = np.expand_dims(image, axis=-1)
        
        return image
    
    @staticmethod
    def load_and_preprocess_mask(mask_path):
        """
        Load and preprocess mask
        
        Args:
            mask_path: Path to mask file
        
        Returns:
            Preprocessed mask as numpy array (normalized to [0, 1])
        """
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask: {mask_path}")
        
        # Resize to target size
        mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
        
        # Normalize to [0, 1]
        mask = mask.astype(np.float32) / 255.0
        
        # Add channel dimension: (H, W) -> (H, W, 1)
        mask = np.expand_dims(mask, axis=-1)
        
        return mask
    
    def get_train_data(self):
        """Return train image and mask paths"""
        return self.train_images, self.train_masks
    
    def get_val_data(self):
        """Return validation image and mask paths"""
        return self.val_images, self.val_masks
    
    def train_generator(self, batch_size=BATCH_SIZE, shuffle=True):
        """
        Generator for training data
        
        Args:
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle data
        
        Yields:
            Tuple of (batch_images, batch_masks)
        """
        indices = np.arange(len(self.train_images))
        
        while True:
            if shuffle:
                np.random.shuffle(indices)
            
            for start_idx in range(0, len(indices), batch_size):
                batch_indices = indices[start_idx:start_idx + batch_size]
                
                batch_images = []
                batch_masks = []
                
                for idx in batch_indices:
                    try:
                        image = self.load_and_preprocess_image(self.train_images[idx])
                        mask = self.load_and_preprocess_mask(self.train_masks[idx])
                        
                        batch_images.append(image)
                        batch_masks.append(mask)
                    except Exception as e:
                        print(f"⚠️  Error loading sample {idx}: {e}")
                        continue
                
                if len(batch_images) > 0:
                    yield np.array(batch_images), np.array(batch_masks)
    
    def val_generator(self, batch_size=BATCH_SIZE, shuffle=False):
        """
        Generator for validation data
        
        Args:
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle data
        
        Yields:
            Tuple of (batch_images, batch_masks)
        """
        indices = np.arange(len(self.val_images))
        
        while True:
            if shuffle:
                np.random.shuffle(indices)
            
            for start_idx in range(0, len(indices), batch_size):
                batch_indices = indices[start_idx:start_idx + batch_size]
                
                batch_images = []
                batch_masks = []
                
                for idx in batch_indices:
                    try:
                        image = self.load_and_preprocess_image(self.val_images[idx])
                        mask = self.load_and_preprocess_mask(self.val_masks[idx])
                        
                        batch_images.append(image)
                        batch_masks.append(mask)
                    except Exception as e:
                        print(f"⚠️  Error loading sample {idx}: {e}")
                        continue
                
                if len(batch_images) > 0:
                    yield np.array(batch_images), np.array(batch_masks)
    
    def get_steps_per_epoch(self, batch_size=BATCH_SIZE):
        """Get steps per epoch for train data"""
        return len(self.train_images) // batch_size
    
    def get_val_steps(self, batch_size=BATCH_SIZE):
        """Get validation steps"""
        return len(self.val_images) // batch_size
    
    def get_data_summary(self):
        """Get summary statistics"""
        return {
            "total_train_samples": len(self.train_images),
            "total_val_samples": len(self.val_images),
            "train_val_ratio": f"{(1-self.val_split)*100:.0f}:{self.val_split*100:.0f}",
            "image_size": self.image_size,
        }


def create_data_loader(images_dir=None, masks_dir=None):
    """
    Factory function to create DataLoader instance
    
    Args:
        images_dir: Path to images (default: from config)
        masks_dir: Path to masks (default: from config)
    
    Returns:
        DataLoader instance
    """
    images_dir = images_dir or TRAIN_IMAGES_DIR
    masks_dir = masks_dir or TRAIN_MASKS_DIR
    
    return DataLoader(images_dir, masks_dir)


if __name__ == "__main__":
    # Test data loader
    print("=" * 80)
    print("Testing DataLoader")
    print("=" * 80)
    
    loader = create_data_loader()
    
    print("\n📊 Data Summary:")
    for key, value in loader.get_data_summary().items():
        print(f"  {key}: {value}")
    
    # Test single batch loading
    print("\n✅ Testing batch generation...")
    train_gen = loader.train_generator(batch_size=2)
    images, masks = next(train_gen)
    print(f"  Batch Images Shape: {images.shape}")
    print(f"  Batch Masks Shape: {masks.shape}")
    print(f"  Image Range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Mask Range: [{masks.min():.3f}, {masks.max():.3f}]")
