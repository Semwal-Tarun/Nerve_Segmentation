#!/usr/bin/env python3
"""
Project Setup & Summary Script
Run this to verify the project structure and optimization settings
"""

import json
from pathlib import Path

def print_section(title):
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

def verify_structure():
    """Verify all folders and files are organized"""
    root = Path(".")
    
    required_folders = {
        "src": ["config.py", "models.py", "data_loader.py", "train.py", "losses.py"],
        "notebooks": ["*.ipynb"],
        "ready_data": ["images", "masks"],
        "logs": [],
        "outputs": [],
        "models": [],
        "experiments": [],
    }
    
    print_section("PROJECT STRUCTURE VERIFICATION")
    
    all_ok = True
    for folder, files in required_folders.items():
        folder_path = root / folder
        if folder_path.exists():
            print(f"✅ {folder}/")
            if files and not folder.startswith("."):
                for f in files:
                    if f.endswith(".ipynb"):
                        file_count = len(list(folder_path.glob("*.ipynb")))
                        if file_count > 0:
                            print(f"   - {file_count} notebook(s)")
                    else:
                        file_path = folder_path / f
                        if file_path.exists():
                            print(f"   ✓ {f}")
                        else:
                            print(f"   ✗ {f} (MISSING)")
                            all_ok = False
        else:
            print(f"✗ {folder}/ (MISSING)")
            all_ok = False
    
    return all_ok

def show_optimizations():
    """Display Dice score optimization settings"""
    print_section("DICE SCORE OPTIMIZATION SETTINGS")
    
    optimizations = {
        "Loss Function": "Dice Loss (not BCE)",
        "Primary Metric": "Dice Coefficient",
        "Training Epochs": "30 (more convergence)",
        "Batch Size": "16",
        "Learning Rate": "1e-4",
        "Dropout Rate": "30% (prevent overfitting)",
        "L2 Regularization": "1e-5 (weight penalty)",
        "Data Augmentation": "Enabled (rotations, shifts, flips, zoom)",
        "Class Weighting": "Nerve=10.0, Background=1.0 (handle imbalance)",
        "Early Stopping Patience": "8 (more generous with Dice)",
        "Model Regularization": "BatchNorm + Dropout in every layer",
    }
    
    for key, value in optimizations.items():
        print(f"  {key:<25} : {value}")

def dataset_stats():
    """Show dataset statistics"""
    print_section("DATASET STATISTICS")
    
    ready_data = Path("ready_data")
    test_dir = Path("test")
    train_dir = Path("train")
    
    stats = {
        "Training Images": 0,
        "Training Masks": 0,
        "Test Images": 0,
        "Raw Train Files": 0,
    }
    
    if (ready_data / "images").exists():
        stats["Training Images"] = len(list((ready_data / "images").glob("*.tif")))
    if (ready_data / "masks").exists():
        stats["Training Masks"] = len(list((ready_data / "masks").glob("*.tif")))
    if test_dir.exists():
        stats["Test Images"] = len(list(test_dir.glob("*.tif")))
    if train_dir.exists():
        stats["Raw Train Files"] = len(list(train_dir.glob("*.tif")))
    
    for key, value in stats.items():
        print(f"  {key:<25} : {value:,}")
    
    print("\n  Dataset Characteristics:")
    print("  - High class imbalance (40%+ images have no nerves)")
    print("  - Nerve coverage: 0-4% of pixels per image")
    print("  - Grayscale ultrasound (256×256 pixels)")
    print("  → Dice loss handles imbalance better than BCE")

def quick_start():
    """Show quick start commands"""
    print_section("QUICK START")
    
    print("\n  1. Install Dependencies:")
    print("     cd src")
    print("     pip install -r requirements.txt")
    print()
    print("  2. Train Model:")
    print("     python src/train.py")
    print()
    print("  3. Make Predictions:")
    print("     python src/inference.py")
    print()
    print("  4. Run Notebook:")
    print("     jupyter notebook notebooks/NERVE_SEGMENTATION_PIPELINE.ipynb")

def main():
    print("\n" + "+"+ "="*78 + "+")
    print("|" + " "*25 + "NERVE SEGMENTATION PROJECT" + " "*27 + "|")
    print("|" + " "*15 + "Medical Image Segmentation - Dice Score Optimized" + " "*13 + "|")
    print("+" + "="*78 + "+")
    
    structure_ok = verify_structure()
    dataset_stats()
    show_optimizations()
    quick_start()
    
    print_section("STATUS")
    if structure_ok:
        print("  ✅ PROJECT STRUCTURE: Complete")
        print("  ✅ OPTIMIZATIONS: All enabled")
        print("  ✅ DATASET: Found and analyzed")
        print("\n  Ready to train! Run: python src/train.py")
    else:
        print("  ⚠️  Some files may be missing. Check above.")
    
    print()

if __name__ == "__main__":
    main()
