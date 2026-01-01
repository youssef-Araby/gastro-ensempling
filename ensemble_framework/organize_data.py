"""
Data Organization Script for GastroVision Dataset
=================================================
Organizes the raw GastroVision images into train/val/test folders
based on the Split CSVs from the original paper.
"""

import os
import shutil
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def organize_gastrovision_data(
    raw_data_dir: str,
    split_dir: str,
    output_dir: str,
    copy_files: bool = True  # Set to False to move instead of copy
):
    """
    Organize GastroVision data into train/val/test folders.
    
    Args:
        raw_data_dir: Directory containing raw images organized by class
        split_dir: Directory containing train.csv, validate.csv, test.csv
        output_dir: Output directory for organized data
        copy_files: If True, copy files; if False, move files
    """
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    # Load split CSVs
    train_df = pd.read_csv(os.path.join(split_dir, 'train.csv'))
    val_df = pd.read_csv(os.path.join(split_dir, 'validate.csv'))
    test_df = pd.read_csv(os.path.join(split_dir, 'test.csv'))
    
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Get unique classes
    all_classes = set(train_df['Class'].unique()) | set(val_df['Class'].unique()) | set(test_df['Class'].unique())
    print(f"\nTotal classes: {len(all_classes)}")
    print("Classes:", sorted(all_classes))
    
    # Create class directories in each split
    for split in ['train', 'val', 'test']:
        for class_name in all_classes:
            os.makedirs(os.path.join(output_dir, split, class_name), exist_ok=True)
    
    # Build a mapping from filename to source path
    print("\nBuilding file index...")
    file_index = {}
    for class_dir in os.listdir(raw_data_dir):
        class_path = os.path.join(raw_data_dir, class_dir)
        if os.path.isdir(class_path):
            for filename in os.listdir(class_path):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                    file_index[filename] = os.path.join(class_path, filename)
    
    print(f"Found {len(file_index)} images in raw data directory")
    
    # Process each split
    splits = [
        ('train', train_df),
        ('val', val_df),
        ('test', test_df)
    ]
    
    total_copied = 0
    total_missing = 0
    missing_files = []
    
    for split_name, df in splits:
        print(f"\nProcessing {split_name} split...")
        copied = 0
        missing = 0
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=split_name):
            filename = row['Filename']
            class_name = row['Class']
            
            # Find source file
            src_path = file_index.get(filename)
            
            if src_path and os.path.exists(src_path):
                dst_path = os.path.join(output_dir, split_name, class_name, filename)
                
                if copy_files:
                    shutil.copy2(src_path, dst_path)
                else:
                    shutil.move(src_path, dst_path)
                copied += 1
            else:
                missing += 1
                missing_files.append((split_name, filename, class_name))
        
        print(f"  Copied: {copied}, Missing: {missing}")
        total_copied += copied
        total_missing += missing
    
    print(f"\n{'='*50}")
    print(f"Total files organized: {total_copied}")
    print(f"Total files missing: {total_missing}")
    
    if missing_files:
        print(f"\nMissing files (first 10):")
        for split, fname, cls in missing_files[:10]:
            print(f"  [{split}] {cls}/{fname}")
    
    # Print final statistics
    print(f"\n{'='*50}")
    print("Final dataset statistics:")
    for split_name in ['train', 'val', 'test']:
        split_path = os.path.join(output_dir, split_name)
        total = 0
        class_counts = {}
        
        for class_name in os.listdir(split_path):
            class_path = os.path.join(split_path, class_name)
            if os.path.isdir(class_path):
                count = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                class_counts[class_name] = count
                total += count
        
        print(f"\n{split_name.upper()}: {total} images")
        for cls in sorted(class_counts.keys()):
            print(f"  {cls}: {class_counts[cls]}")
    
    return total_copied, total_missing


if __name__ == "__main__":
    # Paths - adjust these as needed
    RAW_DATA_DIR = r"d:\gastro-ensampling\ensemble_framework\data\Gastrovision-data"
    SPLIT_DIR = r"d:\gastro-ensampling\GastroVision\Split"
    OUTPUT_DIR = r"d:\gastro-ensampling\ensemble_framework\data\organized"
    
    print("GastroVision Data Organization Script")
    print("="*50)
    print(f"Raw data: {RAW_DATA_DIR}")
    print(f"Split CSVs: {SPLIT_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*50)
    
    organize_gastrovision_data(
        raw_data_dir=RAW_DATA_DIR,
        split_dir=SPLIT_DIR,
        output_dir=OUTPUT_DIR,
        copy_files=True  # Copy instead of move to preserve original
    )
    
    print("\nDone! Data organized into train/val/test folders.")
