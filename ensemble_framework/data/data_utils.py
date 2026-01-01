"""
Data Loading and Preprocessing for Medical Image Classification
================================================================
Handles GastroVision dataset and provides general medical image data utilities.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms, datasets
from PIL import Image
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from collections import Counter


class MedicalImageDataset(Dataset):
    """
    Generic medical image dataset class.
    Can load from folder structure or CSV file with image paths.
    """
    
    def __init__(
        self,
        root_dir: str,
        csv_file: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        use_folder_structure: bool = True
    ):
        """
        Args:
            root_dir: Root directory of the dataset
            csv_file: Optional CSV file with columns ['filename', 'label']
            transform: Image transformations
            target_transform: Label transformations
            use_folder_structure: If True, use ImageFolder-like structure
        """
        self.root_dir = root_dir
        self.transform = transform
        self.target_transform = target_transform
        
        if use_folder_structure:
            self._load_from_folder()
        elif csv_file:
            self._load_from_csv(csv_file)
        else:
            raise ValueError("Must provide either folder structure or CSV file")
            
    def _load_from_folder(self):
        """Load dataset from folder structure (class_name/images)."""
        self.samples = []
        self.class_to_idx = {}
        self.classes = []
        
        class_dirs = sorted([d for d in os.listdir(self.root_dir) 
                            if os.path.isdir(os.path.join(self.root_dir, d))])
        
        for idx, class_name in enumerate(class_dirs):
            self.class_to_idx[class_name] = idx
            self.classes.append(class_name)
            
            class_path = os.path.join(self.root_dir, class_name)
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    img_path = os.path.join(class_path, img_name)
                    self.samples.append((img_path, idx))
                    
    def _load_from_csv(self, csv_file: str):
        """Load dataset from CSV file."""
        df = pd.read_csv(csv_file)
        self.samples = []
        
        # Get unique classes
        self.classes = sorted(df['label'].unique().tolist())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        for _, row in df.iterrows():
            img_path = os.path.join(self.root_dir, row['filename'])
            label_idx = self.class_to_idx[row['label']]
            self.samples.append((img_path, label_idx))
            
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
            
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get the distribution of classes in the dataset."""
        labels = [s[1] for s in self.samples]
        counts = Counter(labels)
        return {self.classes[k]: v for k, v in counts.items()}
    
    def get_class_weights(self) -> torch.Tensor:
        """Calculate class weights for handling imbalanced data."""
        labels = [s[1] for s in self.samples]
        class_counts = Counter(labels)
        total = len(labels)
        
        weights = []
        for i in range(len(self.classes)):
            count = class_counts.get(i, 1)
            weights.append(total / (len(self.classes) * count))
            
        return torch.FloatTensor(weights)
    
    def get_sample_weights(self) -> np.ndarray:
        """Get sample weights for WeightedRandomSampler."""
        class_weights = self.get_class_weights().numpy()
        sample_weights = np.array([class_weights[label] for _, label in self.samples])
        return sample_weights


def get_train_transforms(input_size: int = 224, augmentation_config: Optional[Dict] = None) -> transforms.Compose:
    """Get training data transforms with augmentation."""
    
    transform_list = [
        transforms.Resize((input_size + 32, input_size + 32)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1)
    ]
    
    return transforms.Compose(transform_list)


def get_val_transforms(input_size: int = 224) -> transforms.Compose:
    """Get validation/test data transforms (no augmentation)."""
    
    return transforms.Compose([
        transforms.Resize((input_size + 32, input_size + 32)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_tta_transforms(input_size: int = 224) -> List[transforms.Compose]:
    """
    Get Test-Time Augmentation (TTA) transforms.
    Returns multiple transforms to be applied to test images.
    """
    
    base_transform = [
        transforms.Resize((input_size + 32, input_size + 32)),
        transforms.CenterCrop(input_size),
    ]
    
    tta_transforms = [
        # Original
        transforms.Compose(base_transform + [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        # Horizontal flip
        transforms.Compose(base_transform + [
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        # Vertical flip
        transforms.Compose(base_transform + [
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        # Rotation
        transforms.Compose(base_transform + [
            transforms.RandomRotation((90, 90)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
    ]
    
    return tta_transforms


class Mixup:
    """
    Mixup data augmentation.
    https://arxiv.org/abs/1710.09412
    """
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        
    def __call__(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        images, labels = batch
        
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
            
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_images, labels_a, labels_b, lam


class CutMix:
    """
    CutMix data augmentation.
    https://arxiv.org/abs/1905.04899
    """
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        
    def __call__(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        images, labels = batch
        
        lam = np.random.beta(self.alpha, self.alpha)
        batch_size = images.size(0)
        index = torch.randperm(batch_size)
        
        # Get bounding box
        bbx1, bby1, bbx2, bby2 = self._rand_bbox(images.size(), lam)
        
        images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]
        
        # Adjust lambda based on actual box area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
        
        labels_a, labels_b = labels, labels[index]
        
        return images, labels_a, labels_b, lam
    
    def _rand_bbox(self, size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2


def create_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: Optional[str] = None,
    batch_size: int = 32,
    input_size: int = 224,
    num_workers: int = 4,
    use_weighted_sampling: bool = True,
    pin_memory: bool = True
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        train_dir: Path to training data
        val_dir: Path to validation data
        test_dir: Path to test data (optional)
        batch_size: Batch size
        input_size: Input image size
        num_workers: Number of data loading workers
        use_weighted_sampling: Use weighted sampling for imbalanced data
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        Dictionary of dataloaders
    """
    
    train_transform = get_train_transforms(input_size)
    val_transform = get_val_transforms(input_size)
    
    # Create datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    
    dataloaders = {}
    
    # Training dataloader with optional weighted sampling
    if use_weighted_sampling:
        class_counts = Counter([s[1] for s in train_dataset.samples])
        weights = [1.0 / class_counts[s[1]] for s in train_dataset.samples]
        sampler = WeightedRandomSampler(weights, len(weights))
        
        dataloaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    else:
        dataloaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    
    # Validation dataloader
    dataloaders['val'] = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    # Test dataloader (if provided)
    if test_dir and os.path.exists(test_dir):
        test_dataset = datasets.ImageFolder(test_dir, transform=val_transform)
        dataloaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
    # Store class information
    dataloaders['class_to_idx'] = train_dataset.class_to_idx
    dataloaders['classes'] = train_dataset.classes
    dataloaders['num_classes'] = len(train_dataset.classes)
    
    return dataloaders


def create_kfold_dataloaders(
    data_dir: str,
    n_splits: int = 5,
    batch_size: int = 32,
    input_size: int = 224,
    num_workers: int = 4
) -> List[Dict[str, DataLoader]]:
    """
    Create K-Fold cross-validation dataloaders.
    
    Returns:
        List of dataloader dictionaries for each fold
    """
    from sklearn.model_selection import StratifiedKFold
    
    dataset = datasets.ImageFolder(data_dir)
    labels = [s[1] for s in dataset.samples]
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_dataloaders = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(range(len(dataset)), labels)):
        train_transform = get_train_transforms(input_size)
        val_transform = get_val_transforms(input_size)
        
        # Create train dataset with transforms
        train_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(data_dir, transform=val_transform)
        
        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(val_dataset, val_idx)
        
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        fold_dataloaders.append({
            'train': train_loader,
            'val': val_loader,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'fold': fold
        })
        
    return fold_dataloaders


if __name__ == "__main__":
    print("Data utilities module loaded successfully!")
    print("\nAvailable functions:")
    print("- MedicalImageDataset: Generic medical image dataset")
    print("- get_train_transforms: Training augmentations")
    print("- get_val_transforms: Validation transforms")
    print("- get_tta_transforms: Test-time augmentation")
    print("- create_dataloaders: Create standard dataloaders")
    print("- create_kfold_dataloaders: K-Fold cross-validation")
    print("- Mixup: Mixup augmentation")
    print("- CutMix: CutMix augmentation")
