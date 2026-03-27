import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold

class ImageDataset(Dataset):
    """图像数据集类"""
    
    def __init__(self, root, split='train', transform=None, use_fold=None, fold_idx=0, n_splits=5):
        self.root = os.path.join(root, split)
        self.transform = transform
        self.classes = sorted(os.listdir(self.root))
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        # 收集所有图像和标签
        self.images = []
        self.labels = []
        
        for class_name in self.classes:
            class_path = os.path.join(self.root, class_name)
            if not os.path.isdir(class_path):
                continue
            image_files = [f for f in os.listdir(class_path) if f.endswith('.jpg')]
            for img_name in image_files:
                img_path = os.path.join(class_path, img_name)
                self.images.append(img_path)
                self.labels.append(self.class_to_idx[class_name])
        
        # 如果需要使用分层k折交叉验证划分
        if use_fold and split == 'train':
            self._split_by_fold(fold_idx, n_splits)

    def _split_by_fold(self, fold_idx, n_splits):
        """使用分层k折交叉验证划分数据集"""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        all_indices = list(range(len(self.images)))
        
        for i, (train_idx, val_idx) in enumerate(skf.split(all_indices, self.labels)):
            if i == fold_idx:
                # 如果是训练集，保留训练部分
                self.images = [self.images[i] for i in train_idx]
                self.labels = [self.labels[i] for i in train_idx]
                print(f"Fold {fold_idx}: Using {len(train_idx)} samples for training")
                break
        else:
            # 如果没有找到对应的fold，使用全部数据
            print(f"Warning: Fold {fold_idx} not found. Using all data.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = transforms.ToPILImage()(image)
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label


def get_transforms(config, mode='train'):
    """获取图像变换"""
    if mode == 'train':
        return transforms.Compose([
            transforms.RandomResizedCrop(
                config.image_size, 
                scale=config.random_crop_scale, 
                ratio=config.random_crop_ratio
            ),
            transforms.RandomHorizontalFlip(p=config.random_horizontal_flip_p),
            transforms.RandomRotation(degrees=config.random_rotation_degrees),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.mean, std=config.std),
            transforms.RandomErasing(
                p=config.random_erasing_p, 
                scale=config.random_erasing_scale, 
                ratio=config.random_erasing_ratio
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.mean, std=config.std)
        ])


def create_data_loaders(config, data_root):
    """创建数据加载器"""
    train_transform = get_transforms(config, 'train')
    val_transform = get_transforms(config, 'val')
    
    if config.use_kfold:
        # 使用分层k折交叉验证
        train_dataset = ImageDataset(
            data_root, split='train', 
            transform=train_transform,
            use_fold=True,
            fold_idx=config.fold_idx,
            n_splits=config.n_folds
        )
        
        # 创建验证集（从剩余的数据中获取）
        full_train_dataset = ImageDataset(data_root, split='train', transform=val_transform)
        skf = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=42)
        all_indices = list(range(len(full_train_dataset.images)))
        
        for i, (train_idx, val_idx) in enumerate(skf.split(all_indices, full_train_dataset.labels)):
            if i == config.fold_idx:
                val_images = [full_train_dataset.images[i] for i in val_idx]
                val_labels = [full_train_dataset.labels[i] for i in val_idx]
                
                val_dataset = ImageDataset(data_root, split='train', transform=val_transform)
                val_dataset.images = val_images
                val_dataset.labels = val_labels
                print(f"Fold {config.fold_idx}: Using {len(val_idx)} samples for validation")
                break
    else:
        # 传统划分方式：随机划分
        full_train_dataset = ImageDataset(data_root, split='train', transform=train_transform)
        
        train_size = int((1 - config.val_split) * len(full_train_dataset))
        val_size = len(full_train_dataset) - train_size
        
        train_dataset, val_dataset = random_split(
            full_train_dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        val_dataset.transform = val_transform
        
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Val dataset size: {len(val_dataset)}")
    
    # 创建测试集
    test_dataset = ImageDataset(data_root, split='val', transform=val_transform)
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Number of classes: {len(full_train_dataset.classes)}")
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader