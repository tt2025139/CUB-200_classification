import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import argparse
from torchvision import transforms
import matplotlib.pyplot as plt
# 仅保留负号正常显示的配置，移除中文相关配置
plt.rcParams["axes.unicode_minus"] = False  

from .dataset import get_transforms, ImageDataset
from .models import resnet18
from .losses import LabelSmoothingLoss
from .ensemble import SimpleAverageEnsemble
from torch.utils.data import DataLoader


class Trainer:
    """训练器类"""
    
    def __init__(self, config, device=None):
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        # 用于记录训练过程中的指标
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
    def setup(self):
        """初始化模型、优化器等"""
        # 创建模型
        self.model = resnet18(num_classes=self.config.num_classes)
        self.model.to(self.device)
        
        # 损失函数
        self.criterion = LabelSmoothingLoss(smoothing=self.config.smoothing)
        
        # 优化器
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config.learning_rate,
            momentum=0.9,
            weight_decay=self.config.weight_decay
        )
        
        # 学习率调度器
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=self.config.T_0,
            T_mult=self.config.T_mult,
            eta_min=self.config.eta_min
        )
    
    def train_epoch(self, train_loader, scaler):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        
        train_bar = tqdm(train_loader, total=len(train_loader))
        for i, (images, labels) in enumerate(train_bar):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss = loss / self.config.accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % self.config.accumulation_steps == 0:
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad()
            
            running_loss += loss.item() * self.config.accumulation_steps
            train_bar.set_postfix(loss=f'{running_loss/(i+1):.4f}')
        
        return running_loss / len(train_loader)
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, total=len(val_loader), desc='Validation'):
                images, labels = images.to(self.device), labels.to(self.device)
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        avg_val_loss = val_loss / len(val_loader)
        
        return avg_val_loss, val_acc
    
    def train(self, train_loader, val_loader, checkpoint_dir):
        """完整的训练流程"""
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.setup()
        
        scaler = torch.cuda.amp.GradScaler()
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(self.config.num_epochs):
            print(f'\nEpoch [{epoch+1}/{self.config.num_epochs}]')
            
            # 训练
            avg_train_loss = self.train_epoch(train_loader, scaler)
            self.train_losses.append(avg_train_loss)  # 记录训练损失
            
            # 验证
            avg_val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(avg_val_loss)      # 记录验证损失
            self.val_accuracies.append(val_acc)       # 记录验证准确率
            
            print(f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # 保存checkpoint
            self._save_checkpoint(epoch, best_val_acc, val_acc, patience_counter, checkpoint_dir)
            
            # 更新最佳模型和早停
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self._save_best_model(epoch, best_val_acc, checkpoint_dir)
                patience_counter = 0
            else:
                patience_counter += 1
                print(f'Patience counter: {patience_counter}/{self.config.patience}')
                if patience_counter >= self.config.patience:
                    print(f'Early stopping triggered after {self.config.patience} epochs without improvement.')
                    break
            
            # 更新学习率
            self.scheduler.step()
        
        # 训练结束后绘制并保存可视化结果
        self._plot_metrics(checkpoint_dir)
        
        print('\nTraining finished!')
        print(f'Best validation accuracy: {best_val_acc:.2f}%')
        
        return best_val_acc
    
    def _save_checkpoint(self, epoch, best_val_acc, val_acc, patience_counter, checkpoint_dir):
        """保存checkpoint"""
        # 保存最新的checkpoint
        latest_checkpoint_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': best_val_acc,
            'val_acc': val_acc,
            'patience_counter': patience_counter,
            'train_losses': self.train_losses,  # 保存损失记录
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }, latest_checkpoint_path)
        
        # 每隔10轮保存一个checkpoint
        if (epoch + 1) % 10 == 0:
            periodic_checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'val_acc': val_acc,
                'patience_counter': patience_counter,
                'train_losses': self.train_losses,  # 保存损失记录
                'val_losses': self.val_losses,
                'val_accuracies': self.val_accuracies
            }, periodic_checkpoint_path)
    
    def _save_best_model(self, epoch, best_val_acc, checkpoint_dir):
        """保存最佳模型"""
        best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'best_val_acc': best_val_acc,
            'train_losses': self.train_losses,  # 保存损失记录
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }, best_model_path)
        print(f'Best model saved with accuracy: {best_val_acc:.2f}%')
    
    # 核心修改：将可视化方法中的中文全部替换为英文
    def _plot_metrics(self, checkpoint_dir):
        """绘制并保存训练过程中的损失和准确率曲线"""
        epochs = range(1, len(self.train_losses) + 1)
        
        # 绘制损失曲线
        plt.figure(figsize=(12, 5))
        
        # 损失图
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        plt.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # 准确率图
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.val_accuracies, 'g-', label='Validation Accuracy')
        plt.title('Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        
        plt.tight_layout()
        
        # 保存图像
        plot_path = os.path.join(checkpoint_dir, 'training_metrics.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training metrics visualization saved to: {plot_path}")


# 以下函数保持不变
def test_model(config, checkpoint_dir, device=None):
    """在测试集上评估单个模型"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("Testing on independent test set")
    print("="*60)
    
    # 加载最佳模型
    best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
    if not os.path.exists(best_model_path):
        print(f"Warning: Best model not found at {best_model_path}")
        best_model_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    
    if not os.path.exists(best_model_path):
        print(f"Error: No checkpoint found at {checkpoint_dir}")
        return
    
    # 初始化模型
    model = resnet18(num_classes=config.num_classes)
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 创建测试集
    from .dataset import get_transforms, ImageDataset
    test_transform = get_transforms(config, 'val')
    test_dataset = ImageDataset(config.data_root, split='val', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    
    print(f"Test dataset size: {len(test_dataset)}")
    
    # 测试
    criterion = LabelSmoothingLoss(smoothing=config.smoothing)
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, total=len(test_loader), desc='Testing'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_acc = 100 * correct / total
    avg_test_loss = test_loss / len(test_loader)
    
    print(f"\nTest Results:")
    print(f"  Loss: {avg_test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.2f}%")
    print(f"  Correct: {correct}/{total}")
    
    # 保存测试结果
    test_result_path = os.path.join(checkpoint_dir, 'test_results.txt')
    with open(test_result_path, 'w') as f:
        f.write(f"Test Results:\n")
        f.write(f"  Loss: {avg_test_loss:.4f}\n")
        f.write(f"  Accuracy: {test_acc:.2f}%\n")
        f.write(f"  Correct: {correct}/{total}\n")
        if 'best_val_acc' in checkpoint:
            f.write(f"\nValidation accuracy: {checkpoint['best_val_acc']:.2f}%\n")
    
    print(f"\nTest results saved to: {test_result_path}")
    
    return test_acc


def ensemble_test_model(config, fold_indices=None):
    """测试集成模型"""
    if fold_indices is None:
        fold_indices = list(range(5))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "="*60)
    print(f"Testing Simple Average Ensemble (folds: {fold_indices})")
    print("="*60)
    
    # 收集模型路径
    model_paths = []
    for fold_idx in fold_indices:
        checkpoint_dir = f"./checkpoints_fold{fold_idx}"
        model_path = os.path.join(checkpoint_dir, 'best_model.pth')
        
        if os.path.exists(model_path):
            model_paths.append(model_path)
            print(f"Found model for fold {fold_idx}: {model_path}")
        else:
            print(f"Warning: Model not found for fold {fold_idx}")
    
    if not model_paths:
        print("Error: No models found for ensemble!")
        return
    
    print(f"\nFound {len(model_paths)} models for ensemble")
    
    # 创建集成器并加载模型
    ensemble = SimpleAverageEnsemble(device=device)
    from .models import resnet18
    ensemble.load_models(resnet18, model_paths)
    
    # 创建测试集
    from .dataset import get_transforms, ImageDataset
    test_transform = get_transforms(config, 'val')
    test_dataset = ImageDataset(config.data_root, split='val', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    
    print(f"Test dataset size: {len(test_dataset)}")
    
    # 评估集成模型
    accuracy = ensemble.evaluate(test_loader)
    
    print(f"\nSimple Average Ensemble Test Results:")
    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Number of models: {len(model_paths)}")
    
    # 保存结果
    ensemble_result_path = "./ensemble_test_results.txt"
    with open(ensemble_result_path, 'w') as f:
        f.write(f"Simple Average Ensemble Test Results:\n")
        f.write(f"  Accuracy: {accuracy:.2f}%\n")
        f.write(f"  Number of models: {len(model_paths)}\n")
        f.write(f"  Folds used: {fold_indices}\n")
    
    print(f"Results saved to: {ensemble_result_path}")
    
    return accuracy

