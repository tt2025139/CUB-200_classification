import os
import sys
import argparse

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from src.dataset import create_data_loaders
from src.train import Trainer, test_model, ensemble_test_model


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Train ResNet on CUB-200')
    
    # 数据和模型参数
    parser.add_argument('--data_root', type=str, default=None, help='Root directory of the dataset')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=None, help='Total number of epochs')
    parser.add_argument('--learning_rate', type=float, default=None, help='Initial learning rate')
    
    # 数据集划分参数
    parser.add_argument('--use_kfold', action='store_true', help='Use stratified k-fold cross validation')
    parser.add_argument('--fold_idx', type=int, default=None, help='Fold index to use')
    
    # 测试选项
    parser.add_argument('--test_only', action='store_true', help='Only test the model without training')
    parser.add_argument('--ensemble_test', action='store_true', help='Test simple average ensemble model')
    parser.add_argument('--folds', type=str, default='0,1,2,3,4', help='Folds to use for ensemble')
    
    args = parser.parse_args()
    
    # 创建配置
    config = Config()
    
    # 覆盖配置中的参数
    if args.data_root:
        config.data_root = args.data_root
    if args.checkpoint_dir:
        config.checkpoint_dir = args.checkpoint_dir
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.num_epochs:
        config.num_epochs = args.num_epochs
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.use_kfold:
        config.use_kfold = args.use_kfold
    if args.fold_idx is not None:
        config.fold_idx = args.fold_idx
    
    # 处理folds参数
    fold_indices = [int(x.strip()) for x in args.folds.split(',')]
    
    if args.ensemble_test:
        # 测试集成模型
        ensemble_test_model(config, fold_indices)
    elif args.test_only:
        # 测试单个模型
        if not args.checkpoint_dir:
            print("Error: --checkpoint_dir must be specified for testing")
            return
        test_model(config, args.checkpoint_dir)
    else:
        # 训练流程
        # 创建数据加载器
        train_loader, val_loader, _ = create_data_loaders(config, config.data_root)
        
        # 创建训练器
        trainer = Trainer(config)
        
        # 设置checkpoint目录
        checkpoint_dir = args.checkpoint_dir or config.checkpoint_dir
        if config.use_kfold:
            checkpoint_dir = f"./checkpoints_fold{config.fold_idx}"
        
        # 开始训练
        trainer.train(train_loader, val_loader, checkpoint_dir)


if __name__ == '__main__':
    main()