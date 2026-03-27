import os

class Config:
    """配置参数类"""
    
    # 路径配置
    current_directory = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(current_directory, 'data')
    checkpoint_dir= os.path.join(current_directory, 'checkpoint')
    
    # 训练参数
    batch_size = 64
    accumulation_steps = 2
    num_epochs = 200
    learning_rate = 0.1
    weight_decay = 1e-4
    patience = 60
    
    # 数据集划分参数
    val_split = 0.2
    use_kfold = True
    n_folds = 5
    fold_idx = 0
    
    # 图像变换参数
    image_size = 224
    mean = [0.48624, 0.50047, 0.43248]
    std = [0.23249, 0.22809, 0.26695]
    
    # 模型参数
    num_classes = 200
    smoothing = 0.1  # 标签平滑参数
    
    # 数据增强参数
    random_crop_scale = (0.6, 1.0)
    random_crop_ratio = (0.8, 1.2)
    random_horizontal_flip_p = 0.5
    random_rotation_degrees = 15
    random_erasing_p = 0.5
    random_erasing_scale = (0.05, 0.2)
    random_erasing_ratio = (0.3, 3.3)
    
    # 学习率调度器参数
    T_0 = 30
    T_mult = 2
    eta_min = 1e-4