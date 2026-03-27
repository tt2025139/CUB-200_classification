import os
import cv2
import numpy as np
from tqdm import tqdm
import argparse

def calculate_mean_std(data_root, split='train'):
    """
    计算数据集的RGB均值和标准差
    :param data_root: 数据集根目录
    :param split: 要计算的数据集分区（通常用train集，避免测试集信息泄露）
    :return: (mean, std) 分别为[R, G, B]通道的均值和标准差
    """
    # 数据集路径
    data_path = os.path.join(data_root, split)
    if not os.path.exists(data_path):
        raise ValueError(f"数据集路径不存在: {data_path}")
    
    # 收集所有图片路径
    image_paths = []
    classes = os.listdir(data_path)
    for cls in classes:
        cls_path = os.path.join(data_path, cls)
        if not os.path.isdir(cls_path):
            continue
        for img_name in os.listdir(cls_path):
            if img_name.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(os.path.join(cls_path, img_name))
    
    print(f"找到 {len(image_paths)} 张训练集图片，开始计算均值和方差...")
    
    # 初始化统计变量
    r_mean = 0.0
    g_mean = 0.0
    b_mean = 0.0
    r_std = 0.0
    g_std = 0.0
    b_std = 0.0
    total_pixels = 0
    
    # 遍历所有图片计算
    for img_path in tqdm(image_paths, desc="计算中"):
        # 读取图片（BGR格式），转为RGB并归一化到0-1
        img = cv2.imread(img_path)
        if img is None:
            print(f"警告：无法读取图片 {img_path}，跳过")
            continue
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR→RGB
        img = img.astype(np.float32) / 255.0  # 归一化到0-1
        
        # 统计每个通道的均值和像素数
        h, w, _ = img.shape
        pixels = h * w
        total_pixels += pixels
        
        r_mean += np.sum(img[:, :, 0])
        g_mean += np.sum(img[:, :, 1])
        b_mean += np.sum(img[:, :, 2])
    
    # 计算全局均值
    r_mean /= total_pixels
    g_mean /= total_pixels
    b_mean /= total_pixels
    
    # 计算标准差（需要二次遍历图片）
    for img_path in tqdm(image_paths, desc="计算标准差"):
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        
        r_std += np.sum((img[:, :, 0] - r_mean) ** 2)
        g_std += np.sum((img[:, :, 1] - g_mean) ** 2)
        b_std += np.sum((img[:, :, 2] - b_mean) ** 2)
    
    # 计算全局标准差
    r_std = np.sqrt(r_std / total_pixels)
    g_std = np.sqrt(g_std / total_pixels)
    b_std = np.sqrt(b_std / total_pixels)
    
    # 整理结果（保留5位小数，避免精度冗余）
    mean = [round(r_mean, 5), round(g_mean, 5), round(b_mean, 5)]
    std = [round(r_std, 5), round(g_std, 5), round(b_std, 5)]
    
    return mean, std

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='计算数据集的RGB均值和标准差')
    parser.add_argument('--data_root', type=str, required=True, help='数据集根目录（包含train/val子文件夹）')
    
    args = parser.parse_args()
    
    # 计算train集的均值和方差
    mean, std = calculate_mean_std(args.data_root)
    
    # 打印结果
    print("\n" + "="*50)
    print("数据集均值和标准差（RGB通道）：")
    print(f"Mean: {mean}")
    print(f"Std:  {std}")
    print("="*50)
    print("\n✅ 请将以上数值替换到训练脚本中的transforms.Normalize()参数里！")