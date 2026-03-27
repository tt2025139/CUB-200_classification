# linear_classifier.py
import torch
import joblib
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 保持数据加载和准备函数不变
def load_features_from_folder(folder_path, selected_classes=None, max_per_class=None):
    """从文件夹加载特征，支持选择特定类别"""
    classes = sorted([f for f in os.listdir(folder_path) 
                     if os.path.isdir(os.path.join(folder_path, f))])
    
    if selected_classes is not None:
        classes = [c for c in classes if c in selected_classes]
    
    features, labels = [], []
    class_names = []
    
    for class_id, class_name in enumerate(classes):
        class_folder_path = os.path.join(folder_path, class_name)
        pt_files = [f for f in os.listdir(class_folder_path) if f.endswith('.pt')]
        
        if max_per_class and len(pt_files) > max_per_class:
            import random
            pt_files = random.sample(pt_files, max_per_class)
        
        for file in pt_files:
            feature = torch.load(os.path.join(class_folder_path, file))
            features.append(feature.numpy().flatten() if isinstance(feature, torch.Tensor) 
                           else np.array(feature).flatten())
            labels.append(class_id)
        
        class_names.append(class_name)
    
    features = np.array(features)
    labels = np.array(labels)
    
    print(f"加载完成: {features.shape[0]} 样本, {len(classes)} 类别")
    return features, labels, class_names

def prepare_datasets(train_folder, test_folder, selected_classes=None, 
                     val_split=0.2, random_state=42):
    """准备数据集：训练集划分为训练+验证，测试集独立"""
    print("="*60)
    print("准备数据集")
    print("="*60)
    
    # 加载训练数据
    print("\n1. 加载训练数据...")
    X_train_full, y_train_full, class_names = load_features_from_folder(
        train_folder, 
        selected_classes=selected_classes
    )
    
    # 划分训练集和验证集
    print(f"\n2. 划分训练集和验证集 (验证集比例: {val_split})")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, 
        test_size=val_split, 
        stratify=y_train_full,
        random_state=random_state
    )
    
    print(f"  训练集: {X_train.shape[0]} 样本")
    print(f"  验证集: {X_val.shape[0]} 样本")
    
    # 加载测试集
    print("\n3. 加载独立测试集...")
    X_test, y_test, _ = load_features_from_folder(
        test_folder,
        selected_classes=selected_classes
    )
    print(f"  测试集: {X_test.shape[0]} 样本")
    
    # 特征标准化
    print("\n4. 特征标准化...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return {
        'train': (X_train_scaled, y_train),
        'val': (X_val_scaled, y_val),
        'test': (X_test_scaled, y_test),
        'class_names': class_names,
        'scaler': scaler
    }

# 手动实现的线性分类器（Softmax回归）
class LinearClassifier:
    def __init__(self, input_dim, num_classes, learning_rate=0.01, max_iter=1000):
        self.input_dim = input_dim  # 特征维度
        self.num_classes = num_classes  # 类别数量
        self.learning_rate = learning_rate  # 学习率
        self.max_iter = max_iter  # 最大迭代次数
        self.weights = None  # 权重矩阵
        self.bias = None  # 偏置项
        
    def softmax(self, z):
        """Softmax激活函数"""
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # 防止数值溢出
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def initialize_parameters(self):
        """初始化参数"""
        self.weights = np.random.randn(self.input_dim, self.num_classes) * 0.01
        self.bias = np.zeros((1, self.num_classes))
    
    def compute_loss(self, y_pred, y_true):
        """计算交叉熵损失"""
        m = y_true.shape[0]
        # 将标签转换为独热编码
        y_one_hot = np.zeros((m, self.num_classes))
        y_one_hot[np.arange(m), y_true] = 1
        # 计算损失
        loss = -np.sum(y_one_hot * np.log(y_pred + 1e-10)) / m  # 加小值防止log(0)
        return loss
    
    def forward(self, X):
        """前向传播"""
        z = np.dot(X, self.weights) + self.bias
        return self.softmax(z)
    
    def backward(self, X, y_pred, y_true):
        """反向传播计算梯度"""
        m = X.shape[0]
        y_one_hot = np.zeros((m, self.num_classes))
        y_one_hot[np.arange(m), y_true] = 1
        
        # 计算梯度
        dz = y_pred - y_one_hot
        dw = np.dot(X.T, dz) / m
        db = np.sum(dz, axis=0, keepdims=True) / m
        
        return dw, db
    
    def update_parameters(self, dw, db):
        """更新参数"""
        self.weights -= self.learning_rate * dw
        self.bias -= self.learning_rate * db
    
    def fit(self, X, y, X_val=None, y_val=None):
        """训练模型"""
        self.initialize_parameters()
        losses = []
        val_accuracies = []
        
        for i in range(self.max_iter):
            # 前向传播
            y_pred = self.forward(X)
            
            # 计算损失
            loss = self.compute_loss(y_pred, y)
            losses.append(loss)
            
            # 反向传播和参数更新
            dw, db = self.backward(X, y_pred, y)
            self.update_parameters(dw, db)
            
            # 每100轮打印一次信息
            if (i + 1) % 100 == 0:
                train_acc = accuracy_score(y, self.predict(X))
                val_acc = accuracy_score(y_val, self.predict(X_val)) if X_val is not None else 0
                val_accuracies.append(val_acc)
                print(f"迭代 {i+1}/{self.max_iter}, 损失: {loss:.4f}, 训练准确率: {train_acc:.4f}, 验证准确率: {val_acc:.4f}")
        
        return losses, val_accuracies
    
    def predict(self, X):
        """预测类别"""
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)
    
    def score(self, X, y):
        """计算准确率"""
        return accuracy_score(y, self.predict(X))

def train_linear_classifier(X_train, y_train, X_val, y_val, params=None):
    """训练线性分类器"""
    print("\n" + "="*60)
    print("训练线性分类器（Softmax回归）")
    print("="*60)
    
    # 默认参数
    if params is None:
        params = {
            'learning_rate': 0.01,
            'max_iter': 700
        }
    
    # 获取输入维度和类别数量
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    # 初始化并训练模型
    model = LinearClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        learning_rate=params['learning_rate'],
        max_iter=params['max_iter']
    )
    
    print(f"线性分类器参数: {params}")
    losses, val_accuracies = model.fit(X_train, y_train, X_val, y_val)
    
    # 验证集准确率
    val_acc = model.score(X_val, y_val)
    print(f"最终验证集准确率: {val_acc:.4f}")
    
    return model, params, val_acc

def evaluate_on_test(model, X_test, y_test):
    """计算测试集准确率"""
    print("\n" + "="*60)
    print("在独立测试集上评估")
    print("="*60)
    
    # 测试集准确率
    test_accuracy = model.score(X_test, y_test)
    correct = (model.predict(X_test) == y_test).sum()
    total = len(y_test)
    
    print(f"测试集准确率: {test_accuracy:.4f}")
    print(f"正确分类: {correct}/{total}")
    
    return test_accuracy

def save_model(model, scaler, class_names, params, 
               train_acc, val_acc, test_acc, save_path='linear_model.pkl'):
    """保存模型及相关信息"""
    model_data = {
        'model': model,
        'scaler': scaler,
        'class_names': class_names,
        'params': params,
        'train_accuracy': train_acc,
        'validation_accuracy': val_acc,
        'test_accuracy': test_acc,
        'input_dim': model.input_dim,
        'num_classes': model.num_classes
    }
    
    joblib.dump(model_data, save_path)
    print(f"\n完整模型保存到 '{save_path}'")
    
    # 模型信息
    print("\n模型信息:")
    print(f"- 输入维度: {model.input_dim}")
    print(f"- 类别数量: {model.num_classes}")
    print(f"- 学习率: {params.get('learning_rate', 'N/A')}")
    print(f"- 迭代次数: {params.get('max_iter', 'N/A')}")

def main():
    """主函数：输出准确率评估结果"""
    # 配置参数
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(script_dir, "data", "train")  
    test_path = os.path.join(script_dir, "data", "val")     
    
    # 选择10个类别
    selected_classes = [
        "001.Black_footed_Albatross",
        "002.Laysan_Albatross", 
        "003.Sooty_Albatross",
        "004.Groove_billed_Ani",
        "005.Crested_Auklet",
        "006.Least_Auklet",
        "007.Parakeet_Auklet",
        "008.Rhinoceros_Auklet",
        "009.Brewer_Blackbird",
        "010.Red_winged_Blackbird"
    ]
    
    print("线性分类器（Softmax回归）")
    print("="*60)
    
    # 1. 准备数据集
    data = prepare_datasets(
        train_folder=train_path,
        test_folder=test_path,
        selected_classes=selected_classes,
        val_split=0.2,
        random_state=42
    )
    
    X_train, y_train = data['train']
    X_val, y_val = data['val']
    X_test, y_test = data['test']
    class_names = data['class_names']
    scaler = data['scaler']
    
    # 2. 训练线性分类器
    # 可自定义参数，例如: params = {'learning_rate': 0.001, 'max_iter': 2000}
    model, params, val_acc = train_linear_classifier(
        X_train, y_train, X_val, y_val
    )
    
    # 3. 训练集准确率
    train_acc = model.score(X_train, y_train)
    print(f"\n训练集准确率: {train_acc:.4f}")
    
    # 4. 测试集准确率
    test_acc = evaluate_on_test(model, X_test, y_test)
    
    # 5. 保存模型
    save_model(model, scaler, class_names, params, 
               train_acc, val_acc, test_acc)
    
    # 6. 结果总结
    print("\n" + "="*60)
    print("训练流程完成！准确率总结:")
    print("="*60)
    print(f"训练集准确率: {train_acc:.4f}")
    print(f"验证集准确率: {val_acc:.4f}")
    print(f"测试集准确率: {test_acc:.4f}")
    print(f"使用的参数: {params}")

if __name__ == "__main__":
    main()