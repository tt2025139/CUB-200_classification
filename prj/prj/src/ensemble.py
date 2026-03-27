import torch
import numpy as np
import os

class SimpleAverageEnsemble:
    """简单平均模型集成器"""
    
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.models = []
        self.num_models = 0
        
    def load_models(self, model_class, checkpoint_paths, model_params=None):
        """从多个checkpoint加载模型"""
        self.models = []
        
        for i, checkpoint_path in enumerate(checkpoint_paths):
            if not os.path.exists(checkpoint_path):
                print(f"Warning: Checkpoint not found at {checkpoint_path}")
                continue
            
            # 创建模型实例
            if model_params:
                model = model_class(**model_params)
            else:
                model = model_class()
            
            # 加载权重
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # 根据checkpoint格式加载模型权重
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(self.device)
            model.eval()
            self.models.append(model)
            print(f"Loaded model {i+1} from {checkpoint_path}")
        
        self.num_models = len(self.models)
        print(f"Total {self.num_models} models loaded")
        
        return self.models
    
    def predict_proba(self, X):
        """预测概率（简单平均所有模型的预测）"""
        if self.num_models == 0:
            raise ValueError("No models loaded. Please call load_models first.")
        
        all_probas = []
        
        with torch.no_grad():
            for model in self.models:
                if isinstance(X, np.ndarray):
                    X_tensor = torch.FloatTensor(X).to(self.device)
                elif isinstance(X, torch.Tensor):
                    X_tensor = X.to(self.device)
                else:
                    raise TypeError(f"Unsupported input type: {type(X)}")
                
                outputs = model(X_tensor)
                probas = torch.softmax(outputs, dim=1)
                all_probas.append(probas.cpu().numpy())
        
        all_probas = np.array(all_probas)
        ensemble_proba = np.mean(all_probas, axis=0)
        
        return ensemble_proba
    
    def predict(self, X):
        """预测类别"""
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)
    
    def evaluate(self, test_loader):
        """评估集成模型"""
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_loader):
                data, target = data.to(self.device), target.to(self.device)
                pred_classes = self.predict(data)
                correct += (pred_classes == target.cpu().numpy()).sum()
                total += target.size(0)
                
                if batch_idx % 10 == 0:
                    print(f"Batch {batch_idx}/{len(test_loader)}, "
                          f"Accumulated Accuracy: {100.*correct/total:.2f}%")
        
        accuracy = 100. * correct / total
        return accuracy
