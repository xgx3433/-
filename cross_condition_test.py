import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
from collections import Counter
from train_sci_final import DualFuzzyCNN_Ultra  # 确保你的模型定义文件在同一目录下

# --- 1. 配置路径与参数 ---
MODEL_PATH = "best_gear_model_real_robust.pth"
DATA_ROOT = r"E:\test\dataset_final"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CATEGORIES = ['chipped', 'health', 'miss', 'root', 'surface']

# --- 2. 同步加载双路测试集 ---
class CrossConditionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        # 目标是 test_cross_20 (20Hz 数据)
        self.stft_dir = os.path.join(root_dir, "stft", "test_cross_20")
        self.stft_dataset = datasets.ImageFolder(self.stft_dir)
        self.transform = transform

    def __len__(self): return len(self.stft_dataset)

    def __getitem__(self, idx):
        path, label = self.stft_dataset.samples[idx]
        stft_img = Image.open(path).convert('RGB')
        
        # 路径替换：从 stft 映射到 cwt 文件夹
        cwt_path = path.replace("\\stft\\", "\\cwt\\").replace("/stft/", "/cwt/")
        cwt_img = Image.open(cwt_path).convert('RGB')
        
        if self.transform:
            stft_img = self.transform(stft_img)
            cwt_img = self.transform(cwt_img)
        return stft_img, cwt_img, label

def run_cross_test():
    # 3. 数据预处理 (与训练严格对齐)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_loader = DataLoader(
        CrossConditionDataset(DATA_ROOT, transform=preprocess),
        batch_size=64, shuffle=False, num_workers=2
    )

    # 4. 加载模型
    model = DualFuzzyCNN_Ultra(num_classes=5).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    print(f"🏁 启动跨工况泛化验证 (30Hz Model -> 20Hz Data) ...")
    
    correct = 0
    total = 0
    class_correct = [0] * 5
    class_total = [0] * 5

    with torch.no_grad():
        for s_img, c_img, labels in test_loader:
            s_img, c_img, labels = s_img.to(DEVICE), c_img.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(s_img, c_img)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 统计各类别准确率
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

    # 5. 输出结果
    total_acc = 100 * correct / total
    print("-" * 50)
    print(f"🎉 跨工况总准确率 (Total Acc): {total_acc:.2f}%")
    print("-" * 50)
    
    for i in range(5):
        cat_acc = 100 * class_correct[i] / (class_total[i] + 1e-6)
        print(f" >> 类别 {CATEGORIES[i]:8} | 准确率: {cat_acc:.2f}%")

if __name__ == "__main__":
    run_cross_test()