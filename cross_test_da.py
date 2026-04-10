import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os

# ✅ 必须使用 train_sci_da.py 中定义的模型架构
class DualFuzzyDANN(nn.Module):
    def __init__(self, num_classes=5):
        super(DualFuzzyDANN, self).__init__()
        def conv_block(in_f, out_f):
            return nn.Sequential(nn.Conv2d(in_f, out_f, 3, padding=1), nn.BatchNorm2d(out_f), nn.ReLU(), nn.MaxPool2d(2))
        self.branch_stft = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        self.branch_cwt = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        self.fuzzy = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, num_classes))

    def forward(self, x1, x2):
        f1 = torch.flatten(self.branch_stft(x1), 1)
        f2 = torch.flatten(self.branch_cwt(x2), 1)
        combined_feat = torch.cat((f1, f2), dim=1)
        fuzzy_feat = self.fuzzy(combined_feat) 
        output = self.classifier(fuzzy_feat)
        return output, fuzzy_feat

# --- 配置 ---
MODEL_PATH = "best_model_dann.pth"  # ✅ 确认加载的是 DA 权重
DATA_ROOT = r"E:\test\dataset_final"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CATS = ['chipped', 'health', 'miss', 'root', 'surface']

# 同步加载数据集 (复用逻辑)
class CrossConditionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.stft_dir = os.path.join(root_dir, "stft", "test_cross_20")
        self.stft_dataset = datasets.ImageFolder(self.stft_dir)
        self.transform = transform
    def __len__(self): return len(self.stft_dataset)
    def __getitem__(self, idx):
        path, label = self.stft_dataset.samples[idx]
        stft_img = Image.open(path).convert('RGB')
        cwt_path = path.replace("stft", "cwt")
        cwt_img = Image.open(cwt_path).convert('RGB')
        if self.transform:
            stft_img, cwt_img = self.transform(stft_img), self.transform(cwt_img)
        return stft_img, cwt_img, label

def test():
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    test_loader = DataLoader(CrossConditionDataset(DATA_ROOT, preprocess), batch_size=64, shuffle=False)

    model = DualFuzzyDA().to(DEVICE)
    # ✅ 加载练好的域对齐权重
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    print(f"🕵️ 正在验证域对齐（DA）效果...")
    correct, total = 0, 0
    with torch.no_grad():
        for s, c, l in test_loader:
            s, c, l = s.to(DEVICE), c.to(DEVICE), l.to(DEVICE)
            out, _ = model(s, c)
            _, pre = torch.max(out, 1)
            total += l.size(0); correct += (pre == l).sum().item()

    print(f"\n✨ 域对齐后总准确率: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    test()