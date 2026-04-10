import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import matplotlib.pyplot as plt

# --- 1. 硬件级深度优化 (RTX 50 系列专属) ---
torch.backends.cudnn.benchmark = True 
torch.backends.cuda.matmul.allow_tf32 = True

# --- 2. 增强型模糊推理层 (128 条自适应规则) ---
class FuzzyLayer_Ultra(nn.Module):
    def __init__(self, in_features, num_rules=128):
        super(FuzzyLayer_Ultra, self).__init__()
        self.centers = nn.Parameter(torch.randn(num_rules, in_features))
        self.sigma = nn.Parameter(torch.ones(num_rules, in_features))

    def forward(self, x):
        x = x.unsqueeze(1) 
        # 高斯隶属度：捕捉非线性边界特征
        membership = torch.exp(-torch.pow(x - self.centers.unsqueeze(0), 2) / (2 * torch.pow(self.sigma, 2) + 1e-6))
        return torch.mean(membership, dim=2) 

# --- 3. 双路卷积架构 (STFT + CWT 特征互补) ---
class DualFuzzyCNN_Ultra(nn.Module):
    def __init__(self, num_classes=5): 
        super(DualFuzzyCNN_Ultra, self).__init__()
        def conv_block(in_f, out_f):
            return nn.Sequential(nn.Conv2d(in_f, out_f, 3, padding=1), nn.BatchNorm2d(out_f), nn.ReLU(), nn.MaxPool2d(2))
        
        self.branch_stft = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        self.branch_cwt = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        
        self.fuzzy = FuzzyLayer_Ultra(256, 128)
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, num_classes))

    def forward(self, x1, x2):
        f1 = torch.flatten(self.branch_stft(x1), 1)
        f2 = torch.flatten(self.branch_cwt(x2), 1)
        # 模糊融合：128 条规则进行特征提纯
        return self.classifier(self.fuzzy(torch.cat((f1, f2), dim=1)))

# --- 4. 适配新数据集结构的 Dataset 类 ---
class RobustMultiModalDataset(Dataset):
    def __init__(self, root_dir, split="train_30", transform=None):
        # ✅ 修正：直接指向 stft 文件夹下的子集
        self.stft_dir = os.path.join(root_dir, "stft", split)
        self.stft_dataset = datasets.ImageFolder(self.stft_dir)
        self.transform = transform

    def __len__(self): return len(self.stft_dataset)

    def __getitem__(self, idx):
        path, label = self.stft_dataset.samples[idx]
        stft_img = Image.open(path).convert('RGB')
        
        # ✅ 关键修正：将路径里的 /stft/ 替换为 /cwt/ 即可关联 CWT 图片
        cwt_path = path.replace("\\stft\\", "\\cwt\\").replace("/stft/", "/cwt/")
        
        if not os.path.exists(cwt_path):
            cwt_img = stft_img.copy() # 容错处理
        else:
            cwt_img = Image.open(cwt_path).convert('RGB')
        
        if self.transform:
            stft_img = self.transform(stft_img)
            cwt_img = self.transform(cwt_img)
        return stft_img, cwt_img, label

# --- 5. 主训练任务循环 ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    BATCH_SIZE = 128 # 针对 800 张/类的规模，略微调小 batch 使训练更细腻
    EPOCHS = 70
    DATA_ROOT = r"E:\test\dataset_final" # 新的数据集根目录

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载物理隔离的训练集和同工况测试集
    train_loader = DataLoader(
        RobustMultiModalDataset(DATA_ROOT, split="train_30", transform=transform),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        RobustMultiModalDataset(DATA_ROOT, split="test_30", transform=transform),
        batch_size=BATCH_SIZE, num_workers=2, pin_memory=True
    )

    model = DualFuzzyCNN_Ultra(num_classes=5).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1) 
    scaler = torch.amp.GradScaler('cuda') 

    best_acc, history = 0.0, {'loss': [], 'acc': []} 
    print(f"🔥 启动【物理隔离版】强化训练 ... 样本数/类: 约 819")

    for epoch in range(EPOCHS):
        model.train()
        l_sum = 0 
        for s_img, c_img, labels in train_loader:
            s_img, c_img, labels = s_img.to(device), c_img.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(s_img, c_img)
                loss = criterion(output, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            l_sum += loss.item()
        
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for s_img, c_img, labels in val_loader:
                s_img, c_img, labels = s_img.to(device), c_img.to(device), labels.to(device)
                outputs = model(s_img, c_img)
                _, pre = torch.max(outputs, 1)
                total += labels.size(0); correct += (pre == labels).sum().item()
        
        acc = 100 * correct / total
        avg_loss = l_sum / len(train_loader)
        history['loss'].append(avg_loss)
        history['acc'].append(acc)
        scheduler.step()
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f} | Real Acc: {acc:.2f}% | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_gear_model_real_robust.pth")
            print(f"🌟 斩获真实准率新高: {best_acc:.2f}%")

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1); plt.plot(history['loss']); plt.title('Training Loss')
    plt.subplot(1, 2, 2); plt.plot(history['acc']); plt.title('Real Validation Accuracy')
    plt.savefig('training_results_real.png')
    print("✅ 训练结束！")