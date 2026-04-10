import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Function
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# --- 1. 核心组件：GRL 与 CORAL ---
class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

def compute_coral_loss(source, target):
    """ 计算二阶统计量对齐损失 """
    d = source.size(1)
    s_m = torch.mean(source, 0, keepdim=True)
    s_cov = (source - s_m).t() @ (source - s_m) / (source.size(0) - 1)
    t_m = torch.mean(target, 0, keepdim=True)
    t_cov = (target - t_m).t() @ (target - t_m) / (target.size(0) - 1)
    return torch.norm(s_cov - t_cov, p='fro') / (4 * d * d)

# --- 2. 数据加载类 ---
class RobustMultiModalDataset(Dataset):
    def __init__(self, root_dir, split="train_30", transform=None):
        self.stft_dir = os.path.join(root_dir, "stft", split)
        self.stft_dataset = datasets.ImageFolder(self.stft_dir)
        self.transform = transform
    def __len__(self): return len(self.stft_dataset)
    def __getitem__(self, idx):
        path, label = self.stft_dataset.samples[idx]
        stft_img = Image.open(path).convert('RGB')
        cwt_path = path.replace("stft", "cwt")
        cwt_img = Image.open(cwt_path).convert('RGB') if os.path.exists(cwt_path) else stft_img.copy()
        if self.transform:
            stft_img, cwt_img = self.transform(stft_img), self.transform(cwt_img)
        return stft_img, cwt_img, label

# --- 3. 混合架构：Hybrid-Dual-Fuzzy-DANN ---
class HybridDualFuzzy(nn.Module):
    def __init__(self, num_classes=5):
        super(HybridDualFuzzy, self).__init__()
        def conv_block(in_f, out_f):
            return nn.Sequential(nn.Conv2d(in_f, out_f, 3, padding=1), nn.BatchNorm2d(out_f), nn.ReLU(), nn.MaxPool2d(2))
        
        self.feature_extractor = nn.ModuleDict({
            'stft': nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), nn.AdaptiveAvgPool2d((1, 1))),
            'cwt': nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        })
        
        self.fuzzy_layer = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.label_classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, num_classes))
        self.domain_classifier = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x1, x2, alpha=1.0):
        f1 = torch.flatten(self.feature_extractor['stft'](x1), 1)
        f2 = torch.flatten(self.feature_extractor['cwt'](x2), 1)
        shared_feature = torch.cat((f1, f2), dim=1) # 用于 CORAL 和 DANN 的共享特征
        
        class_out = self.label_classifier(self.fuzzy_layer(shared_feature))
        
        reverse_feat = ReverseLayerF.apply(shared_feature, alpha)
        domain_out = self.domain_classifier(reverse_feat)
        
        return class_out, domain_out, shared_feature

# --- 4. 训练逻辑 ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_ROOT = r"E:\test\dataset_final"
    ALPHA_CORAL = 500.0  # CORAL 权重
    EPOCHS = 100

    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    src_loader = DataLoader(RobustMultiModalDataset(DATA_ROOT, "train_30", transform), batch_size=64, shuffle=True, drop_last=True)
    tgt_loader = DataLoader(RobustMultiModalDataset(DATA_ROOT, "test_cross_20", transform), batch_size=64, shuffle=True, drop_last=True)

    model = HybridDualFuzzy().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_dom = nn.CrossEntropyLoss()

    print(f"🚀 启动 Hybrid (DANN + CORAL) 对抗训练 | Coral_Weight: {ALPHA_CORAL}")

    for epoch in range(EPOCHS):
        p = float(epoch) / EPOCHS
        alpha_dann = 2. / (1. + np.exp(-10 * p)) - 1
        model.train()
        tgt_iter = iter(tgt_loader)
        
        for i, (s_stft, s_cwt, s_labels) in enumerate(src_loader):
            try: t_stft, t_cwt, _ = next(tgt_iter)
            except StopIteration: tgt_iter = iter(tgt_loader); t_stft, t_cwt, _ = next(tgt_iter)

            s_stft, s_cwt, s_labels = s_stft.to(device), s_cwt.to(device), s_labels.to(device)
            t_stft, t_cwt = t_stft.to(device), t_cwt.to(device)

            optimizer.zero_grad()
            
            # 源域与目标域前向传播
            s_cls, s_dom, s_feat = model(s_stft, s_cwt, alpha_dann)
            t_cls, t_dom, t_feat = model(t_stft, t_cwt, alpha_dann)
            
            # 1. 分类损失 (仅源域)
            loss_cls = criterion_cls(s_cls, s_labels)
            
            # 2. 领域对抗损失 (DANN)
            s_dom_lab = torch.zeros(64).long().to(device)
            t_dom_lab = torch.ones(64).long().to(device)
            loss_dann = criterion_dom(s_dom, s_dom_lab) + criterion_dom(t_dom, t_dom_lab)
            
            # 3. 统计对齐损失 (CORAL)
            loss_coral = compute_coral_loss(s_feat, t_feat)
            
            # ✅ 总损失：三力合一
            total_loss = loss_cls + loss_dann + ALPHA_CORAL * loss_coral
            total_loss.backward()
            optimizer.step()

        if epoch % 5 == 0:
            print(f"Epoch [{epoch}/{EPOCHS}] Cls: {loss_cls:.4f} | DANN: {loss_dann:.4f} | CORAL: {loss_coral:.6f}")

    torch.save(model.state_dict(), "best_model_hybrid.pth")
    print("✅ 混合迁移训练完成！")