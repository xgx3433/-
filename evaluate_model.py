import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns # 用于画漂亮的图
from train_dual_fuzzy_model import DualFuzzyCNN, MultiModalDataset, transform

# 1. 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DualFuzzyCNN().to(device)
# 假设你刚才训练的代码最后加了一句 torch.save(model.state_dict(), "model.pth")
# 如果没存，可以先跑这句，或者重新训练一次存一下
# model.load_state_dict(torch.load("model.pth"))
model.eval()

# 2. 准备验证数据
val_data = MultiModalDataset(r"E:\test\dataset\val", r"E:\test\dataset_cwt\val", transform)
val_loader = torch.utils.data.DataLoader(val_data, batch_size=8, shuffle=False)

all_preds = []
all_labels = []

print("🧐 正在评估模型性能...")
with torch.no_grad():
    for s_img, c_img, labels in val_loader:
        s_img, c_img = s_img.to(device), c_img.to(device)
        outputs = model(s_img, c_img)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 3. 画出混淆矩阵
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Health', 'Chipped'], yticklabels=['Health', 'Chipped'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix (Fuzzy Fusion)')
plt.show()

print("\n--- 分类报告 ---")
print(classification_report(all_labels, all_preds, target_names=['Health', 'Chipped']))