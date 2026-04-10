import torch
import matplotlib.pyplot as plt
import numpy as np
from train_sci_final import DualFuzzyCNN_Ultra

# 1. 加载你训练好的 98% 准率模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DualFuzzyCNN_Ultra(num_classes=5).to(device)
model.load_state_dict(torch.load("best_gear_model_real_robust.pth"))
model.eval()

# 2. 提取模糊层的 128 条规则参数
centers = model.fuzzy.centers.detach().cpu().numpy()  # 形状: (128, 256)
sigmas = model.fuzzy.sigma.detach().cpu().numpy()    # 形状: (128, 256)

# 3. 可视化：规则中心热力图 (展示 128 条规则在特征空间上的“定位”)
plt.figure(figsize=(12, 8))
plt.imshow(centers, aspect='auto', cmap='viridis')
plt.colorbar(label='Feature Center Value')
plt.title('Visualization of 128 Learned Fuzzy Rule Centers', fontsize=14)
plt.xlabel('Feature Dimensions (STFT 1-128 | CWT 129-256)', fontweight='bold')
plt.ylabel('Rule Index (1-128)', fontweight='bold')
plt.tight_layout()
plt.savefig("fuzzy_rules_centers.png", dpi=300)

# 4. 可视化：sigma 分布 (展示规则的模糊程度/抗噪宽度)
plt.figure(figsize=(8, 5))
plt.hist(sigmas.flatten(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
plt.title('Distribution of Rule Widths (Sigma) - Robustness Analysis', fontsize=12)
plt.xlabel('Sigma Value')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.3)
plt.savefig("fuzzy_rules_sigma.png", dpi=300)

print("✅ 模糊规则可视化完成！请查看 fuzzy_rules_centers.png 和 fuzzy_rules_sigma.png")