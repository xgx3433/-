import torch
import numpy as np
import matplotlib.pyplot as plt

# 1. 加载你真实的权重文件
checkpoint = torch.load('best_gear_model_real_robust.pth', map_location='cpu')

# 2. 提取模糊层的中心 (centers) 和 宽度 (sigma)
# 注意：这里的 key 必须对应报错信息里的 "fuzzy.centers" 和 "fuzzy.sigma"
centers = checkpoint['fuzzy.centers'].numpy() # 形状 (128, 256)
sigmas = checkpoint['fuzzy.sigma'].numpy()    # 形状 (128, 256)

# 3. 准备绘图数据
# 因为特征有 256 维，我们通常取第一维特征或全局统计值来展示 128 条规则的分布
x = np.linspace(-5, 5, 1000) 

plt.figure(figsize=(10, 6))
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

# 4. 绘制 128 条真实的高斯曲线
# 我们取前 128 条规则在第一个特征维度上的映射作为代表
for i in range(128):
    c = centers[i, 0]  # 取第 i 条规则的中心
    s = sigmas[i, 0]   # 取第 i 条规则的宽度
    y = np.exp(-0.5 * ((x - c) / (s + 1e-6))**2)
    plt.plot(x, y, alpha=0.3, color='blue', linewidth=1)

# 5. 美化
plt.title('基于训练权重的 128 条自适应高斯隶属度函数', fontsize=14)
plt.xlabel('神经模糊层输入特征值 (特征维度 #1)', fontsize=12)
plt.ylabel('隶属度 ($\mu$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# 6. 保存为 PPT 专用图
plt.savefig("real_gaussian_mf_plot.png", dpi=300)
print("✅ 属于你论文的真实高斯曲线已生成：real_gaussian_mf_plot.png")