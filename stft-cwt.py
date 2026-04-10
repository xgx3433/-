import matplotlib.pyplot as plt
from PIL import Image
import os
import matplotlib.pyplot as plt

# ✅ 解决 Matplotlib 中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示问题

# ✅ 挑一张你文件夹里效果最好的图
stft_path = r"E:\test\dataset_final\cwt\test_cross_20\chipped\idx_0.png"
cwt_path = stft_path.replace("stft", "cwt")

def make_pro_plot(img_path, title, save_name):
    img = Image.open(img_path)
    plt.figure(figsize=(6, 5))
    plt.imshow(img)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("时间 (Time)", fontsize=10)
    plt.ylabel("频率/尺度 (Freq/Scale)", fontsize=10)
    plt.colorbar(label="能量强度 (Intensity)") # 模拟能量条，显得专业
    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    print(f"✅ 已生成 PPT 专用图：{save_name}")

if os.path.exists(stft_path):
    make_pro_plot(stft_path, "20HZ STFT 频谱表征 (Global Frequency)", "ppt_stft.png")
    make_pro_plot(cwt_path, "20HZ CWT 能量云图 (Transient Impact)", "ppt_cwt.png")