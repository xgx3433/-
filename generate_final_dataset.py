import pandas as pd
import numpy as np
import scipy.signal as signal
import pywt
import os
from PIL import Image
import warnings

warnings.filterwarnings("ignore")

# --- 1. 路径与核心配置 ---
SOURCE_DIR = r"E:\test\gear_data_source"  
OUTPUT_ROOT = r"E:\test\dataset_final"    
CATS = ['chipped', 'health', 'miss', 'root', 'surface']

# --- 2. 核心：双路特征生成函数 ---
def signal_to_dual_imgs(sig):
    # 信号级归一化 (物理对齐)
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-6)
    
    # 支路 A: STFT 生成
    f, t, Zxx = signal.stft(sig, fs=12000, nperseg=64)
    stft_abs = np.abs(Zxx)
    v_max_s = np.percentile(stft_abs, 99) + 1e-6
    stft_norm = np.uint8(np.clip(255 * (stft_abs / v_max_s), 0, 255))
    s_img = Image.fromarray(stft_norm).convert('RGB').resize((224, 224), Image.LANCZOS)
    
    # 支路 B: CWT 生成
    widths = np.arange(1, 65)
    cwtmatr, _ = pywt.cwt(sig, widths, 'cmor1.5-1.0')
    cwt_abs = np.abs(cwtmatr)
    v_max_c = np.percentile(cwt_abs, 99) + 1e-6
    cwt_norm = np.uint8(np.clip(255 * (cwt_abs / v_max_c), 0, 255))
    c_img = Image.fromarray(cwt_norm).convert('RGB').resize((224, 224), Image.LANCZOS)
    
    return s_img, c_img

def robust_read_csv(file_path):
    # 自动识别 Tab/逗号分隔符
    df = pd.read_csv(file_path, skiprows=16, header=None, usecols=[0], 
                     sep=None, engine='python', on_bad_lines='skip')
    return df.iloc[:, 0].values.astype(np.float32)

# 创建文件夹结构
for mode in ['stft', 'cwt']:
    for split in ['train_30', 'test_30', 'test_cross_20']:
        for cat in CATS:
            os.makedirs(os.path.join(OUTPUT_ROOT, mode, split, cat), exist_ok=True)

# --- 3. 执行物理隔离生成 ---
print("🚀 启动双路特征同步生成任务（修复 NameError 版）...")

for cat in CATS:
    cat_path = os.path.join(SOURCE_DIR, cat)
    files = os.listdir(cat_path)
    file_30 = [f for f in files if '30' in f][0]
    file_20 = [f for f in files if '20' in f][0]
    
    # --- 处理 30Hz 数据 (80/20 分割) ---
    data_30 = robust_read_csv(os.path.join(cat_path, file_30))
    split_idx = int(len(data_30) * 0.8)
    
    # ✅ 关键：在此处定义 start_offset，确保它在两个循环中都能被找到
    start_offset = split_idx // 1024 
    
    # 1. 训练段
    train_sig = data_30[:split_idx]
    for i in range(0, len(train_sig) - 1024, 1024):
        s, c = signal_to_dual_imgs(train_sig[i : i+1024])
        fname = f"idx_{i//1024}.png"
        s.save(os.path.join(OUTPUT_ROOT, 'stft', 'train_30', cat, fname))
        c.save(os.path.join(OUTPUT_ROOT, 'cwt', 'train_30', cat, fname))
        
    # 2. 同工况测试段 (绝对索引逻辑)
    test_sig = data_30[split_idx:]
    for i in range(0, len(test_sig) - 1024, 1024):
        s, c = signal_to_dual_imgs(test_sig[i : i+1024])
        # ✅ 使用上面定义的 start_offset 累加索引
        fname = f"idx_{start_offset + i//1024}.png" 
        s.save(os.path.join(OUTPUT_ROOT, 'stft', 'test_30', cat, fname))
        c.save(os.path.join(OUTPUT_ROOT, 'cwt', 'test_30', cat, fname))

    # --- 处理 20Hz 数据 (跨工况验证) ---
    data_20 = robust_read_csv(os.path.join(cat_path, file_20))
    for i in range(0, len(data_20) - 1024, 1024):
        s, c = signal_to_dual_imgs(data_20[i : i+1024])
        fname = f"idx_{i//1024}.png"
        s.save(os.path.join(OUTPUT_ROOT, 'stft', 'test_cross_20', cat, fname))
        c.save(os.path.join(OUTPUT_ROOT, 'cwt', 'test_cross_20', cat, fname))
    
    print(f" ✅ 类别 {cat.upper()} 处理完毕：物理隔离成功")

print(f"\n✨ 数据集已准备就绪：{OUTPUT_ROOT}")