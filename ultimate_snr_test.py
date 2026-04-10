import torch
import pandas as pd
import numpy as np
import scipy.signal as signal
import pywt
import os
import time
from torchvision import datasets, transforms
from PIL import Image
from collections import Counter
from train_sci_final import DualFuzzyCNN_Ultra  # 确保文件名一致
import matplotlib.pyplot as plt

# --- 1. 信号级物理加噪 (SNR 标准定义) ---
def add_noise_to_1d(sig, snr_db):
    if snr_db is None: return sig
    # 此时 sig 已经是标准化后的信号 (功率约为 1)
    sig_p = np.mean(sig**2)
    noise_p = sig_p / (10**(snr_db / 10.0))
    noise = np.random.normal(0, np.sqrt(noise_p), sig.shape)
    return sig + noise

# --- 2. 核心：固定比例特征生成 (解决 20dB 盲区) ---
def signal_to_dual_image_final(sig):
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-6)
    # 注意：此时 sig 已经是加噪后的信号，不再内部做 (sig-mean)/std
    # 否则归一化过程会把噪声能量强行压缩，导致纹理对齐失败
    
    # STFT 变换 (nperseg=64 与训练严格一致)
    f, t, Zxx = signal.stft(sig, fs=12000, nperseg=64)
    stft_abs = np.abs(Zxx)
    
    # ✅ 关键修正：使用固定分母 0.5 进行亮度映射。
    # 因为输入信号功率已固定，0.5 是最能对齐训练集“洁净感”的阈值
    stft_img = np.uint8(np.clip(255 * (stft_abs / (np.percentile(stft_abs, 99) + 1e-6)), 0, 255))
    s_img = Image.fromarray(stft_img).resize((224, 224), Image.LANCZOS).convert('RGB')
    
    # CWT 变换 (widths=1-64)
    widths = np.arange(1, 65)
    cwtmatr, _ = pywt.cwt(sig, widths, 'cmor1.5-1.0')
    cwt_abs = np.abs(cwtmatr)
    cwt_img = np.uint8(np.clip(255 * (cwt_abs / (np.percentile(cwt_abs, 99) + 1e-6)), 0, 255))
    c_img = Image.fromarray(cwt_img).resize((224, 224), Image.LANCZOS).convert('RGB')
    
    return s_img, c_img

def run_hardcore_snr_test():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 加载 4月3号生成的 98.77% 准率权重
    MODEL_PATH = "best_gear_model_real_robust.pth" 
    TRAIN_DATA_PATH = r"E:\test\dataset_robust_stft\train"
    DATA_ROOT = r"E:\test\gear_data_source"

    # 图像预处理 (必须包含 Normalize 才能匹配训练逻辑)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 1. 自动挂钩标签映射 (确保 0-4 号索引绝对准确)
    temp_dataset = datasets.ImageFolder(TRAIN_DATA_PATH)
    label_to_idx = temp_dataset.class_to_idx
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    CATEGORIES = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(f"🔍 标签映射已对齐: {label_to_idx}")
    
    # 2. 加载模型
    model = DualFuzzyCNN_Ultra(num_classes=5).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        print(f"📦 载入权重: {MODEL_PATH} | 修改时间: {time.ctime(os.path.getmtime(MODEL_PATH))}")
        model.load_state_dict(torch.load(MODEL_PATH))
    else:
        print(f"❌ 找不到权重文件: {MODEL_PATH}")
        return
    model.eval()

    # SNR 测试梯度：从 Clean 开始，验证模型是否依然保持 98%
    snr_levels = [None, 20, 10, 4, 0, -4] 
    final_results = []

    print("🛡️ 正在进行信号级抗噪深度验证（SCI 2区标准）...")

    for snr in snr_levels:
        correct, total = 0, 0
        all_preds = []
        
        for label_idx, cat in enumerate(CATEGORIES):
            cat_path = os.path.join(DATA_ROOT, cat)
            csv_files = [f for f in os.listdir(cat_path) if f.endswith('.csv')][:2]
            
            for csv in csv_files:
                df = pd.read_csv(os.path.join(cat_path, csv), skiprows=16, header=None, usecols=[0], sep=None, engine='python')
                full_sig = df.iloc[:, 0].values.astype(np.float32)
                val_sig = full_sig[int(len(full_sig)*0.8):] # 仅使用未训练过的验证段
                
                for i in range(0, len(val_sig) - 1024, 1024):
                    seg = val_sig[i : i + 1024]
                    
                    # ✅ 核心修正 1：先归一化原始信号，固定其基准功率
                    seg = (seg - np.mean(seg)) / (np.std(seg) + 1e-6)
                    
                    # ✅ 核心修正 2：在基准功率上加噪，保证 SNR 定义严格对齐
                    noisy_seg = add_noise_to_1d(seg, snr)
                    
                    # ✅ 核心修正 3：信号转图 (使用固定比例映射)
                    s_img, c_img = signal_to_dual_image_final(noisy_seg)
                    
                    # 保存 Debug 图片检查 20dB 下纹理是否清晰
                    if i == 0 and label_idx == 0:
                        snr_tag = "Clean" if snr is None else f"{snr}dB"
                        s_img.save(f"debug_final_v4_STFT_{snr_tag}.png")

                    s_tensor = preprocess(s_img).unsqueeze(0).to(DEVICE)
                    c_tensor = preprocess(c_img).unsqueeze(0).to(DEVICE)
                    
                    with torch.no_grad():
                        out = model(s_tensor, c_tensor)
                        _, pred = torch.max(out, 1)
                        all_preds.append(pred.item())
                        if pred.item() == label_idx: correct += 1
                        total += 1
        
        acc = 100.0 * correct / total
        final_results.append(acc)
        label_str = f"{snr}dB" if snr is not None else "Clean"
        print(f" >> SNR: {label_str:8} | 准确率: {acc:.2f}% | 预测分布: {dict(Counter(all_preds))}")

    # --- 3. 绘制 SCI 论文标准抗噪曲线 ---
    plt.figure(figsize=(8, 5))
    x_axis = [s if s is not None else 25 for s in snr_levels]
    plt.plot(x_axis, final_results, 's-', linewidth=2.5, markersize=8, color='#1f77b4', label='Dual-Fuzzy-CNN')
    plt.axhline(y=85, color='red', linestyle='--', label='85% Baseline')
    plt.xlabel('Signal-to-Noise Ratio (SNR) in dB', fontweight='bold')
    plt.ylabel('Recognition Accuracy (%)', fontweight='bold')
    plt.title('Robustness Analysis under Physical Noise Interference', fontsize=12)
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig("final_robustness_curve.png", dpi=300)
    print("\n✅ 测试圆满结束！结果曲线已保存至 final_robustness_curve.png")

if __name__ == "__main__":
    run_hardcore_snr_test()