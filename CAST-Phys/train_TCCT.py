import os
import re
import random
import numpy as np
import pandas as pd
import pywt
import time
import torch
import torch.nn as nn
import torch.optim as optim
from models.feature_fusion import Decision_Fusion
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, matthews_corrcoef
)

import torch.nn.functional as F


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- Seed ----------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_global_mean_std(file_paths, channels=["Iris_X", "Iris_Y", "Ear", "rppg"], max_len=1800):
    sums = {ch: 0.0 for ch in channels}
    sq_sums = {ch: 0.0 for ch in channels}
    counts = {ch: 0 for ch in channels}

    for fp in file_paths:
        df = pd.read_csv(fp, usecols=channels)
        for ch in channels:
            x = df[ch].values.astype(np.float32)[:max_len]
            x = x[~np.isnan(x)]
            if len(x) > 0:
                sums[ch] += x.sum()
                sq_sums[ch] += (x**2).sum()
                counts[ch] += len(x)

    stats = {}
    for ch in channels:
        if counts[ch] > 0:
            mean = sums[ch] / counts[ch]
            std = np.sqrt(sq_sums[ch]/counts[ch] - mean**2 + 1e-6)
        else:
            mean = 0.0
            std = 1.0
        stats[ch] = (mean, std)
    return stats


# ---------------- Subject ID ----------------
def extract_subject_id(filename: str):
    # 尝试匹配新格式: fold_X_subject_XXX_QX_X.csv
    m = re.search(r"subject_(\d+)", filename, flags=re.IGNORECASE)
    if m:
        return f"S{int(m.group(1))}"


# ---------------- Datasets ----------------

class DualSignalDatasetZscore(Dataset):
    def __init__(self, file_paths, labels, stats, max_len=280, training=True):
        self.file_paths = file_paths
        self.labels = labels
        self.stats = stats
        self.max_len = max_len
        self.training = training
        
    def _truncate_or_pad(self,x,channel=None):
        x = x[:self.max_len]
        if len(x) < self.max_len:
            if channel == "rppg" and len(x) > 1600:  # 有足够数据进行插值

                x_interp = np.interp(
                    np.linspace(0, len(x)-1, self.max_len),
                    np.arange(len(x)),
                    x
                )
                return x_interp.astype(np.float32)
            else:
                pad = np.zeros(self.max_len - len(x), dtype=np.float32)
                return np.concatenate([x, pad])
        return x.astype(np.float32)

    def _augment(self, x):

        if not self.training:
            return x

        # 1. (Adding Gaussian Noise)
        if random.random() < 0.5:
            noise = np.random.normal(0, 0.01, x.shape).astype(np.float32)
            x = x + noise

        # 2. (Random Scaling) - 模拟传感器增益差异
        if random.random() < 0.5:
            scaling_factor = np.random.uniform(0.9, 1.1)
            x = x * scaling_factor


        if random.random() < 0.5:
            shift = np.random.randint(-50, 50)  
            x = np.roll(x, shift)

        return x
    def _normalize(self, x, channel):
        mean, std = self.stats[channel]
        return (x - mean) / std

    def _cwt(self, signal, channel):
        fs = 60
        wavelet = "morl"
        freq_config = {
            "Iris_X": np.linspace(0.3, 4.0, 16),
            "Iris_Y": np.linspace(0.5, 4.0, 16),
            "Ear":    np.linspace(4.0, 6.0, 16)
        }
        freqs = freq_config[channel]
        scales = pywt.central_frequency(wavelet) * fs / freqs
        coeffs, _ = pywt.cwt(signal, scales, wavelet, sampling_period=1/fs)
        tf_img = np.log1p(np.abs(coeffs))
        return torch.tensor(tf_img, dtype=torch.float32).unsqueeze(0)  # [1,F,T]

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        filename = os.path.basename(file_path)   
        df = pd.read_csv(file_path, usecols=["Iris_X", "Iris_Y","Ear","rppg","Pitch","Yaw","Roll","Translation X","Translation Y","Translation Z"])

        iris_x = df["Iris_X"].values.astype(np.float32)
        iris_y = df["Iris_Y"].values.astype(np.float32)
        ear = df["Ear"].values.astype(np.float32)
        rppg = df["rppg"].values.astype(np.float32)
        pitch = df["Pitch"].values.astype(np.float32)
        yaw = df["Yaw"].values.astype(np.float32)
        roll = df["Roll"].values.astype(np.float32)
        trans_x = df["Translation X"].values.astype(np.float32)
        trans_y = df["Translation Y"].values.astype(np.float32)
        trans_z = df["Translation Z"].values.astype(np.float32)
        iris_x = self._truncate_or_pad(iris_x,"Iris_X")
        iris_y = self._truncate_or_pad(iris_y,"Iris_Y")
        ear = self._truncate_or_pad(ear,"Ear")
        rppg = self._truncate_or_pad(rppg,"rppg")
        pitch = self._truncate_or_pad(pitch,"Pitch")
        yaw = self._truncate_or_pad(yaw,"Yaw")
        roll = self._truncate_or_pad(roll,"Roll")
        trans_x = self._truncate_or_pad(trans_x,"Translation X")
        trans_y = self._truncate_or_pad(trans_y,"Translation Y")
        trans_z = self._truncate_or_pad(trans_z,"Translation Z")
        rppg_raw = rppg.copy()
        
        iris_x = self._normalize(iris_x, "Iris_X")
        iris_y = self._normalize(iris_y, "Iris_Y")
        ear =  self._normalize(ear, "Ear")
        rppg = self._normalize(rppg,"rppg")
        pitch = self._normalize(pitch, "Pitch")
        yaw = self._normalize(yaw, "Yaw")
        roll = self._normalize(roll, "Roll")
        trans_x = self._normalize(trans_x, "Translation X")
        trans_y = self._normalize(trans_y, "Translation Y")
        trans_z = self._normalize(trans_z, "Translation Z")
        iris_x = self._augment(iris_x)
        iris_y = self._augment(iris_y)
        ear = self._augment(ear)
        pitch = self._augment(pitch)
        yaw = self._augment(yaw)
        roll = self._augment(roll)
        trans_x = self._augment(trans_x)
        trans_y = self._augment(trans_y)
        trans_z = self._augment(trans_z)
        x_time = np.stack([iris_x, iris_y, ear, pitch, yaw, roll, trans_x, trans_y, trans_z], axis=0)
        # ---------- FFT ----------
        fft_signal = np.fft.rfft(rppg_raw, axis=0)   # [T/2+1], 复数
        fft_signal = np.abs(fft_signal).astype(np.float32)  # 幅值谱
        fft_signal = np.log1p(fft_signal)

        #  tensor [1, T]
        rppg_tensor = torch.tensor(rppg[np.newaxis, :], dtype=torch.float32)       # [1, T]
        x_time_tensor = torch.tensor(x_time, dtype=torch.float32)   # [9, T]
        TS_input = torch.cat([rppg_tensor, x_time_tensor], dim=0)  # [10, T]
        TS_input = TS_input.unsqueeze(0)  # [1, 10, T]
        # ---------- Time-Frequency (CWT) ----------
        tf_x = self._cwt(iris_x, "Iris_X")
        tf_y = self._cwt(iris_y, "Iris_Y")
        tf_ear = self._cwt(ear, "Ear")
        TF_input = torch.cat([tf_x, tf_y, tf_ear], dim=0)

        return TF_input, TS_input, torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.file_paths)





# ---------------- Metrics ----------------
def compute_metrics(labels, preds, probs):
    #  macro average 
    precision = precision_score(labels, preds, average='macro', zero_division=0)
    recall = recall_score(labels, preds, average='macro', zero_division=0)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    try:
        #  multi_class 
        auc_score = roc_auc_score(labels, probs, multi_class='ovr') if len(set(labels)) > 1 else 0.0
    except:
        auc_score = 0.0
    mcc = matthews_corrcoef(labels, preds) if len(set(preds)) > 1 else 0.0
    return precision, recall, f1, auc_score, mcc


# ---------------- Main Training Loop (改进版) ----------------
if __name__ == "__main__":
    set_seed(42)

    batch_size = 32
    n_epochs = 60
    num_classes = 3
    data_dir = r"D:\BaiduNetdiskDownload\cast-file\allfiles"
    label_path = r"D:\BaiduNetdiskDownload\cast-file\label.csv"
    # ---------- Collect files ----------
    all_files = []
    min_rppg_length = 280  # 设置 rppg 最小长度阈值
    
    # 读取标签文件
    label_df = pd.read_csv(label_path)
    label_dict = dict(zip(label_df["id"], label_df["valence"]))
    
    # 处理所有文件
    for fn in os.listdir(data_dir):
        if fn.lower().endswith(".csv"):
            file_path = os.path.join(data_dir, fn)
            try:
                df = pd.read_csv(file_path, usecols=["rppg"])
                rppg_length = len(df["rppg"].dropna())
                if rppg_length >= min_rppg_length:
                    sid = extract_subject_id(fn)
                    # 从文件名提取id（去除.csv后缀）
                    file_id = fn[:-4]  # 去除.csv后缀
                    # 从label_dict获取valence标签，默认为0
                    valence = label_dict.get(file_id, 0)
                    # 将valence转换为三分类标签：negative(-2,-1)=0, neutral(0)=1, positive(1,2)=2
                    if valence <= -1:
                        label = 0  # negative
                    elif valence == 0:
                        label = 1  # neutral
                    else:  # valence >= 1
                        label = 2  # positive
                    all_files.append((sid, file_path, label))
                else:
                    print(f"[INFO] Skipping {fn} (rppg length: {rppg_length} < {min_rppg_length})")
            except Exception as e:
                print(f"[WARN] Error reading {fn}: {e}")

    subjects = sorted(list(set([x[0] for x in all_files])))

    # ---------- KFold ----------
    kf = KFold(n_splits=6, shuffle=True, random_state=42)
    fold = 0

    tprs = []
    aucs = []
    all_fpr = np.linspace(0, 1, 100)

    
    # 用于存储每折 best epoch 的 val labels 和 probs
    fold_val_labels_list = []
    fold_val_probs_list = []
    all_val_labels_total = []
    all_val_probs_total = []



    for train_idx, test_idx in kf.split(subjects):
        fold += 1
        train_sids = [subjects[i] for i in train_idx]
        test_sids  = [subjects[i] for i in test_idx]

        train_list = [(p,l) for s,p,l in all_files if s in train_sids]
        test_list  = [(p,l) for s,p,l in all_files if s in test_sids]

        train_paths, train_labels = zip(*train_list)
        test_paths, test_labels = zip(*test_list)
        
        # ---------- 统计训练集全局均值和标准差 ----------
        stats = compute_global_mean_std(train_paths, channels=["Iris_X","Iris_Y","Ear","rppg","Pitch","Yaw","Roll","Translation X","Translation Y","Translation Z"])

        train_dataset = DualSignalDatasetZscore(train_paths, train_labels, stats=stats, training=True)
        val_dataset   = DualSignalDatasetZscore(test_paths, test_labels, stats=stats, training=False)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


        # ---------- Model ----------
        model = Decision_Fusion(n_classes=num_classes).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()
        


        best_val_loss = float("inf")

        for epoch in range(n_epochs):
            # ---------- Train ----------
            model.train()
            train_loss = 0.0

            for TF_input, TS_input, labels in train_loader:
                TF_input = TF_input.to(device)
                TS_input = TS_input.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                out = model(TS_input, TF_input)    
                loss = criterion(out, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)

            # ---------- Validation ----------
            model.eval()
            val_loss = 0.0
            correct, total = 0, 0
            start_time = time.time()
            n_infer_samples = 0
            val_probs, val_labels, val_preds = [], [], []

            with torch.no_grad():
                for TF_input, TS_input, labels in val_loader:
                    TF_input = TF_input.to(device)
                    TS_input = TS_input.to(device)
                    labels = labels.to(device)

                    out = model(TS_input, TF_input)
                    loss = criterion(out, labels)
                    val_loss += loss.item()

                    probs = torch.softmax(out, dim=1)
                    _, preds = out.max(1)

                    correct += preds.eq(labels).sum().item()
                    total += labels.size(0)
                    n_infer_samples += labels.size(0)
                    val_probs.extend(probs.cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
                    val_preds.extend(preds.cpu().numpy())

            val_loss /= len(val_loader)
            val_acc = 100.*correct/total
            precision, recall, f1, auc_score, mcc = compute_metrics(val_labels, val_preds, val_probs)
            end_time = time.time()
            inference_time = end_time - start_time
            avg_time_per_sample = inference_time / n_infer_samples if n_infer_samples > 0 else 0.0
            fps = n_infer_samples / inference_time if inference_time > 0 else 0.0
            print(f"Fold {fold} Epoch {epoch+1:02d} | "
                  f"Train {train_loss:.4f} | Val {val_loss:.4f} | "
                  f"Acc {val_acc:.2f}% | F1 {f1:.4f}| precision {precision:.4f}| recall {recall:.4f} | AUC {auc_score:.4f}")
            print(
                f"Inference Time: {inference_time:.4f} s, Avg/sample: {avg_time_per_sample:.6f} s, Throughput (FPS): {fps:.2f}")
            

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), f"best_fusion_fold{fold}.pth")
                print(f"Best model saved for Fold {fold} with Val Loss={best_val_loss:.4f}")
        all_val_labels_total.extend(val_labels)
        all_val_probs_total.extend(val_probs)

    # ---------- Overall ROC ----------
    fpr, tpr, _ = roc_curve(all_val_labels_total, all_val_probs_total)
    roc_auc = auc(fpr, tpr)
    print(f"Overall ROC AUC across folds: {roc_auc:.4f}")
