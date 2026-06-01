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
import matplotlib.pyplot as plt
# from jiont import HybridFusionNet
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, matthews_corrcoef
)

import torch.nn.functional as F

# 加载手工特征
HAND_FEATURES_CSV = '../HAND_FEATURE/featurescast.csv'
hand_features_df = pd.read_csv(HAND_FEATURES_CSV)
# 创建文件名到手工特征的映射
hand_features_map = {}
for _, row in hand_features_df.iterrows():
    filename = row['filename']
    # 提取手工特征列（排除 subject, filename）
    features = row.drop(['subject', 'filename']).values.astype(np.float32)
    hand_features_map[filename] = features

# 获取手工特征列名
hand_feature_columns = [col for col in hand_features_df.columns if col not in ['subject', 'filename']]
hand_feature_dim = len(hand_feature_columns)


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

def compute_hand_features_stats(file_paths):
    all_features = []
    for fp in file_paths:
        filename = os.path.basename(fp)
        if filename in hand_features_map:
            features = hand_features_map[filename]
            if not np.isnan(features).any():
                all_features.append(features)

    if len(all_features) == 0:
        return np.zeros(hand_feature_dim), np.ones(hand_feature_dim)

    all_features = np.array(all_features)
    mean = all_features.mean(axis=0)
    std = all_features.std(axis=0) + 1e-6
    return mean, std


# ---------------- Subject ID ----------------
def extract_subject_id(filename: str):
    # 尝试匹配新格式: fold_X_subject_XXX_QX_X.csv
    m = re.search(r"subject_(\d+)", filename, flags=re.IGNORECASE)
    if m:
        return f"S{int(m.group(1))}"


# ---------------- Datasets ----------------
# ---------------- 改进版 Dataset ----------------
class DualSignalDatasetZscore(Dataset):
    def __init__(self, file_paths, labels, stats, hand_stats=None, max_len=1800, training=True):
        self.file_paths = file_paths
        self.labels = labels
        self.stats = stats 
        self.hand_stats = hand_stats  # (mean, std) for hand features
        self.max_len = max_len
        self.training = training
        
    def _truncate_or_pad(self,x,channel=None):
        x = x[:self.max_len]
        if len(x) < self.max_len:
            if channel == "rppg" and len(x) > 1600:  # 有足够数据进行插值
                # 使用线性插值填充
                x_interp = np.interp(
                    np.linspace(0, len(x)-1, self.max_len),
                    np.arange(len(x)),
                    x
                )
                return x_interp.astype(np.float32)
            else:
                # 其他信号或 rppg 太短时使用 0 填充
                pad = np.zeros(self.max_len - len(x), dtype=np.float32)
                return np.concatenate([x, pad])
        return x.astype(np.float32)

    def _augment(self, x):
        """
        时域数据增强组合
        """
        if not self.training:
            return x

        # 1. 随机高斯噪声 (Adding Gaussian Noise)
        if random.random() < 0.5:
            noise = np.random.normal(0, 0.01, x.shape).astype(np.float32)
            x = x + noise

        # 2. 随机缩放 (Random Scaling) - 模拟传感器增益差异
        if random.random() < 0.5:
            scaling_factor = np.random.uniform(0.9, 1.1)
            x = x * scaling_factor

        # 3. 随机时间平移 (Random Time Shift) - 提高模型对位置的不敏感度
        # 这种平移在信号处理中非常有效，能防止模型死记波形的绝对位置
        if random.random() < 0.5:
            shift = np.random.randint(-50, 50)  # 在正负50个采样点间平移
            x = np.roll(x, shift)

        return x
    def _normalize(self, x, channel):
        mean, std = self.stats[channel]
        if std == 0:
            return x - mean
        normalized = (x - mean) / std
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=-1.0)
        return normalized

    def _normalize_hand_features(self, features):
        if self.hand_stats is not None:
            mean, std = self.hand_stats
            return (features - mean) / std
        return features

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
        filename = os.path.basename(file_path)   # ✅ 补上
        df = pd.read_csv(file_path, usecols=["Iris_X", "Iris_Y","Ear","rppg"])

        # 时间域信号
        iris_x = df["Iris_X"].values.astype(np.float32)
        iris_y = df["Iris_Y"].values.astype(np.float32)
        ear = df["Ear"].values.astype(np.float32)
        rppg = df["rppg"].values.astype(np.float32)
        iris_x = self._truncate_or_pad(iris_x,"Iris_X")
        iris_y = self._truncate_or_pad(iris_y,"Iris_Y")
        ear = self._truncate_or_pad(ear,"Ear")
        rppg = self._truncate_or_pad(rppg,"rppg")
        
        # 归一化
        iris_x = self._normalize(iris_x, "Iris_X")
        iris_y = self._normalize(iris_y, "Iris_Y")
        ear =  self._normalize(ear, "Ear")
        rppg = self._normalize(rppg,"rppg")
        # 时频域信号
        tf_x = self._cwt(iris_x, "Iris_X")
        tf_y = self._cwt(iris_y, "Iris_Y")
        tf_ear = self._cwt(ear, "Ear")
        iris_x = self._augment(iris_x)
        iris_y = self._augment(iris_y)
        ear = self._augment(ear)
        x_time = np.stack([iris_x, iris_y, ear], axis=0)
        # ---------- FFT ----------
        rppg = np.nan_to_num(rppg, nan=0.0)
        fft_signal = np.fft.rfft(rppg, axis=0)
        fft_signal = np.abs(fft_signal).astype(np.float32)
        fft_signal = np.log1p(fft_signal)

        # 加载和处理手工特征
        hand_features = np.zeros(hand_feature_dim, dtype=np.float32)
        if filename in hand_features_map:
            hand_features = hand_features_map[filename]
            hand_features = self._normalize_hand_features(hand_features)

        # 转为 tensor [1, T]
        rppg_tensor = torch.tensor(rppg[np.newaxis, :], dtype=torch.float32)       # 时域
        fft_tensor = torch.tensor(fft_signal[np.newaxis, :], dtype=torch.float32)   # 频域
        hand_features_tensor = torch.tensor(hand_features, dtype=torch.float32)     # 手工特征

        return torch.tensor(x_time, dtype=torch.float32), tf_x, tf_y, tf_ear, rppg_tensor, fft_tensor, hand_features_tensor, torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.file_paths)




# ---------------- Models ----------------
class Simple1DCNN(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.ReLU(),

            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):
        x = self.conv(x)
        return x.squeeze(-1)



class TimeDomainEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Simple1DCNN(1)

    def forward(self, x):
        x1 = x[:,0:1,:]
        x2 = x[:,1:2,:]
        x3 = x[:,2:3,:]
        f1 = self.encoder(x1)
        f2 = self.encoder(x2)
        f3 = self.encoder(x3)
        return torch.stack([f1, f2, f3], dim=1)  # [B,3,32]


class TF_ConvModule(nn.Module):
    def __init__(self, num_channels=1):
        super().__init__()

        # 1️⃣ 时间卷积
        self.block1 = nn.Sequential(
            nn.Conv2d(num_channels, 32, kernel_size=(1, 51), padding=(0, 25)),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.Dropout2d(p=0.3)
        )

        # 2️⃣ 频率卷积 + 注意力
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(64),
            nn.ELU(),
        )

        # 3️⃣ TF 融合 + 注意力
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=(3, 25), padding=(1, 12)),
            nn.BatchNorm2d(64),
            nn.ELU(),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        x = self.block1(x)

        x = self.block2(x)
       

        x = self.block3(x)

        x = self.gap(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return x


class TFEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TF_ConvModule(num_channels=1)
        
    def forward(self, tf_x, tf_y, tf_ear):
        z_x = self.encoder(tf_x)
        z_y = self.encoder(tf_y)
        z_z = self.encoder(tf_ear)
        return torch.stack([z_x, z_y, z_z], dim=1)  # [B,3,32]

class DualSignalCNNFusion(nn.Module):
    """
    rppg + rppg
    """
    def __init__(self):
        super().__init__()

        self.encoder = Simple1DCNN(in_channels=1)
        
    def forward(self, time_signal, freq_signal):
        """
        time_signal: [B, 1, T_time]
        freq_signal: [B, 1, T_freq]
        """
        # Encode time domain signal
        f_time = self.encoder(time_signal)   # [B, 32]
        
        # Encode frequency domain signal
        f_freq = self.encoder(freq_signal)   # [B, 32]
        
        feat = torch.stack([f_time, f_freq], dim=1) # [B, 2, 32]

        return feat


class GatedFusionNet(nn.Module):
    def __init__(self, num_classes, hand_feature_dim=0):
        super().__init__()

        # -------- Encoders (保持不变) --------
        self.time_encoder = TimeDomainEncoder()  # -> [B, 3, 32]
        self.tf_encoder = TFEncoder()  # -> [B, 3, 32]
        self.rppg_encoder = DualSignalCNNFusion()  # -> [B, 2, 32]
        
        # -------- 手工特征处理 --------
        self.hand_feature_dim = hand_feature_dim
        if hand_feature_dim > 0:
            # 为手工特征添加一个全连接层，将其映射到与其他模态相同的维度
            self.hand_feature_proj = nn.Sequential(
                nn.Linear(hand_feature_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.3)
            )

        self.feat_dim = 64

        # -------- 替换为高级融合模块 --------
        # input_dim 是每个模态的特征维度 (32)
        # hidden_dim 是计算注意力时的投影空间维度
        # self.fusion_layer = HybridFusionNet(input_dim=64, hidden_dim=128)

        # -------- Fusion FC --------
        self.fusion_fc = nn.Sequential(
            nn.Linear(384, self.feat_dim),  # [B, 256] -> [B, 64]
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # -------- Classifier --------
        self.classifier = nn.Sequential(
            nn.Linear(self.feat_dim,num_classes)
            
        )

    def forward(self, x_time, tf_x, tf_y, tf_ear, rppg_tensor, fft_tensor, hand_features=None):
        # 1. 提取各模态特征
        f_time = self.time_encoder(x_time)
        f_tf = self.tf_encoder(tf_x, tf_y, tf_ear)
        f_rppg = self.rppg_encoder(rppg_tensor, fft_tensor)

        # 2. 将各模态特征展平并拼接
        f_time_flat = f_time.view(f_time.size(0), -1)  # [B, 3*32] -> [B, 96]
        f_tf_flat = f_tf.view(f_tf.size(0), -1)      # [B, 3*32] -> [B, 96]
        # f_rppg_flat = f_rppg.view(f_rppg.size(0), -1) # [B, 2*32] -> [B, 64]

        # 3. 拼接所有模态特征
        fused_features = torch.cat([f_time_flat, f_tf_flat], dim=1)  # [B, 96+96+64] -> [B, 256]

        # 4. 通过全连接层得到最终融合特征
        f_fused = self.fusion_fc(fused_features)  # [B, 256] -> [B, 64]
        out = self.classifier(f_fused)
        return out




# ---------------- Metrics ----------------
def compute_metrics(labels, preds, probs):
    # 使用 macro average 处理多分类问题
    precision = precision_score(labels, preds, average='macro', zero_division=0)
    recall = recall_score(labels, preds, average='macro', zero_division=0)
    f1 = f1_score(labels, preds, average='macro', zero_division=0)
    try:
        # 多分类需要指定 multi_class 参数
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
    data_dir = r"../datasets/allfiles"
    label_path = r"../datasets/label.csv"   
    # ---------- Collect files ----------
    all_files = []
    min_rppg_length = 1100  # 设置 rppg 最小长度阈值
    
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
        stats = compute_global_mean_std(train_paths, channels=["Iris_X","Iris_Y","Ear","rppg"])
        # 计算手工特征的统计量
        hand_stats = compute_hand_features_stats(train_paths)

        train_dataset = DualSignalDatasetZscore(train_paths, train_labels, stats=stats, hand_stats=hand_stats, training=True)
        val_dataset   = DualSignalDatasetZscore(test_paths, test_labels, stats=stats, hand_stats=hand_stats, training=False)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


        # ---------- Model ----------
        # model = FusionNet(num_classes=num_classes).to(device)
        # model = FusionTransformer(num_classes=num_classes).to(device)
        model = GatedFusionNet(num_classes=num_classes, hand_feature_dim=hand_feature_dim).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()


        best_val_loss = float("inf")

        for epoch in range(n_epochs):
            # ---------- Train ----------
            model.train()
            train_loss = 0.0

            for x_time, tf_x, tf_y, tf_ear, rppg_tensor, fft_tensor, hand_features, labels in train_loader:
                x_time = x_time.to(device)
                tf_x = tf_x.to(device)
                tf_y = tf_y.to(device)
                tf_ear = tf_ear.to(device)
                rppg_tensor = rppg_tensor.to(device)
                fft_tensor = fft_tensor.to(device)
                hand_features = hand_features.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                out = model(x_time, tf_x, tf_y, tf_ear, rppg_tensor, fft_tensor, hand_features)    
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
                for x_time, tf_x, tf_y, tf_ear, rppg_tensor, fft_tensor, hand_features, labels in val_loader:
                    x_time = x_time.to(device)
                    tf_x = tf_x.to(device)
                    tf_y = tf_y.to(device)
                    tf_ear = tf_ear.to(device)
                    rppg_tensor = rppg_tensor.to(device)
                    fft_tensor = fft_tensor.to(device)
                    hand_features = hand_features.to(device)
                    labels = labels.to(device)

                    out = model(x_time, tf_x, tf_y, tf_ear, rppg_tensor, fft_tensor, hand_features)
                    loss = criterion(out, labels)
                    val_loss += loss.item()

                    probs = torch.softmax(out, dim=1)
                    _, preds = out.max(1)

                    correct += preds.eq(labels).sum().item()
                    total += labels.size(0)
                    # ✅ 累计推理样本数
                    n_infer_samples += tf_y.size(0)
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
                best_fold_val_labels = np.array(val_labels)
                best_fold_val_probs = np.array(val_probs)
                torch.save(model.state_dict(), f"best_fusion_fold{fold}.pth")
                print(f"Best model saved for Fold {fold} with Val Loss={best_val_loss:.4f}")
# # ---------- 保存每折 best epoch 的预测 ---------- 
#         fold_val_labels_list.append(best_fold_val_labels)
#         fold_val_probs_list.append(best_fold_val_probs)
#     # ---------- 每折 ROC (多分类使用 One-vs-Rest) ----------
# class_colors = ['b', 'g', 'r']
# class_labels = ['Class 0 vs (1+2)', 'Class 1 vs (0+2)', 'Class 2 vs (0+1)']
# mean_tprs = []
# mean_aucs = []

# all_fold_labels = []
# all_fold_probs = []

# for class_idx in range(num_classes):
#     tprs = []
#     aucs = []
    
#     for val_labels, val_probs in zip(fold_val_labels_list, fold_val_probs_list):
#         fpr, tpr, _ = roc_curve(val_labels, val_probs[:, class_idx], pos_label=class_idx)
#         tpr_interp = np.interp(all_fpr, fpr, tpr)
#         tpr_interp[0] = 0.0
#         tprs.append(tpr_interp)
#         roc_auc = auc(fpr, tpr)
#         aucs.append(roc_auc)
    
#     mean_tpr = np.mean(tprs, axis=0)
#     mean_tpr[-1] = 1.0
#     mean_auc = auc(all_fpr, mean_tpr)
#     mean_tprs.append(mean_tpr)
#     mean_aucs.append(mean_auc)
    
#     roc_df = pd.DataFrame({
#         "FPR": all_fpr,
#         "Mean_TPR": mean_tpr,
#         "Std_TPR": np.std(tprs, axis=0)
#     })
#     roc_df.to_csv(f"xiaorongshiyan-cast/ST6fold_mean_ROC_class{class_idx}.csv", index=False)
#     print(f"Mean ROC data for Class {class_idx} saved as ST6fold_mean_ROC_class{class_idx}.csv")

# # 收集所有折的标签和概率用于计算 macro/micro average
# for val_labels, val_probs in zip(fold_val_labels_list, fold_val_probs_list):
#     all_fold_labels.append(val_labels)
#     all_fold_probs.append(val_probs)
# all_fold_labels = np.concatenate(all_fold_labels)
# all_fold_probs = np.concatenate(all_fold_probs)

# # ---------- Macro-average ROC ----------
# macro_tprs = []
# for class_idx in range(num_classes):
#     fpr, tpr, _ = roc_curve(all_fold_labels, all_fold_probs[:, class_idx], pos_label=class_idx)
#     tpr_interp = np.interp(all_fpr, fpr, tpr)
#     tpr_interp[0] = 0.0
#     macro_tprs.append(tpr_interp)
# macro_mean_tpr = np.mean(macro_tprs, axis=0)
# macro_mean_tpr[-1] = 1.0
# macro_auc = auc(all_fpr, macro_mean_tpr)

# # ---------- Micro-average ROC ----------
# from sklearn.preprocessing import label_binarize
# all_fold_labels_bin = label_binarize(all_fold_labels, classes=[0, 1, 2])
# fpr_micro, tpr_micro, _ = roc_curve(all_fold_labels_bin.ravel(), all_fold_probs.ravel())
# tpr_micro_interp = np.interp(all_fpr, fpr_micro, tpr_micro)
# tpr_micro_interp[0] = 0.0
# micro_auc = auc(all_fpr, tpr_micro_interp)

# # ---------- 保存 Macro/Micro average CSV ----------
# macro_df = pd.DataFrame({
#     "FPR": all_fpr,
#     "Mean_TPR": macro_mean_tpr,
#     "AUC": macro_auc
# })
# macro_df.to_csv("xiaorongshiyan-cast/ST6fold_macro_average_ROC.csv", index=False)
# print(f"Macro-average ROC data saved as ST6fold_macro_average_ROC.csv (AUC = {macro_auc:.4f})")

# micro_df = pd.DataFrame({
#     "FPR": all_fpr,
#     "Mean_TPR": tpr_micro_interp,
#     "AUC": micro_auc
# })
# micro_df.to_csv("xiaorongshiyan-cast/ST6fold_micro_average_ROC.csv", index=False)
# print(f"Micro-average ROC data saved as ST6fold_micro_average_ROC.csv (AUC = {micro_auc:.4f})")

# # ---------- 绘图 ----------
# plt.figure(figsize=(10,7))
# for class_idx in range(num_classes):
#     plt.plot(all_fpr, mean_tprs[class_idx], color=class_colors[class_idx], lw=2, linestyle='--',
#              label=f'{class_labels[class_idx]} (AUC = {mean_aucs[class_idx]:.4f})')

# plt.plot(all_fpr, macro_mean_tpr, color='m', lw=3, linestyle='-.',
#          label=f'Macro-average (AUC = {macro_auc:.4f})')
# plt.plot(all_fpr, tpr_micro_interp, color='c', lw=3,
#          label=f'Micro-average (AUC = {micro_auc:.4f})')

# plt.plot([0,1], [0,1], linestyle='--', color='k', lw=2, label='Chance')
# plt.xlim([0,1])
# plt.ylim([0,1.05])
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title('6-Fold Cross-Validation One-vs-Rest ROC with Macro/Micro Average')
# plt.legend(loc='lower right')
# plt.grid(True)
# plt.savefig("xiaorongshiyan-cast/ST6fold_mean_ROC_ovr_avg.png", dpi=300)
# plt.show()


