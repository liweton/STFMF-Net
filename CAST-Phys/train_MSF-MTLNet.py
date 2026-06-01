import os
import re
import random
import numpy as np
import pandas as pd
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from models.MSF_MTLNet import MSF_MTLNet
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, matthews_corrcoef, confusion_matrix
)
import seaborn as sns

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

def compute_global_mean_std(file_paths, channels=["rppg"], max_len=1100):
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
    # # 尝试匹配旧格式: S001 或 S1
    # m = re.search(r"S0*(\d+)", filename, flags=re.IGNORECASE)
    # if m:
    #     return f"S{int(m.group(1))}"
    # else:
    #     raise ValueError(f"Cannot parse subject id from {filename}")


# ---------------- Datasets ----------------
class RPPGDataset(Dataset):
    def __init__(self, file_paths, labels, stats, max_len=1100, training=True):
        self.file_paths = file_paths
        self.labels = labels
        self.stats = stats
        self.max_len = max_len
        self.training = training

    def _truncate_or_pad(self, x):
        x = x[:self.max_len]
        if len(x) < self.max_len:
            pad = np.zeros(self.max_len - len(x), dtype=np.float32)
            return np.concatenate([x, pad])
        return x.astype(np.float32)

    def _augment(self, x):
        if not self.training:
            return x
        if random.random() < 0.5:
            noise = np.random.normal(0, 0.01, x.shape).astype(np.float32)
            x = x + noise
        if random.random() < 0.5:
            scaling_factor = np.random.uniform(0.9, 1.1)
            x = x * scaling_factor
        if random.random() < 0.5:
            shift = np.random.randint(-50, 50)
            x = np.roll(x, shift)
        return x

    def _normalize(self, x):
        mean, std = self.stats["rppg"]
        if std == 0:
            return x - mean
        normalized = (x - mean) / std
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=-1.0)
        return normalized

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        df = pd.read_csv(file_path, usecols=["rppg"])
        rppg = df["rppg"].values.astype(np.float32)
        rppg = self._truncate_or_pad(rppg)
        rppg = self._normalize(rppg)
        if self.training:
            rppg = self._augment(rppg)
        rppg_tensor = torch.tensor(rppg[np.newaxis, :], dtype=torch.float32)
        rppg_diff1 = np.diff(rppg, prepend=rppg[0])
        rppg_diff2 = np.diff(rppg_diff1, prepend=rppg_diff1[0])
        rppg_diff1 = torch.tensor(rppg_diff1[np.newaxis, :], dtype=torch.float32)
        rppg_diff2 = torch.tensor(rppg_diff2[np.newaxis, :], dtype=torch.float32)
        rppg_tensor = torch.cat([rppg_tensor, rppg_diff1, rppg_diff2], dim=0)
        return rppg_tensor, torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.file_paths)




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
    data_dir = r"D:\BaiduNetdiskDownload\cast-file\allfiles"
    label_path = r"D:\BaiduNetdiskDownload\cast-file\label.csv"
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
        stats = compute_global_mean_std(train_paths, channels=["rppg"])

        train_dataset = RPPGDataset(train_paths, train_labels, stats=stats, training=True)
        val_dataset   = RPPGDataset(test_paths, test_labels, stats=stats, training=False)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


        # ---------- Model ----------
        model = MSF_MTLNet(classes_num=num_classes).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()


        best_val_loss = float("inf")

        for epoch in range(n_epochs):
            # ---------- Train ----------
            model.train()
            train_loss = 0.0

            for rppg_tensor, labels in train_loader:
                rppg_tensor = rppg_tensor.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                out = model(rppg_tensor, net_type="classify")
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
                for rppg_tensor, labels in val_loader:
                    rppg_tensor = rppg_tensor.to(device)
                    labels = labels.to(device)

                    out = model(rppg_tensor, net_type="classify")
                    loss = criterion(out, labels)
                    val_loss += loss.item()

                    probs = torch.softmax(out, dim=1)
                    _, preds = out.max(1)

                    correct += preds.eq(labels).sum().item()
                    total += labels.size(0)
                    n_infer_samples += rppg_tensor.size(0)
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
                torch.save(model.state_dict(), f"best_metastress_fold{fold}.pth")
                print(f"Best model saved for Fold {fold} with Val Loss={best_val_loss:.4f}")
# ---------- 保存每折 best epoch 的预测 ---------- 
        fold_val_labels_list.append(best_fold_val_labels)
        fold_val_probs_list.append(best_fold_val_probs)

# # ================= 所有fold结束 =================

# # ---------- 汇总所有fold ----------
# all_labels = np.concatenate(fold_val_labels_list)
# all_probs  = np.concatenate(fold_val_probs_list)

# # ---------- 概率 → 预测（三分类使用 argmax）----------
# all_preds = np.argmax(all_probs, axis=1)


# # ---------- 混淆矩阵 ----------
# cm = confusion_matrix(all_labels, all_preds)

# # ---------- 绘图 ----------
# fig, ax = plt.subplots(figsize=(8, 6))

# sns.heatmap(
#     cm,
#     annot=True,
#     fmt='d',
#     cmap='Blues',
#     ax=ax,
#     xticklabels=['Class 0', 'Class 1', 'Class 2'],
#     yticklabels=['Class 0', 'Class 1', 'Class 2'],
#     annot_kws={"fontsize":25}
# )
# ax.set_title('Confusion Matrix (Counts)')
# ax.set_xlabel('Predicted Label')
# ax.set_ylabel('True Label')

# plt.tight_layout()

# # ---------- 保存 ----------
# os.makedirs("keshihua", exist_ok=True)
# plt.savefig("keshihua/confusion_matricesvalence40.tif", dpi=300)

# plt.show()



    # ---------- 每折 ROC (多分类) ----------
# # 多分类 ROC 使用 One-vs-Rest 策略
# for val_labels, val_probs in zip(fold_val_labels_list, fold_val_probs_list):
#     # 计算每个类别的 ROC
#     fpr_dict, tpr_dict, roc_auc_dict = {}, {}, {}
#     for i in range(num_classes):
#         fpr_dict[i], tpr_dict[i], _ = roc_curve(val_labels, val_probs[:, i], pos_label=i)
#         roc_auc_dict[i] = auc(fpr_dict[i], tpr_dict[i])
    
#     # 使用 macro-average 计算平均 ROC
#     all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(num_classes)]))
#     mean_tpr = np.zeros_like(all_fpr)
#     for i in range(num_classes):
#         mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
#     mean_tpr /= num_classes
    
#     tpr_interp = np.interp(all_fpr, fpr_dict[0], mean_tpr)
#     tpr_interp[0] = 0.0
#     tprs.append(tpr_interp)
#     roc_auc = auc(all_fpr, mean_tpr)
#     aucs.append(roc_auc)

# # ---------- 平均 ROC ----------
# mean_tpr = np.mean(tprs, axis=0)
# mean_tpr[-1] = 1.0
# mean_auc = auc(all_fpr, mean_tpr)
# std_tpr = np.std(tprs, axis=0)

# # ---------- 保存到 CSV ----------
# roc_df = pd.DataFrame({
#     "FPR": all_fpr,
#     "Mean_TPR": mean_tpr,
#     "Std_TPR": std_tpr
# })
# roc_df.to_csv("xiaorongshiyan/12full10fold_mean_ROC.csv", index=False)
# print("Mean ROC data saved as T10fold_mean_ROC.csv")

# # ---------- 绘图 ----------
# plt.figure(figsize=(8,6))
# plt.plot(all_fpr, mean_tpr, color='b', lw=2,
#          label=r'Mean ROC (AUC = %0.4f)' % (mean_auc))
# plt.fill_between(all_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr,
#                  color='grey', alpha=0.2, label=r'± 1 std. dev.')
# plt.plot([0,1], [0,1], linestyle='--', color='r', lw=2, label='Chance')
# plt.xlim([0,1])
# plt.ylim([0,1.05])
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title('10-Fold Cross-Validation Mean ROC')
# plt.legend(loc='lower right')
# plt.grid(True)
# plt.savefig("xiaorongshiyan/12full10fold_mean_ROC.png", dpi=300)
# plt.show()


