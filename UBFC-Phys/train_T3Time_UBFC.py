import torch
from torch import optim
import numpy as np
import argparse
import time
import os
import random
import pandas as pd
import torch.nn as nn
import re
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef
from models.T3Time_Classify import TriModalClassifier
import faulthandler

faulthandler.enable()
torch.cuda.empty_cache()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:150"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", help="")
    parser.add_argument("--data_path", type=str, default="ETTm1", help="data path")
    parser.add_argument("--channel", type=int, default=32, help="number of features")
    parser.add_argument("--num_nodes", type=int, default=7, help="number of nodes")
    parser.add_argument("--seq_len", type=int, default=96, help="seq_len")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--dropout_n", type=float, default=0.2, help="dropout rate")
    parser.add_argument("--d_llm", type=int, default=768, help="hidden dimensions")
    parser.add_argument("--e_layer", type=int, default=1, help="layers of transformer encoder")
    parser.add_argument("--d_layer", type=int, default=1, help="layers of transformer decoder")
    parser.add_argument("--head", type=int, default=8, help="heads of attention")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="weight decay rate")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--model_name", type=str, default="gpt2", help="llm")
    parser.add_argument("--epochs", type=int, default=150, help="")
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument("--es_patience", type=int, default=25, help="early stopping patience (no improvement)")    
    parser.add_argument("--early_stop_patience", type=int, default=3, help="stop training if val loss doesn't decrease for N consecutive epochs")
    parser.add_argument("--save", type=str, default="./logs_classify/" + str(time.strftime("%Y-%m-%d-%H-%M-%S")) + "-", help="save path")
    parser.add_argument("--num_classes", type=int, default=2, help="number of classes")
    parser.add_argument("--positive_dir", type=str, default=r"./datasets/T1", help="positive samples directory")
    parser.add_argument("--negative_dir", type=str, default=r"./datasets/T3", help="negative samples directory")
    return parser.parse_args()

def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True
    torch.manual_seed(seed)

def compute_global_mean_std(file_paths, channels, max_len=1800):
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
    m = re.search(r"S0*(\d+)", filename, flags=re.IGNORECASE)
    if m:
        return f"S{int(m.group(1))}"
    else:
        raise ValueError(f"Cannot parse subject id from {filename}")

class TimeSeriesClassifyDataset(Dataset):
    def __init__(self, file_paths, labels, stats, seq_len=96, num_nodes=7, training=True):
        self.file_paths = file_paths
        self.labels = labels
        self.stats = stats
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.training = training
        self.channels = ["Iris_X", "Iris_Y", "Ear", "rppg", "Pitch", "Yaw", "Roll", 
                         "Translation_X", "Translation_Y", "Translation_Z"]
        
    def _truncate_or_pad(self, x):
        x = x[:self.seq_len]
        if len(x) < self.seq_len:
            pad = np.zeros(self.seq_len - len(x), dtype=np.float32)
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
            shift = np.random.randint(-10, 10)
            x = np.roll(x, shift)

        return x

    def _normalize(self, x, channel):
        mean, std = self.stats.get(channel, (0.0, 1.0))
        return (x - mean) / std

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        df = pd.read_csv(file_path, usecols=self.channels)
        
        features = []
        for ch in self.channels[:self.num_nodes]:
            data = df[ch].values.astype(np.float32)
            data = self._truncate_or_pad(data)
            data = self._normalize(data, ch)
            data = self._augment(data)
            features.append(data)
        
        seq_x = np.stack(features, axis=-1)
        
        seq_x_mark = np.zeros((self.seq_len, 2))
        for i in range(self.seq_len):
            seq_x_mark[i, 0] = i / self.seq_len
            seq_x_mark[i, 1] = (i % 24) / 24
        
        embeddings = np.random.randn(768, self.num_nodes).astype(np.float32)
        
        return torch.tensor(seq_x, dtype=torch.float32), torch.tensor(seq_x_mark, dtype=torch.float32), \
               torch.tensor(embeddings, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.file_paths)

# ---------------- Metrics ----------------
def compute_metrics(labels, preds, probs):
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    try:
        auc_score = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0
    except:
        auc_score = 0.0
    mcc = matthews_corrcoef(labels, preds) if len(set(preds)) > 1 else 0.0
    return precision, recall, f1, auc_score, mcc

class trainer:
    def __init__(self, channel, num_nodes, seq_len, dropout_n, d_llm, e_layer, d_layer, 
                 head, lrate, wdecay, device, epochs, num_classes):
        self.model = TriModalClassifier(
            device=device, channel=channel, num_nodes=num_nodes, seq_len=seq_len,
            dropout_n=dropout_n, d_llm=d_llm, e_layer=e_layer, d_layer=d_layer, 
            head=head, num_classes=num_classes
        )
        self.epochs = epochs
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=min(epochs, 50), eta_min=1e-6)
        self.loss = nn.CrossEntropyLoss()
        self.clip = 5
        print("The number of trainable parameters: {}".format(self.model.count_trainable_params()))
        print("The number of parameters: {}".format(self.model.param_num()))

    def train(self, input, mark, embeddings, labels):
        self.model.train()
        self.optimizer.zero_grad()
        logits = self.model(input, mark, embeddings)
        loss = self.loss(logits, labels)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean().item()
        return loss.item(), acc
    
    def eval(self, input, mark, embeddings, labels):
        self.model.eval()
        with torch.no_grad():
            logits = self.model(input, mark, embeddings)
        loss = self.loss(logits, labels)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean().item()
        probs = torch.softmax(logits, dim=1)[:, 1]
        return loss.item(), acc, preds, probs

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_files = []
    min_rppg_length = args.seq_len
    
    for fn in os.listdir(args.positive_dir):
        if fn.lower().endswith(".csv"):
            file_path = os.path.join(args.positive_dir, fn)
            try:
                df = pd.read_csv(file_path, usecols=["rppg"])
                rppg_length = len(df["rppg"].dropna())
                if rppg_length >= min_rppg_length:
                    sid = extract_subject_id(fn)
                    all_files.append((sid, file_path, 1))
                else:
                    print(f"[INFO] Skipping {fn} (rppg length: {rppg_length} < {min_rppg_length})")
            except Exception as e:
                print(f"[WARN] Error reading {fn}: {e}")
    
    for fn in os.listdir(args.negative_dir):
        if fn.lower().endswith(".csv"):
            file_path = os.path.join(args.negative_dir, fn)
            try:
                df = pd.read_csv(file_path, usecols=["rppg"])
                rppg_length = len(df["rppg"].dropna())
                if rppg_length >= min_rppg_length:
                    sid = extract_subject_id(fn)
                    all_files.append((sid, file_path, 0))
                else:
                    print(f"[INFO] Skipping {fn} (rppg length: {rppg_length} < {min_rppg_length})")
            except Exception as e:
                print(f"[WARN] Error reading {fn}: {e}")

    subjects = sorted(list(set([x[0] for x in all_files])))
    print(f"Total subjects: {len(subjects)}, Total files: {len(all_files)}")
    
    kf = KFold(n_splits=10, shuffle=True, random_state=args.seed)
    fold = 0
    
    all_val_labels_total = []
    all_val_probs_total = []

    for train_idx, test_idx in kf.split(subjects):
        fold += 1
        print(f"\n=== Fold {fold} ===")
        
        train_sids = [subjects[i] for i in train_idx]
        test_sids = [subjects[i] for i in test_idx]

        train_list = [(p, l) for s, p, l in all_files if s in train_sids]
        test_list = [(p, l) for s, p, l in all_files if s in test_sids]

        train_paths, train_labels = zip(*train_list)
        test_paths, test_labels = zip(*test_list)
        
        channels = ["Iris_X", "Iris_Y", "Ear", "rppg", "Pitch", "Yaw", "Roll", 
                    "Translation_X", "Translation_Y", "Translation_Z"]
        stats = compute_global_mean_std(train_paths, channels)

        train_dataset = TimeSeriesClassifyDataset(train_paths, train_labels, stats=stats, 
                                                  seq_len=args.seq_len, num_nodes=args.num_nodes, training=True)
        val_dataset = TimeSeriesClassifyDataset(test_paths, test_labels, stats=stats, 
                                                seq_len=args.seq_len, num_nodes=args.num_nodes, training=False)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                                  drop_last=True, num_workers=args.num_workers)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                                num_workers=args.num_workers)

        path = os.path.join(args.save, f"fold_{fold}/")
        if not os.path.exists(path):
            os.makedirs(path)

        engine = trainer(
            channel=args.channel,
            num_nodes=args.num_nodes,
            seq_len=args.seq_len,
            dropout_n=args.dropout_n,
            d_llm=args.d_llm,
            e_layer=args.e_layer,
            d_layer=args.d_layer,
            head=args.head,
            lrate=args.learning_rate,
            wdecay=args.weight_decay,
            device=device,
            epochs=args.epochs,
            num_classes=args.num_classes
        )

        best_val_loss = float("inf")
        epochs_since_best = 0
        prev_val_loss = float("inf")
        consecutive_no_decrease = 0

        print("Start training...", flush=True)

        for i in range(1, args.epochs + 1):
            t1 = time.time()
            train_loss = []
            train_acc = []
            
            for iter, (x, x_mark, embeddings, labels) in enumerate(train_loader):
                trainx = x.to(device)
                trainx_mark = x_mark.to(device)
                train_embedding = embeddings.to(device)
                train_labels_batch = labels.to(device)
                
                loss, acc = engine.train(trainx, trainx_mark, train_embedding, train_labels_batch)
                train_loss.append(loss)
                train_acc.append(acc)

            t2 = time.time()
            mtrain_loss = np.mean(train_loss)
            mtrain_acc = np.mean(train_acc)

            val_loss = []
            val_acc = []
            val_probs = []
            val_labels = []
            val_preds = []
            
            for iter, (x, x_mark, embeddings, labels) in enumerate(val_loader):
                valx = x.to(device)
                valx_mark = x_mark.to(device)
                val_embedding = embeddings.to(device)
                val_labels_batch = labels.to(device)
                
                loss, acc, preds, probs = engine.eval(valx, valx_mark, val_embedding, val_labels_batch)
                val_loss.append(loss)
                val_acc.append(acc)
                val_probs.extend(probs.cpu().numpy())
                val_labels.extend(labels.numpy())
                val_preds.extend(preds.cpu().numpy())

            mval_loss = np.mean(val_loss)
            mval_acc = np.mean(val_acc)
            
            precision, recall, f1, auc_score, mcc = compute_metrics(val_labels, val_preds, val_probs)

            print(f"Epoch: {i:03d}, Train Loss: {mtrain_loss:.4f}, Train Acc: {mtrain_acc:.4f}, "
                  f"Val Loss: {mval_loss:.4f}, Val Acc: {mval_acc:.4f}, "
                  f"F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, AUC: {auc_score:.4f}")

            if mval_loss < prev_val_loss:
                consecutive_no_decrease = 0
            else:
                consecutive_no_decrease += 1
                print(f"Val loss not decreased for {consecutive_no_decrease} consecutive epochs")
            
            prev_val_loss = mval_loss

            if mval_loss < best_val_loss:
                best_val_loss = mval_loss
                torch.save(engine.model.state_dict(), path + "best_model.pth")
                epochs_since_best = 0
                print(f"Best model saved for Fold {fold} with Val Loss={best_val_loss:.4f}")
            else:
                epochs_since_best += 1

            engine.scheduler.step()

            if consecutive_no_decrease >= args.early_stop_patience:
                print(f"Val loss did not decrease for {args.early_stop_patience} consecutive epochs, stopping early")
                break

            if epochs_since_best >= args.es_patience and i >= args.epochs // 2:
                print(f"Early stopping at epoch {i}")
                break

        all_val_labels_total.extend(val_labels)
        all_val_probs_total.extend(val_probs)

    print("\n=== Final Results ===")
    final_preds = (np.array(all_val_probs_total) >= 0.5).astype(int)
    precision, recall, f1, auc_score, mcc = compute_metrics(all_val_labels_total, final_preds, all_val_probs_total)
    
    print(f"Overall Precision: {precision:.4f}")
    print(f"Overall Recall: {recall:.4f}")
    print(f"Overall F1: {f1:.4f}")
    print(f"Overall AUC: {auc_score:.4f}")
    print(f"Overall MCC: {mcc:.4f}")

if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print(f"Total time spent: {t2 - t1:.4f} seconds")