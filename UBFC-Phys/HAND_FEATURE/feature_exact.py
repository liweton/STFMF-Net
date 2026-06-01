import os, re, warnings
import numpy as np
import pandas as pd
from scipy.fftpack import fft
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
# from hrvanalysis import get_time_domain_features, get_frequency_domain_features
from feature_exact_pupil import extract_eye_features
warnings.filterwarnings("ignore")

# ---------- 公共工具 ----------
def parse_subject_id(filename):
    m = re.search(r'_S(\d+)_', filename)
    if not m:
        raise ValueError(f'Cannot parse subject from {filename}')
    return f"S{m.group(1)}"

def load_and_trim(path):
    """
    读 CSV 并按最短列截断，返回 DataFrame（不含 NaN）
    """
    df = pd.read_csv(path)
    # 去掉全空列，防止它们干扰 min_len
    df = df.dropna(axis=1, how='all')
    min_len = df.notna().all(axis=1).sum()   # 连续无 NaN 的最大行数
    return df.dropna()                       # 直接 drop 掉尾部含 NaN 的行

# ---------- 特征提取 ----------
def extract_basic_signal_features(signal, prefix):
    feats = {}
    feats[f'{prefix}_mean'] = np.mean(signal)
    feats[f'{prefix}_std']  = np.std(signal)
    feats[f'{prefix}_max']  = np.max(signal)
    feats[f'{prefix}_min']  = np.min(signal)

    peaks, _   = find_peaks(signal)
    troughs, _ = find_peaks(-signal)
    feats[f'{prefix}_num_peaks']   = len(peaks)
    feats[f'{prefix}_num_troughs'] = len(troughs)

    fft_vals = fft(signal)
    fft_freq = np.fft.fftfreq(len(signal))
    spectral_density = np.abs(fft_vals) ** 2
    feats[f'{prefix}_dominant_freq'] = fft_freq[np.argmax(spectral_density)]

    feats[f'{prefix}_waveform_length'] = np.sum(np.abs(np.diff(signal)))
    feats[f'{prefix}_curvature']       = np.sum(np.abs(np.diff(np.diff(signal))))

    velocity   = np.diff(signal)
    acceleration = np.diff(velocity)
    feats[f'{prefix}_velocity_mean']     = np.mean(velocity)
    feats[f'{prefix}_acceleration_mean'] = np.mean(acceleration)
    feats[f'{prefix}_jitter']            = np.std(velocity)
    return feats

def extract_iris_features(file_path):
    df = load_and_trim(file_path)
    fx = extract_basic_signal_features(df['Iris_X'].values, 'iris_x')
    fy = extract_basic_signal_features(df['Iris_Y'].values, 'iris_y')
    return {**fx, **fy}

def extract_ear_features(file_path):
    df = load_and_trim(file_path)
    ear = df['Ear'].values
    return {
        'ear_mean': np.mean(ear),
        'ear_std':  np.std(ear),
        'ear_q1':   np.percentile(ear, 25),
        'ear_q2':   np.median(ear),
        'ear_q3':   np.percentile(ear, 75),
        'ear_mad':  np.median(np.abs(ear - np.median(ear))),
        'ear_max':  np.max(ear),
        'ear_min':  np.min(ear),
        'ear_kurt': kurtosis(ear),
        'ear_skw':  skew(ear),
        'ear_energy': np.sum(np.square(ear)),
    }

def extract_head_features(file_path):
    df = load_and_trim(file_path)
    pitch, yaw, roll = df['Pitch'], df['Yaw'], df['Roll']
    
    # Handle both naming conventions: Translation_X (with underscore) and Translation X (with space)
    if 'Translation_X' in df.columns:
        tx, ty, tz = df['Translation_X'], df['Translation_Y'], df['Translation_Z']
    else:
        tx, ty, tz = df['Translation X'], df['Translation Y'], df['Translation Z']
    
    rms_t = np.sqrt(tx**2 + ty**2 + tz**2)
    rms_r = np.sqrt(pitch**2 + yaw**2 + roll**2)
    
    # 平移和旋转的基本统计量
    features = {
        'trans_mean': rms_t.mean(),
        'trans_std': rms_t.std(),
        'rot_mean': rms_r.mean(),
        'rot_std': rms_r.std(),
        
        # 速度和加速度的统计量
        'trans_acc_mean': np.mean(rms_t),  # 加速度均值
        'trans_acc_std': np.std(rms_t),    # 加速度标准差
        'rot_acc_mean': np.mean(rms_r),    # 旋转加速度均值
        'rot_acc_std': np.std(rms_r),      # 旋转加速度标准差
        
        # 瞬时加速度波动
        'trans_acc_peak': np.max(np.abs(np.diff(rms_t))),
        'rot_acc_peak': np.max(np.abs(np.diff(rms_r))),
        
        # 频域特征
        'trans_energy': np.sum(np.abs(fft(tx.values))**2),
        'rot_energy': np.sum(np.abs(fft(ty.values))**2),
        
        # 其他统计特征
        'trans_iqr': np.percentile(tx, 75) - np.percentile(tx, 25),
        'rot_iqr': np.percentile(ty, 75) - np.percentile(ty, 25),
        'trans_kurtosis': kurtosis(tx),
        'rot_kurtosis': kurtosis(ty),
        'trans_skew': skew(tx),
        'rot_skew': skew(ty),
    }
    
    return features

def extract_rppg_features(file_path, fs=35):
    try:
        df = load_and_trim(file_path)
        rppg = df['rppg'].interpolate().bfill().ffill().values
        threshold = np.std(rppg) * 0.3
        peaks = (np.diff(np.sign(np.diff(rppg))) < 0).nonzero()[0] + 1
        peaks = peaks[rppg[peaks] > threshold]
        if len(peaks) < 2:
            return {}
        nn_intervals = np.diff(peaks) / fs * 1000
        feats = {}
        feats.update(get_time_domain_features(nn_intervals))
        feats.update(get_frequency_domain_features(nn_intervals, method='welch'))
        return feats
    except Exception as e:
        print(f'[WARN] rPPG error in {file_path}: {e}')
        return {}

# ---------- 批量主流程 ----------
def process_folder(folder, label):
    rows = []
    for fname in os.listdir(folder):
        if not fname.endswith('.csv'):
            continue
        path = os.path.join(folder, fname)
        subject = parse_subject_id(fname)
        row = {'Label': label, 'subject': subject, 'filename': fname}
        # row.update(extract_iris_features(path))
        # row.update(extract_ear_features(path))
        row.update(extract_head_features(path))
        # 提取眼部特征
        row.update(extract_eye_features(path))
        # row.update(extract_rppg_features(path))
        rows.append(row)
    return pd.DataFrame(rows)

# ---------- 跑 ----------
pos_dir = r'../datasets/T1'
neg_dir = r'../datasets/T3'

df_pos = process_folder(pos_dir, 1)
df_neg = process_folder(neg_dir, 0)
df_all = pd.concat([df_pos, df_neg], ignore_index=True).dropna(axis=1, how='all')

save_path = 'fusion_featuresT1_T3.csv'
df_all.to_csv(save_path, index=False)
print(f'✅ 特征提取完成，共 {len(df_all)} 条样本')
print(f'📁 CSV 已保存至：{save_path}')