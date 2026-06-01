
import os
import numpy as np
import pandas as pd
from scipy.stats import entropy

EPS = 1e-8


def get_nan_segments(mask):
    lengths = []
    count = 0
    for m in mask:
        if m:
            count += 1
        else:
            if count > 0:
                lengths.append(count)
                count = 0
    if count > 0:
        lengths.append(count)
    return lengths


def safe_entropy(x, bins=10):
    if len(x) < 5:
        return 0.0
    hist, _ = np.histogram(x, bins=bins, density=True)
    hist = hist[hist > 0]
    return entropy(hist)

def extract_single_eye_features(signal, prefix):
    feats = {}

    nan_mask = np.isnan(signal)
    valid_mask = ~nan_mask
    valid_signal = signal[valid_mask]

    # --- 覆盖率 ---
    feats[f"{prefix}_nan_ratio"] = nan_mask.mean()
    feats[f"{prefix}_valid_ratio"] = valid_mask.mean()

    nan_segments = get_nan_segments(nan_mask)

    # --- NaN 类型细分 ---
    blink_nans = [l for l in nan_segments if l < 15]
    motion_nans = [l for l in nan_segments if l > 50]

    feats[f"{prefix}_blink_nan_count"] = len(blink_nans)
    feats[f"{prefix}_motion_nan_count"] = len(motion_nans)

    feats[f"{prefix}_blink_nan_ratio"] = sum(blink_nans) / len(signal) if blink_nans else 0
    feats[f"{prefix}_motion_nan_ratio"] = sum(motion_nans) / len(signal) if motion_nans else 0

    if len(valid_signal) < 5:
        return feats

    # --- 统计特征 ---
    feats[f"{prefix}_mean"] = np.mean(valid_signal)
    feats[f"{prefix}_median"] = np.median(valid_signal)
    feats[f"{prefix}_std"] = np.std(valid_signal)
    feats[f"{prefix}_iqr"] = np.percentile(valid_signal, 75) - np.percentile(valid_signal, 25)
    feats[f"{prefix}_robust_range"] = (
        np.percentile(valid_signal, 95) - np.percentile(valid_signal, 5)
    )

    # --- 不稳定性 ---
    feats[f"{prefix}_cv"] = feats[f"{prefix}_std"] / (feats[f"{prefix}_mean"] + EPS)
    feats[f"{prefix}_entropy"] = safe_entropy(valid_signal)

    # --- 正确的一阶动态（在原始信号上 diff） ---
    dx_raw = np.diff(signal)
    dx_valid = dx_raw[~np.isnan(dx_raw)]

    if len(dx_valid) > 0:
        feats[f"{prefix}_dx_abs_mean"] = np.mean(np.abs(dx_valid))
        feats[f"{prefix}_dx_std"] = np.std(dx_valid)
        feats[f"{prefix}_dx_energy"] = np.mean(dx_valid ** 2)

    return feats

def extract_binocular_features(left, right):
    feats = {}

    mask = ~np.isnan(left) & ~np.isnan(right)
    if mask.sum() < 5:
        return feats

    l = left[mask]
    r = right[mask]
    diff = np.abs(l - r)

    feats["LR_corr"] = np.corrcoef(l, r)[0, 1]
    feats["LR_diff_mean"] = np.mean(diff)
    feats["LR_diff_std"] = np.std(diff)
    feats["LR_diff_max"] = np.max(diff)

    return feats

def extract_eye_features(file_path):
    df = pd.read_csv(file_path)
    
    left = df["Left Pupil Diameter"].to_numpy(dtype=np.float32)
    right = df["Right Pupil Diameter"].to_numpy(dtype=np.float32)
    ear = df["Eyes Aspect Ratio"].to_numpy(dtype=np.float32)
    
    feats = {}
    
    # --- 单眼 ---
    feats.update(extract_single_eye_features(left, "L"))
    feats.update(extract_single_eye_features(right, "R"))
    
    # --- 双眼 ---
    feats.update(extract_binocular_features(left, right))
    
    # --- EAR / Blink ---
    feats["EAR_mean"] = np.nanmean(ear)
    feats["EAR_std"] = np.nanstd(ear)
    
    return feats

def extract_features_from_csv_folder(csv_dir, label=None):
    rows = []

    for fname in sorted(os.listdir(csv_dir)):
        if not fname.endswith(".csv"):
            continue

        df = pd.read_csv(os.path.join(csv_dir, fname))

        left = df["Left Pupil Diameter"].to_numpy(dtype=np.float32)
        right = df["Right Pupil Diameter"].to_numpy(dtype=np.float32)
        ear = df["Eyes Aspect Ratio"].to_numpy(dtype=np.float32)


        feats = {}

        # --- 单眼 ---
        feats.update(extract_single_eye_features(left, "L"))
        feats.update(extract_single_eye_features(right, "R"))

        # --- 双眼 ---
        feats.update(extract_binocular_features(left, right))

        # --- EAR / Blink ---
        feats["EAR_mean"] = np.nanmean(ear)
        feats["EAR_std"] = np.nanstd(ear)

        feats["file"] = fname
        if label is not None:
            feats["label"] = label

        rows.append(feats)

    return pd.DataFrame(rows)
