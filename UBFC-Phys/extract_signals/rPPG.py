import json
import math
import os

import cv2
import matplotlib.pyplot as plt
import numpy
import numpy as np
import pandas as pd
import torch
import mediapipe as mp
from scipy.signal import resample
from scipy.signal import welch, butter, filtfilt
import imageio
import imageio_ffmpeg


def cal_pix(frame, rois):
    mask1 = np.zeros([frame.shape[0], frame.shape[1], 3], np.uint8)
    mask2 = cv2.fillPoly(mask1, rois, (255, 255, 255))
    # RGB可以由24位表示或者16位表示,通过按位与运算,保留白色区域(255,255,255)
    roi = cv2.bitwise_and(mask2, frame)
    pixel_num = cv2.countNonZero(roi[:, :, 0])
    if pixel_num == 0:
        print("pixel_num等于0")
        return 0, 0, 0
    # 获取Green通道
    R = np.sum(roi[:, :, 2])
    r_mean = R / pixel_num

    G = np.sum(roi[:, :, 1])
    g_mean = G / pixel_num

    B = np.sum(roi[:, :, 0])
    b_mean = B / pixel_num
    return r_mean, g_mean, b_mean


# 归一化
def normalize_array(arr):
    # 获取最小值和最大值
    min_val = min(arr)
    max_val = max(arr)

    # 归一化处理
    normalized_arr = [(x - min_val) / (max_val - min_val) for x in arr]

    return normalized_arr


# POS算法
# Algorithmic principles of remote PPG
def POS(signal):
    # c通道，f帧数
    c, f = signal.shape
    # 原论文是20fps，窗口为32，同比例计算30fps视频，窗口为48
    w = int(1.6 * 60)
    # 投影平面
    P = np.array([[0, 1, -1], [-2, 1, 1]])
    # 最终的结果
    H = np.zeros(f)
    # 时间窗口 步长为1帧
    for n in np.arange(w, f):
        m = n - w + 1

        # 原始信号矩阵归一化
        Cn = signal[:, m:(n + 1)]
        M = 1.0 / (np.mean(Cn, axis=1))
        M = np.expand_dims(M, axis=1)
        Cn = np.multiply(M, Cn)

        # 与投影平面做点积进行投影变换，去除光照影响
        S = np.dot(P, Cn)
        # 提取投影后的两个信号分量
        S1 = S[0, :]
        S2 = S[1, :]
        # 通过计算alpha，减少镜面反射影响
        alpha = np.std(S1, axis=0) / (np.std(S2, axis=0))
        alpha = np.expand_dims(alpha, axis=0)
        Hn = np.add(S1, alpha * S2)
        Hnm = Hn - np.mean(Hn)
        # 窗口覆盖累增
        H[m:(n + 1)] = np.add(H[m:(n + 1)], Hnm)
    return H


def method_name(data):
    data = np.array(data)
    # 生成训练数据
    res = normalize_array(data)
    # 数组转成json字符串
    json_str = json.dumps(res)
    return json_str


FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
BaseOptions = mp.tasks.BaseOptions
# 创建face landmarker实例
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="./face_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE)

land_marker = FaceLandmarker.create_from_options(options)

lower_face_points = [200, 431, 411, 340, 349, 120, 111, 187, 211]


def get_facemesh_coords(landmark_list, frame):
    h, w = frame.shape[:2]
    xys = []
    for landmark in landmark_list:
        xys.append((landmark.x, landmark.y, landmark.z))
    return np.multiply(xys, [w, h, w]).astype(int)


def cal_rgb(frames):
    blues, greens, reds = [], [], []

    for t, frame in enumerate(frames):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        results = land_marker.detect(mp_image)
        # results = self.land_marker.detect(mp_image)
        # results = face_mesh.process(frame)
        # 但凡检测不到人脸，返回结果
        if results.face_landmarks is None or len(results.face_landmarks) == 0:
            continue
        coords = get_facemesh_coords(results.face_landmarks[0], frame)

        # ROI
        lower_face = np.array(coords[lower_face_points][:, 0:2], np.int32).reshape((-1, 1, 2))
        # 用白色填充图像的ROI区域,得到掩码矩阵(mask)
        h, w = frame.shape[:2]
        mask1 = np.zeros([h, w, 3], np.uint8)
        mask2 = cv2.fillPoly(mask1, [lower_face], (255, 255, 255))
        # RGB可以由24位表示或者16位表示,通过按位与运算,保留白色区域(255,255,255)
        roi = cv2.bitwise_and(mask2, frame)
        pixel_num = cv2.countNonZero(roi[:, :, 0])
        R = np.sum(roi[:, :, 0])
        G = np.sum(roi[:, :, 1])
        B = np.sum(roi[:, :, 2])
        b_mean, g_mean, r_mean = B / pixel_num, G / pixel_num, R / pixel_num
        blues.append(b_mean)
        greens.append(g_mean)
        reds.append(r_mean)
    return blues, greens, reds


# 带通滤波
def butter_bandpass(sig, lowcut=0.5, highcut=2.0, fs=30, order=2):
    sig = np.reshape(sig, -1)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')

    y = filtfilt(b, a, sig)
    return y


path = r"F:\old_F\cast-phys\rppg_shengyu"
if __name__ == '__main__':
    # 递归遍历目录找到所有的vid_crop.avi文件
    for root, dirs, files in os.walk(path):
        for file_name in files:
            if file_name == "vid_crop.avi":
                try:
                    file_path = os.path.join(root, file_name)
                    # 构建CSV文件名，包含相对路径信息
                    rel_path = os.path.relpath(root, path)
                    # 将路径分隔符替换为下划线，避免文件名问题
                    df_name = rel_path.replace(os.sep, "_") + ".csv"
                    
                    frame_list1 = []
                    try:
                        reader = imageio.get_reader(file_path)
                        for frame in reader:
                            frame_list1.append(frame)
                        reader.close()
                    except Exception as e:
                        print(f"无法读取视频: {file_path}, 错误: {e}")
                        continue
                    blues, greens, reds = cal_rgb(frame_list1)
                    rgbs = np.array([reds, greens, blues])
                    # 提取rPPG信号
                    rppg = normalize_array(POS(rgbs))
                    filte_rppg = normalize_array(butter_bandpass(rppg, lowcut=0.5, highcut=3.5, fs=60))

                    # # plt.plot(rppg[0:300])
                    # plt.plot(filte_rppg[0:300])
                    # plt.plot(ppg[0:300])
                    # plt.show()

                    # 创建DataFrame，每个列表作为一列
                    df = pd.DataFrame({
                        # 'rppg': rppg,
                        'rppg': filte_rppg
                    })

                    # 确保输出目录存在
                    output_dir = "./cast-phys-chazhi/"
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # 保存到CSV文件
                    df.to_csv(output_dir + df_name, index=False)
                    print(f"处理完成: {file_path} -> {df_name}")
                except Exception as E:
                    print(file_path)
                    print(E)
