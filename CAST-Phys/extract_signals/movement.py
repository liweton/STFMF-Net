import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import savgol_filter
import pandas as pd
import os


# 定义去除基线漂移的函数
def remove_baseline_drift(data, window_length=51, polyorder=3):
    baseline = savgol_filter(data, window_length, polyorder)
    return data - baseline


# 定义计算EAR的函数
def calculate_ear(eye_top, eye_bottom, eye_outer, eye_inner):
    A = np.mean(
        [np.linalg.norm(np.array([eye_top[i].x, eye_top[i].y]) - np.array([eye_bottom[i].x, eye_bottom[i].y])) for i in
         range(len(eye_top))])
    B = np.linalg.norm(np.array([eye_outer.x, eye_outer.y]) - np.array([eye_inner.x, eye_inner.y]))
    ear = A / B
    return ear


# 初始化MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# 初始化视频捕捉
video_path = r'../CAST-Phys/datasets/videos/s1/vid_s1_T2.avi'
cap = cv2.VideoCapture(video_path)

# 定义3D模型的参考点
model_points = np.array([
    (0.0, 0.0, 0.0),  # Nose tip
    (0.0, -330.0, -65.0),  # Chin
    (-225.0, 170.0, -135.0),  # Left eye left corner
    (225.0, 170.0, -135.0),  # Right eye right corner
    (-150.0, -150.0, -125.0),  # Left Mouth corner
    (150.0, -150.0, -125.0)  # Right mouth corner
], dtype=np.float32)

# 相机内参
size = (640, 480)
focal_length = size[1]
center = (size[1] / 2, size[0] / 2)
camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype=np.float32)

# 畸变系数
dist_coeffs = np.zeros((4, 1))

# 眼睛特征点索引
LEFT_EYE_TOP = [159, 158]
LEFT_EYE_BOTTOM = [145, 144]
LEFT_EYE_OUTER_CORNER = 33
LEFT_EYE_INNER_CORNER = 133
RIGHT_EYE_TOP = [386, 387]
RIGHT_EYE_BOTTOM = [374, 373]
RIGHT_EYE_OUTER_CORNER = 263
RIGHT_EYE_INNER_CORNER = 362

# 存储数据的列表
iris_landmarks = {'average_iris': []}
head_motion_data = []
ear_values = []

# 处理虹膜、头部运动和EAR数据
with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 处理图像以检测面部网格
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 提取虹膜中心点
                left_iris_points = [(face_landmarks.landmark[idx].x, face_landmarks.landmark[idx].y) for idx in
                                    [468, 469, 470, 471]]
                right_iris_points = [(face_landmarks.landmark[idx].x, face_landmarks.landmark[idx].y) for idx in
                                     [473, 474, 475, 476]]
                left_iris_center = (sum(p[0] for p in left_iris_points) / 4, sum(p[1] for p in left_iris_points) / 4)
                right_iris_center = (sum(p[0] for p in right_iris_points) / 4, sum(p[1] for p in right_iris_points) / 4)
                avg_x = (left_iris_center[0] + right_iris_center[0]) / 2
                avg_y = (left_iris_center[1] + right_iris_center[1]) / 2
                iris_landmarks['average_iris'].append((avg_x, avg_y))

                # 计算头部运动数据
                image_points = np.array([
                    (face_landmarks.landmark[1].x * size[0], face_landmarks.landmark[1].y * size[1]),  # Nose tip
                    (face_landmarks.landmark[152].x * size[0], face_landmarks.landmark[152].y * size[1]),  # Chin
                    (face_landmarks.landmark[263].x * size[0], face_landmarks.landmark[263].y * size[1]),
                    # Left eye left corner
                    (face_landmarks.landmark[33].x * size[0], face_landmarks.landmark[33].y * size[1]),
                    # Right eye right corner
                    (face_landmarks.landmark[287].x * size[0], face_landmarks.landmark[287].y * size[1]),
                    # Left Mouth corner
                    (face_landmarks.landmark[57].x * size[0], face_landmarks.landmark[57].y * size[1])
                    # Right mouth corner
                ], dtype=np.float32)

                success, rotation_vector, translation_vector = cv2.solvePnP(
                    model_points, image_points, camera_matrix, dist_coeffs)

                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
                pitch, yaw, roll = np.array(angles) * 180 / np.pi
                translation = translation_vector.flatten()

                # 存储头部运动数据
                head_motion_data.append([pitch, yaw, roll, translation[0], translation[1], translation[2]])

                # 提取眼睛特征点计算EAR
                left_eye_top = [face_landmarks.landmark[idx] for idx in LEFT_EYE_TOP]
                left_eye_bottom = [face_landmarks.landmark[idx] for idx in LEFT_EYE_BOTTOM]
                left_eye_outer = face_landmarks.landmark[LEFT_EYE_OUTER_CORNER]
                left_eye_inner = face_landmarks.landmark[LEFT_EYE_INNER_CORNER]
                right_eye_top = [face_landmarks.landmark[idx] for idx in RIGHT_EYE_TOP]
                right_eye_bottom = [face_landmarks.landmark[idx] for idx in RIGHT_EYE_BOTTOM]
                right_eye_outer = face_landmarks.landmark[RIGHT_EYE_OUTER_CORNER]
                right_eye_inner = face_landmarks.landmark[RIGHT_EYE_INNER_CORNER]

                left_ear = calculate_ear(left_eye_top, left_eye_bottom, left_eye_outer, left_eye_inner)
                right_ear = calculate_ear(right_eye_top, right_eye_bottom, right_eye_outer, right_eye_inner)

                ear = (left_ear + right_ear) / 2.0
                ear_values.append(ear)

# 释放资源
cap.release()

# 数据处理：去除基线漂移
average_iris_x = [point[0] for point in iris_landmarks['average_iris']]
average_iris_y = [point[1] for point in iris_landmarks['average_iris']]
average_iris_x_detrended = remove_baseline_drift(average_iris_x)
average_iris_y_detrended = remove_baseline_drift(average_iris_y)

# 处理EAR数据
ear_detrended = remove_baseline_drift(ear_values)

# 转换为pandas DataFrame
combined_df = pd.DataFrame({
    'Iris_X': average_iris_x_detrended,
    'Iris_Y': average_iris_y_detrended,
    'Ear': ear_detrended,
    'Pitch': [row[0] for row in head_motion_data],
    'Yaw': [row[1] for row in head_motion_data],
    'Roll': [row[2] for row in head_motion_data],
    'Translation_X': [row[3] for row in head_motion_data],
    'Translation_Y': [row[4] for row in head_motion_data],
    'Translation_Z': [row[5] for row in head_motion_data]
})

# 保存到CSV文件
output_path = 'combined_data_s1.csv'
combined_df.to_csv(output_path, index=False)

print(f"数据已保存到CSV文件：{output_path}")
