import cv2
import json
import numpy as np

def get_camera_intrinsics(video_path, custom_intrinsics_file=None):
    cap = cv2.VideoCapture(video_path)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if custom_intrinsics_file is not None:
        intrinsics_data = json.load(custom_intrinsics_file)
        K_CAM = np.array(intrinsics_data["K"], dtype=np.float32)
    else:
        FOCAL_LENGTH = W
        K_CAM = np.array([
            [FOCAL_LENGTH, 0, W / 2],
            [0, FOCAL_LENGTH, H / 2],
            [0, 0, 1]
        ], dtype=np.float32)

    return K_CAM, W, H, FPS, total_frames
