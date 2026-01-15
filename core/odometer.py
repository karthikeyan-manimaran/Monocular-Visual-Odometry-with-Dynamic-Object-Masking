import cv2
import numpy as np
import torch
import kornia as K
from .depth import zoedepth_predict

def run_odometry(video_path, K_CAM, W, H, FPS, total_frames, processor, depth_model, loftr, device):
    cap = cv2.VideoCapture(video_path)
    ret, prev = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame")

    R_total = np.eye(3)
    T_total = np.zeros((3, 1))
    trajectory = [T_total.flatten()]
    speeds = []

    dt = 1.0 / FPS if FPS > 0 else 0.033

    for _ in range(total_frames - 1):
        ret, curr = cap.read()
        if not ret:
            break

        depth = zoedepth_predict(processor, depth_model, prev, device)

        img0 = K.image_to_tensor(cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), False).float() / 255.
        img1 = K.image_to_tensor(cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY), False).float() / 255.

        with torch.no_grad():
            corr = loftr({"image0": img0.to(device), "image1": img1.to(device)})

        mask = corr["confidence"].cpu().numpy() > 0.9
        if mask.sum() < 10:
            speeds.append(0)
            prev = curr
            continue

        kp0 = corr["keypoints0"].cpu().numpy()[mask]
        kp1 = corr["keypoints1"].cpu().numpy()[mask]

        pts3d, pts2d = [], []

        for p0, p1 in zip(kp0, kp1):
            x, y = int(p0[0]), int(p0[1])
            d = depth[y, x]
            if d > 0.1:
                X = (x - K_CAM[0, 2]) * d / K_CAM[0, 0]
                Y = (y - K_CAM[1, 2]) * d / K_CAM[1, 1]
                pts3d.append([X, Y, d])
                pts2d.append(p1)

        if len(pts3d) < 10:
            speeds.append(0)
            prev = curr
            continue

        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            np.array(pts3d),
            np.array(pts2d),
            K_CAM,
            None
        )

        if not ok:
            speeds.append(0)
            prev = curr
            continue

        R, _ = cv2.Rodrigues(rvec)
        R_inv = R.T
        t_inv = -R_inv @ tvec

        dist = np.linalg.norm(t_inv)
        speeds.append(dist / dt)

        T_total = T_total + R_total @ t_inv
        R_total = R_inv @ R_total
        trajectory.append(T_total.flatten())

        prev = curr

    cap.release()
    return trajectory, speeds
