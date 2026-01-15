import argparse
import numpy as np
import csv
from core.intrinsics import get_camera_intrinsics
from core.masking import load_maskrcnn, run_masking_stage
from core.matching import load_loftr
from core.odometry import run_odometry
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch
import gc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--csv", default="outputs/metrics.csv")
    args = parser.parse_args()

    K, W, H, FPS, total_frames = get_camera_intrinsics(args.video, None)

    mask_model, device = load_maskrcnn()
    masked = run_masking_stage(args.video, W, H, FPS, total_frames, mask_model, device)

    del mask_model
    gc.collect()
    torch.cuda.empty_cache()

    processor = AutoImageProcessor.from_pretrained("Intel/zoedepth-nyu")
    depth_model = AutoModelForDepthEstimation.from_pretrained("Intel/zoedepth-nyu").to(device).eval()
    loftr, _ = load_loftr()

    trajectory, speeds = run_odometry(masked, K, W, H, FPS, total_frames,
                                      processor, depth_model, loftr, device)

    distances = [0.0]
    for i in range(1, len(trajectory)):
        distances.append(np.linalg.norm(trajectory[i] - trajectory[i - 1]))

    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Speed(m/s)", "Distance(m)"])
        for i in range(len(speeds)):
            writer.writerow([i, speeds[i], distances[i]])

    print("Saved:", args.csv)


if __name__ == "__main__":
    main()
