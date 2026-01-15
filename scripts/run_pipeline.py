import argparse
import numpy as np
import torch
import gc

from core.intrinsics import get_camera_intrinsics
from core.masking import load_maskrcnn, run_masking_stage
from core.matching import load_loftr
from core.odometry import run_odometry
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main():
    parser = argparse.ArgumentParser(description="Dynamic Object Aware Visual Odometry")
    parser.add_argument("--video", required=True, help="Input video file")
    parser.add_argument("--intrinsics", default=None, help="Camera intrinsics JSON file")
    parser.add_argument("--output", default="outputs/metrics.txt", help="Metrics output file")

    args = parser.parse_args()

    print("Loading camera intrinsics...")
    K, W, H, FPS, total_frames = get_camera_intrinsics(
        args.video,
        open(args.intrinsics) if args.intrinsics else None
    )

    print("Loading Mask R-CNN...")
    mask_model, device = load_maskrcnn()

    print("Masking dynamic objects...")
    masked_video = run_masking_stage(args.video, W, H, FPS, total_frames, mask_model, device)

    del mask_model
    gc.collect()
    torch.cuda.empty_cache()

    print("Loading ZoeDepth and LoFTR...")
    processor = AutoImageProcessor.from_pretrained("Intel/zoedepth-nyu")
    depth_model = AutoModelForDepthEstimation.from_pretrained("Intel/zoedepth-nyu").to(device).eval()
    loftr, _ = load_loftr()

    print("Running visual odometry...")
    trajectory, speeds = run_odometry(
        masked_video, K, W, H, FPS, total_frames,
        processor, depth_model, loftr, device
    )

    distances = [0.0]
    for i in range(1, len(trajectory)):
        distances.append(np.linalg.norm(trajectory[i] - trajectory[i - 1]))

    total_distance = sum(distances)
    avg_speed = sum(speeds) / max(1, len(speeds))

    with open(args.output, "w") as f:
        f.write(f"Total Frames: {total_frames}\n")
        f.write(f"Total Distance (m): {total_distance:.4f}\n")
        f.write(f"Average Speed (m/s): {avg_speed:.4f}\n")

    print("\n==== VO SUMMARY ====")
    print(f"Frames        : {total_frames}")
    print(f"Distance (m)  : {total_distance:.3f}")
    print(f"Avg Speed m/s: {avg_speed:.3f}")
    print(f"Saved to     : {args.output}")


if __name__ == "__main__":
    main()
