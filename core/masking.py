import cv2
import numpy as np
import torch
import tempfile
import torchvision
from torchvision.transforms import functional as F

def load_maskrcnn():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
    model = model.to(device).eval()
    return model, device

def run_masking_stage(video_path, W, H, FPS, total_frames, model, device):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    output_path = temp_file.name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (W, H))
    cap = cv2.VideoCapture(video_path)

    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = F.to_tensor(rgb).to(device)

        with torch.no_grad():
            pred = model([tensor])[0]

        mask = np.zeros((H, W), dtype=np.uint8)

        for i in range(len(pred["labels"])):
            if pred["labels"][i] == 1 and pred["scores"][i] > 0.5:
                person = (pred["masks"][i, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255
                mask = cv2.bitwise_or(mask, person)

        frame[mask == 255] = 0
        writer.write(frame)

    cap.release()
    writer.release()
    return output_path
