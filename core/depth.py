import torch
import cv2
from PIL import Image
import numpy as np

def zoedepth_predict(processor, model, img_bgr, device):
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_img, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model(**inputs)

    h, w = img_bgr.shape[:2]
    depth = torch.nn.functional.interpolate(
        out.predicted_depth.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False
    ).squeeze()

    return depth.cpu().numpy()
