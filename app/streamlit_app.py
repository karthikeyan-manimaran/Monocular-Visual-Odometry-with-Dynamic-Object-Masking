import streamlit as st
import tempfile
import os
import gc
import numpy as np
import torch

from app.config import *
from app.ui import *

from core.intrinsics import get_camera_intrinsics
from core.masking import load_maskrcnn, run_masking_stage
from core.matching import load_loftr
from core.depth import zoedepth_predict
from core.odometry import run_odometry

from transformers import AutoImageProcessor, AutoModelForDepthEstimation

setup_page(APP_TITLE, PAGE_LAYOUT)

if "done" not in st.session_state:
    st.session_state.done = False

video_file, intrinsics_file, start = sidebar_upload()

if start:
    st.session_state.done = False

    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_video.write(video_file.read())
    video_path = temp_video.name

    K_CAM, W, H, FPS, total_frames = get_camera_intrinsics(video_path, intrinsics_file)

    with st.spinner("Loading Mask R-CNN..."):
        mask_model, device = load_maskrcnn()

    with st.spinner("Masking dynamic objects..."):
        masked_video = run_masking_stage(video_path, W, H, FPS, total_frames, mask_model, device)

    del mask_model
    gc.collect()
    torch.cuda.empty_cache()

    with st.spinner("Loading depth & LoFTR models..."):
        processor = AutoImageProcessor.from_pretrained("Intel/zoedepth-nyu")
        depth_model = AutoModelForDepthEstimation.from_pretrained("Intel/zoedepth-nyu").to(device).eval()
        loftr, _ = load_loftr()

    with st.spinner("Computing odometry..."):
        trajectory, speeds = run_odometry(masked_video, K_CAM, W, H, FPS, total_frames,
                                          processor, depth_model, loftr, device)

    distances = [0.0]
    for i in range(1, len(trajectory)):
        distances.append(np.linalg.norm(trajectory[i] - trajectory[i - 1]))

    distances = np.cumsum(distances).tolist()

    st.session_state.video = masked_video
    st.session_state.speeds = [0.0] + speeds
    st.session_state.distances = [0.0] + distances
    st.session_state.frames = total_frames
    st.session_state.done = True

    os.remove(video_path)
    st.rerun()

if st.session_state.done:
    display_dashboard(
        st.session_state.speeds,
        st.session_state.distances,
        st.session_state.frames,
        st.session_state.video
    )
else:
    st.info("Upload a video and run the pipeline.")
