import streamlit as st
import pandas as pd

def setup_page(title, layout):
    st.set_page_config(page_title=title, layout=layout)
    st.title(title)

def sidebar_upload():
    st.sidebar.header("Controls")
    video = st.sidebar.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    intrinsics = st.sidebar.file_uploader("Camera Intrinsics (Optional)", type=["json"])
    start = st.sidebar.button("Run Visual Odometry", disabled=(video is None))
    return video, intrinsics, start

def display_dashboard(speeds, distances, total_frames, video_path):
    st.header("Metrics")

    frame = st.slider("Frame", 0, total_frames - 1, 0)

    col1, col2 = st.columns(2)
    col1.metric("Speed (m/s)", f"{speeds[frame]:.2f}")
    col2.metric("Distance (m)", f"{distances[frame]:.2f}")

    video_bytes = open(video_path, "rb").read()
    st.video(video_bytes)

    df = pd.DataFrame({
        "Frame": list(range(total_frames)),
        "Speed (m/s)": speeds,
        "Distance (m)": distances
    })
    st.dataframe(df)
