# **Monocular Visual Odometry with Dynamic Object Masking**

A research-grade visual odometry system that estimates camera motion from monocular video while suppressing dynamic objects using instance segmentation and depth-aware feature correspondences.

This system improves classical monocular visual odometry by removing moving people from the scene before pose estimation, resulting in more stable motion estimation in dynamic environments.

---

## 1. Overview

This project implements a **two-stage monocular visual odometry pipeline**:

**Stage 1 — Dynamic Object Suppression**

* Mask-RCNN detects humans in every frame.
* Detected regions are removed to eliminate dynamic objects.

**Stage 2 — Visual Odometry**

* ZoeDepth estimates dense depth for masked frames.
* LoFTR computes high-quality feature correspondences.
* 3D–2D correspondences are built using camera intrinsics.
* PnP (RANSAC) estimates frame-to-frame camera motion.
* Camera trajectory, speed, and traveled distance are computed.

A Streamlit dashboard provides interactive visualization of the resulting motion estimates.

---

## 2. Project Structure

```
Monocular Visual Odometry with Dynamic Object Masking/
│
├── app/
│   ├── streamlit_app.py
│   ├── ui.py
│   └── config.py
│
├── core/
│   ├── masking.py
│   ├── depth.py
│   ├── matching.py
│   ├── odometry.py
│   └── intrinsics.py
│
├── scripts/
│   ├── run_pipeline.py
│   └── export_metrics.py
│
├── experiments/
│   ├── visod_dfd.ipynb
│   ├── dfm_benchmark.ipynb
│   ├── loftr_benchmarking.ipynb
│   └── testing_notebook.ipynb
│
├── data/
│
├── outputs/
│   ├── masked_videos/
│   ├── trajectories/
│   └── metrics/
│
├── requirements.txt
└── README.md
```

---

## 3. Installation

### 3.1 Create a virtual environment

```
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows
```

---

### 3.2 Install PyTorch

If you have an NVIDIA GPU:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CPU only:

```
pip install torch torchvision
```

---

### 3.3 Install remaining dependencies

```
pip install -r requirements.txt
```

---

## 4. Running the Streamlit Application (GUI)

This is the recommended way to run the project.

```
streamlit run app/streamlit_app.py
```

Open the browser link shown in the terminal.

### Steps in the UI:

1. Upload a monocular video (MP4 / AVI / MOV).
2. Optionally upload a camera intrinsics JSON file:

   ```json
   {
     "K": [
       [fx, 0, cx],
       [0, fy, cy],
       [0, 0, 1]
     ]
   }
   ```
3. Click **Run Visual Odometry**.
4. The app will:

   * Mask dynamic objects
   * Estimate depth
   * Compute motion
   * Display speed, distance, and masked video

---

## 5. Running from Command Line (No GUI)

### 5.1 Run full pipeline

```
python scripts/run_pipeline.py --video data/sample_videos/input.mp4
```

Optional camera intrinsics:

```
python scripts/run_pipeline.py --video input.mp4 --intrinsics data/camera_intrinsics/cam.json
```

Output example:

```
Frames        : 540
Distance (m)  : 18.23
Avg Speed m/s : 0.41
Saved to      : outputs/metrics.txt
```

---

### 5.2 Export frame-wise metrics to CSV

```
python scripts/export_metrics.py --video data/sample_videos/input.mp4
```

This creates:

```
outputs/metrics.csv
```

with:

* Frame
* Speed (m/s)
* Distance (m)

---

## 6. Models Used

| Task                     | Model                     |
| ------------------------ | ------------------------- |
| Dynamic object detection | Mask-RCNN (ResNet-50 FPN) |
| Depth estimation         | ZoeDepth (Intel)          |
| Feature matching         | LoFTR (Kornia)            |
| Pose estimation          | PnP + RANSAC              |

---

## 7. Why Dynamic Masking Matters

In real scenes, people and vehicles move independently of the camera.
Traditional VO treats them as static, which corrupts pose estimation.

This system explicitly removes dynamic humans before motion estimation, producing:

* More stable pose estimates
* Reduced drift
* More realistic speed measurements

---

## 8. Outputs

The system produces:

* Masked videos
* Camera trajectory
* Per-frame speed
* Cumulative traveled distance

All can be exported and plotted for evaluation.

---

## 9. Use Cases

* Robotics navigation
* Drone motion estimation
* Autonomous driving research
* AR/VR tracking
* Dataset benchmarking

---

## 10. License

This project is provided for research and educational use.
You are free to modify and extend it.

---
