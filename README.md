🎥 Video to 3D AI

A self-contained Python application that converts a standard 2D video into a temporally smoothed 3D human skeleton animation, using MediaPipe, OpenCV, NumPy, and PyQt5 — without any motion capture hardware.

📌 Project Overview

Traditional motion capture systems are expensive and require specialized equipment.
This project demonstrates a low-cost, software-only alternative that:

Takes a single RGB video as input

Extracts 2D human pose keypoints

Reconstructs approximate 3D joint motion

Applies anatomical constraints and smoothing

Visualizes the motion in real-time with playback controls

This system is suitable for:

Motion analysis

Animation pre-visualization

AI-based character motion research

Educational demonstrations

🚀 Features

✅ Automatic video selection via GUI

✅ 2D pose extraction using MediaPipe Pose

✅ COCO-17 joint mapping (industry standard)

✅ 3D depth estimation from monocular video

✅ Anatomical bone-length correction

✅ Temporal smoothing (2D + 3D)

✅ Interactive PyQt5 interface

✅ Side-by-side video and 3D skeleton playback

✅ Play / Pause / Replay / Scrub timeline

🧠 System Pipeline
Input Video
    ↓
2D Pose Extraction (MediaPipe)
    ↓
2D Keypoint Smoothing (Savitzky–Golay)
    ↓
3D Depth Estimation (Geometry + Heuristics)
    ↓
Bone Length Constraints (Human Anatomy)
    ↓
Temporal Smoothing (Gaussian Filter)
    ↓
Interactive 3D Visualization (PyQt5 + Matplotlib)

🧩 Technologies Used
Component	Technology
Programming Language	Python 3.10+
Pose Detection	MediaPipe Pose
Video Processing	OpenCV
Math & Filtering	NumPy, SciPy
GUI Framework	PyQt5
3D Visualization	Matplotlib (3D)
Platform	Windows / Linux

Create Virtual Environment (Recommended)
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate # Linux / macOS

Install Dependencies
pip install opencv-python mediapipe numpy scipy matplotlib pyqt5

Running the Application
python AI Project.py --smooth --smooth_window 7 --temporal_smooth 2

Command Line Arguments
Argument	Description	Default
--smooth	Enable 2D smoothing	Enabled
--smooth_window	Window size for Savitzky–Golay filter	7
--temporal_smooth	3D temporal smoothing strength	2

After launching:

A file dialog appears to select a video

The video is processed frame-by-frame

A visualization window opens with playback controls

🖥️ User Interface

The GUI contains:

Left panel → Original input video

Right panel → 3D skeleton animation

Controls → Play, Pause, Replay, Timeline Slider

The 3D skeleton uses:

🔴 Red dots → joints

🔵 Blue lines → bones (COCO17 connectivity)

📊 Output Data

motion_3d.npy (optional)

Shape: (T, 17, 3)

Stores X, Y, Z coordinates per joint per frame

Can be reused for animation or further processing
