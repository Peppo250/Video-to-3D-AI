import sys
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QPushButton, QProgressDialog
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

BASE_DIR = Path(__file__).resolve().parent

MP_PL = mp.solutions.pose.PoseLandmark

# COCO-17 joints in order, mapped from MediaPipe landmark indices
COCO17_FROM_MPMAP = [
    MP_PL.NOSE.value,           # 0
    MP_PL.LEFT_EYE.value,       # 1
    MP_PL.RIGHT_EYE.value,      # 2
    MP_PL.LEFT_EAR.value,       # 3
    MP_PL.RIGHT_EAR.value,      # 4
    MP_PL.LEFT_SHOULDER.value,  # 5
    MP_PL.RIGHT_SHOULDER.value, # 6
    MP_PL.LEFT_ELBOW.value,     # 7
    MP_PL.RIGHT_ELBOW.value,    # 8
    MP_PL.LEFT_WRIST.value,     # 9
    MP_PL.RIGHT_WRIST.value,    # 10
    MP_PL.LEFT_HIP.value,       # 11
    MP_PL.RIGHT_HIP.value,      # 12
    MP_PL.LEFT_KNEE.value,      # 13
    MP_PL.RIGHT_KNEE.value,     # 14
    MP_PL.LEFT_ANKLE.value,     # 15
    MP_PL.RIGHT_ANKLE.value,    # 16
]

COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (11, 12),
    (5, 11), (6, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

BONE_RATIOS = {
    'head_neck':       0.12,
    'neck_torso':      0.30,
    'shoulder_elbow':  0.186,
    'elbow_wrist':     0.146,
    'hip_knee':        0.245,
    'knee_ankle':      0.246,
    'shoulder_width':  0.259,
    'hip_width':       0.191,
}

BONE_SEGMENTS = [
    (5,  7,  'shoulder_elbow'),
    (7,  9,  'elbow_wrist'),
    (6,  8,  'shoulder_elbow'),
    (8,  10, 'elbow_wrist'),
    (11, 13, 'hip_knee'),
    (13, 15, 'knee_ankle'),
    (12, 14, 'hip_knee'),
    (14, 16, 'knee_ankle'),
]

COCO17_LEFT_HIP  = COCO17_FROM_MPMAP.index(MP_PL.LEFT_HIP.value)
COCO17_RIGHT_HIP = COCO17_FROM_MPMAP.index(MP_PL.RIGHT_HIP.value)

# Joint names that blender_pipeline.py uses for the BVH
COCO17_JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

# ---------------------------------------------------------------------------
# GUI helpers
# ---------------------------------------------------------------------------

def pick_file(app, title, filter_str):
    fname, _ = QFileDialog.getOpenFileName(None, title, "", filter_str)
    return fname

def pick_save_file(app, title, filter_str, default_name="output.glb"):
    fname, _ = QFileDialog.getSaveFileName(None, title, default_name, filter_str)
    return fname

# ---------------------------------------------------------------------------
# Pose extraction
# ---------------------------------------------------------------------------

def extract_keypoints(video_path: str, show_progress: bool = True):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    pose_detector = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames2d, raw_mp, raw_mp_world, frames = [], [], [], []

    for idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        res      = pose_detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pose_lm  = res.pose_landmarks.landmark       if res.pose_landmarks       else None
        world_lm = res.pose_world_landmarks.landmark if res.pose_world_landmarks else None

        if pose_lm:
            coords = np.array(
                [[pose_lm[mp_idx].x, pose_lm[mp_idx].y] for mp_idx in COCO17_FROM_MPMAP],
                dtype=np.float32,
            )
        else:
            coords = np.zeros((17, 2), dtype=np.float32)

        frames2d.append(coords)
        raw_mp.append(pose_lm)
        raw_mp_world.append(world_lm)
        frames.append(frame.copy())

        if show_progress and idx % 50 == 0:
            print(f"  Processed {idx}/{total} frames...", end="\r", flush=True)

    cap.release()
    pose_detector.close()
    print()

    return np.stack(frames2d), raw_mp, raw_mp_world, fps, frames

# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def smooth_2d(frames2d: np.ndarray, window: int = 7) -> np.ndarray:
    T, J, C = frames2d.shape
    if T < window:
        return frames2d
    w = window if window % 2 == 1 else window + 1
    smoothed = frames2d.copy()
    for j in range(J):
        for c in range(C):
            smoothed[:, j, c] = savgol_filter(frames2d[:, j, c], w, 2, mode="interp")
    return smoothed


def smooth_3d_temporal(poses3d: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    if poses3d.shape[0] < 3:
        return poses3d
    smoothed = poses3d.copy()
    for joint in range(poses3d.shape[1]):
        for coord in range(3):
            smoothed[:, joint, coord] = gaussian_filter1d(poses3d[:, joint, coord], sigma=sigma)
    return smoothed

# ---------------------------------------------------------------------------
# Depth estimation
# ---------------------------------------------------------------------------

def estimate_depth_from_2d(frames2d, raw_mp, raw_mp_world, img_shape):
    h, w = img_shape[:2]
    cx, cy = w / 2.0, h / 2.0

    heights_px = []
    for frame_2d in frames2d:
        head_y = frame_2d[0, 1] * h
        hip_y  = (frame_2d[11, 1] + frame_2d[12, 1]) * h / 2.0
        if hip_y > head_y > 0:
            heights_px.append(hip_y - head_y)

    avg_height_px = float(np.mean(heights_px)) if heights_px else h * 0.5
    px_per_metre  = avg_height_px / 0.55
    depth_scale   = avg_height_px * 0.6

    poses3d = []
    for frame_2d, mp_lm, mp_world in zip(frames2d, raw_mp, raw_mp_world):
        pts_3d = []
        for j, mp_idx in enumerate(COCO17_FROM_MPMAP):
            x_3d = frame_2d[j, 0] * w - cx
            y_3d = cy - frame_2d[j, 1] * h
            z_3d = 0.0
            if mp_world is not None and mp_idx < len(mp_world):
                z_3d = -mp_world[mp_idx].z * px_per_metre
            elif mp_lm is not None and mp_idx < len(mp_lm):
                z_3d = -mp_lm[mp_idx].z * depth_scale
            pts_3d.append([x_3d, y_3d, z_3d])
        poses3d.append(pts_3d)

    return np.array(poses3d, dtype=np.float32)

# ---------------------------------------------------------------------------
# Bone-length constraints
# ---------------------------------------------------------------------------

def apply_bone_length_constraints(poses3d: np.ndarray) -> np.ndarray:
    poses_corrected = poses3d.copy()
    for frame_idx in range(poses3d.shape[0]):
        pose = poses_corrected[frame_idx]
        shoulder_mid = (pose[5] + pose[6]) / 2.0
        hip_mid      = (pose[11] + pose[12]) / 2.0
        torso_length = float(np.linalg.norm(shoulder_mid - hip_mid))
        if torso_length < 1e-6:
            continue
        for parent_idx, child_idx, ratio_key in BONE_SEGMENTS:
            parent = pose[parent_idx]
            child  = pose[child_idx]
            if not np.any(parent) or not np.any(child):
                continue
            vec            = child - parent
            current_length = float(np.linalg.norm(vec))
            if current_length < 1e-6:
                continue
            target_length   = torso_length * (BONE_RATIOS[ratio_key] / BONE_RATIOS['neck_torso'])
            pose[child_idx] = parent + vec * (target_length / current_length)
    return poses_corrected

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def create_3d_poses(frames2d, raw_mp, raw_mp_world, frames, sigma=1.0):
    print("Estimating 3D poses from 2D keypoints...")
    poses3d = estimate_depth_from_2d(frames2d, raw_mp, raw_mp_world, frames[0].shape)
    print("Applying anatomical bone-length constraints...")
    poses3d = apply_bone_length_constraints(poses3d)
    print(f"Applying temporal smoothing (sigma={sigma:.2f})...")
    poses3d = smooth_3d_temporal(poses3d, sigma=sigma)
    return poses3d

# ---------------------------------------------------------------------------
# BVH export  (NEW)
# ---------------------------------------------------------------------------

# Hierarchy: each entry is (joint_name, parent_name_or_None, coco17_index)
# We derive rotations from consecutive joint vectors so we need the hierarchy.
BVH_HIERARCHY = [
    # name                  parent              coco17_idx
    ("hips",                None,               None),      # synthetic root = avg(11,12)
    ("spine",               "hips",             None),      # synthetic = avg(5,6) lower
    ("chest",               "spine",            None),      # synthetic = avg(5,6)
    ("neck",                "chest",            0),         # nose as proxy
    ("head",                "neck",             0),         # nose tip
    ("left_shoulder",       "chest",            5),
    ("left_elbow",          "left_shoulder",    7),
    ("left_wrist",          "left_elbow",       9),
    ("right_shoulder",      "chest",            6),
    ("right_elbow",         "right_shoulder",   8),
    ("right_wrist",         "right_elbow",      10),
    ("left_hip",            "hips",             11),
    ("left_knee",           "left_hip",         13),
    ("left_ankle",          "left_knee",        15),
    ("right_hip",           "hips",             12),
    ("right_knee",          "right_hip",        14),
    ("right_ankle",         "right_knee",       16),
]

def _get_joint_pos(pose, name):
    """Return 3-D position for a named BVH joint from a single-frame pose array."""
    lookup = {row[0]: row[2] for row in BVH_HIERARCHY}
    idx = lookup[name]
    if idx is not None:
        return pose[idx].copy()
    # Synthetic joints
    if name == "hips":
        return (pose[11] + pose[12]) / 2.0
    if name in ("spine",):
        return (pose[11] + pose[12]) / 2.0 * 0.4 + (pose[5] + pose[6]) / 2.0 * 0.6
    if name in ("chest",):
        return (pose[5] + pose[6]) / 2.0
    raise ValueError(f"Unknown joint: {name}")


def _rotation_between(v_from, v_to):
    """Return a 3x3 rotation matrix rotating unit vector v_from to unit vector v_to."""
    v_from = v_from / (np.linalg.norm(v_from) + 1e-9)
    v_to   = v_to   / (np.linalg.norm(v_to)   + 1e-9)
    cross  = np.cross(v_from, v_to)
    dot    = float(np.dot(v_from, v_to))
    s      = np.linalg.norm(cross)
    if s < 1e-9:
        return np.eye(3) if dot > 0 else -np.eye(3)
    kmat = np.array([
        [ 0,        -cross[2],  cross[1]],
        [ cross[2],  0,        -cross[0]],
        [-cross[1],  cross[0],  0       ],
    ])
    return np.eye(3) + kmat + kmat @ kmat * ((1 - dot) / (s * s))


def _mat_to_euler_xyz(R):
    """
    Decompose rotation matrix to XYZ Euler angles (degrees).
    XYZ is the most universally supported BVH channel order.
    """
    sy = -R[2, 0]
    if abs(sy) < 0.9999:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arcsin(np.clip(sy, -1, 1))
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.pi / 2.0 * np.sign(sy)
        z = 0.0
    return np.degrees([x, y, z])  # Xrot Yrot Zrot


def export_bvh(poses3d: np.ndarray, fps: float, out_path: str) -> None:
    """
    Write poses3d (T, 17, 3) as a BVH file readable by Blender, Maya, etc.

    Coordinate convention: poses3d is in pixel space with Y-up.
    We convert to metres by dividing by px_per_metre (estimated from avg height).
    """
    T = poses3d.shape[0]

    # Estimate scale: use median hip-to-head distance across frames
    heights = []
    for pose in poses3d:
        hip   = (pose[11] + pose[12]) / 2.0
        head  = pose[0]
        heights.append(np.linalg.norm(head - hip))
    avg_h_px    = float(np.median(heights)) if heights else 300.0
    px_per_metre = avg_h_px / 0.75   # head-to-hip ~0.75 m in standing pose
    scale        = 1.0 / px_per_metre  # px → metres

    # Build rest-pose joint positions (T=0, scaled to metres)
    rest_pose = poses3d[0] * scale

    # --- BVH header ---
    lines = ["HIERARCHY"]

    children = {row[0]: [] for row in BVH_HIERARCHY}
    for row in BVH_HIERARCHY:
        if row[1] is not None:
            children[row[1]].append(row[0])

    def write_joint(name, depth, parent_pos):
        indent = "  " * depth
        pos    = _get_joint_pos(rest_pose, name)
        offset = pos - parent_pos

        # Decide ROOT vs JOINT vs End Site
        is_root    = (depth == 0)
        is_endsite = (len(children[name]) == 0)

        if is_root:
            lines.append(f"{indent}ROOT {name}")
        else:
            lines.append(f"{indent}JOINT {name}")

        lines.append(f"{indent}{{")
        lines.append(f"{indent}  OFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}")

        if is_root:
            lines.append(f"{indent}  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation")
        else:
            lines.append(f"{indent}  CHANNELS 3 Xrotation Yrotation Zrotation")

        if is_endsite:
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET 0.0 0.05 0.0")
            lines.append(f"{indent}  }}")
        else:
            for child in children[name]:
                write_joint(child, depth + 1, pos)

        lines.append(f"{indent}}}")

    write_joint("hips", 0, np.zeros(3))

    # --- Motion section ---
    frame_time = 1.0 / fps
    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {frame_time:.6f}")

    # Pre-compute rest-pose bone directions for each joint
    rest_dirs = {}
    for row in BVH_HIERARCHY:
        name, parent, _ = row
        if parent is None:
            continue
        p_pos = _get_joint_pos(rest_pose, parent)
        c_pos = _get_joint_pos(rest_pose, name)
        vec   = c_pos - p_pos
        norm  = np.linalg.norm(vec)
        rest_dirs[name] = vec / norm if norm > 1e-9 else np.array([0, 1, 0])

    for t in range(T):
        pose_t = poses3d[t] * scale
        values = []

        # Root (hips): position + rotation
        hip_pos  = _get_joint_pos(pose_t, "hips")
        rest_hip = _get_joint_pos(rest_pose, "hips")
        root_translation = hip_pos - rest_hip
        values += [root_translation[0], root_translation[1], root_translation[2]]

        # Rotation for hips (spine direction)
        if "spine" in rest_dirs:
            cur_dir  = _get_joint_pos(pose_t, "spine") - hip_pos
            norm     = np.linalg.norm(cur_dir)
            if norm > 1e-9:
                cur_dir /= norm
                R    = _rotation_between(rest_dirs["spine"], cur_dir)
                eul  = _mat_to_euler_xyz(R)
            else:
                eul = np.zeros(3)
        else:
            eul = np.zeros(3)
        values += eul.tolist()

        # All other joints: rotation only
        for row in BVH_HIERARCHY[1:]:   # skip hips (already done)
            name, parent, _ = row
            if parent is None:
                continue
            p_pos_t = _get_joint_pos(pose_t, parent)
            c_pos_t = _get_joint_pos(pose_t, name)
            cur_vec = c_pos_t - p_pos_t
            norm    = np.linalg.norm(cur_vec)
            if norm > 1e-9 and name in rest_dirs:
                cur_vec /= norm
                R   = _rotation_between(rest_dirs[name], cur_vec)
                eul = _mat_to_euler_xyz(R)
            else:
                eul = np.zeros(3)
            values += eul.tolist()

        lines.append(" ".join(f"{v:.6f}" for v in values))

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"BVH saved → {out_path}")

# ---------------------------------------------------------------------------
# Blender launcher  (NEW)
# ---------------------------------------------------------------------------

def find_blender() -> str:
    """
    Try common Windows + Linux install paths for Blender.
    Returns the executable path or raises RuntimeError.
    """
    candidates = [
        # Windows default installs
        r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 3.6\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 3.5\blender.exe",
        # Linux
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        "/snap/bin/blender",
    ]
    import shutil
    # Try PATH first
    found = shutil.which("blender")
    if found:
        return found
    for c in candidates:
        if Path(c).exists():
            return c
    raise RuntimeError(
        "Blender not found. Install it from https://blender.org or pass --blender path/to/blender.exe"
    )


def run_blender_pipeline(
    blender_exe: str,
    model_path: str,
    bvh_path: str,
    output_path: str,
) -> bool:
    """
    Call Blender headless to run blender_pipeline.py with the given args.
    Returns True on success.
    """
    pipeline_script = BASE_DIR / "blender_pipeline.py"
    if not pipeline_script.exists():
        raise FileNotFoundError(
            f"blender_pipeline.py not found at {pipeline_script}\n"
            "Make sure it is in the same directory as AI Project.py"
        )

    cmd = [
        blender_exe,
        "--background",          # headless
        "--python", str(pipeline_script),
        "--",                    # everything after -- goes to the script
        "--model",  model_path,
        "--bvh",    bvh_path,
        "--output", output_path,
    ]

    print(f"\nRunning Blender pipeline...")
    print(f"  model  : {model_path}")
    print(f"  bvh    : {bvh_path}")
    print(f"  output : {output_path}")
    print()

    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"\n[ERROR] Blender exited with code {result.returncode}")
        return False
    return True

# ---------------------------------------------------------------------------
# Visualisation window
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GLB loader — extracts animated joint positions using trimesh
# ---------------------------------------------------------------------------

def load_glb_animation(glb_path: str) -> dict:
    """
    Parse a GLB file and reconstruct per-frame joint world positions
    using forward kinematics from the rotation + translation channels.

    glTF animations store per-bone rotation quaternions (and optionally
    root translation).  We reconstruct world positions by walking the
    node hierarchy and accumulating transforms.

    Returns dict with:
      "joints"  : np.ndarray (T, J, 3) world positions, or None
      "edges"   : list of (i,j) pairs
      "error"   : str or None
    """
    import struct, json as _json
    result = {"joints": None, "edges": [], "error": None}

    try:
        with open(glb_path, "rb") as f:
            raw = f.read()
    except Exception as e:
        result["error"] = f"Cannot read file:\n{e}"
        return result

    # GLB header
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        result["error"] = "Not a valid GLB file"
        return result

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        result["error"] = "GLB JSON chunk not found"
        return result
    gltf = _json.loads(raw[20: 20 + json_len])

    bin_offset = 20 + json_len
    bin_data = b""
    if bin_offset + 8 <= len(raw):
        bin_len, bin_type = struct.unpack_from("<II", raw, bin_offset)
        if bin_type == 0x004E4942:
            bin_data = raw[bin_offset + 8: bin_offset + 8 + bin_len]

    if not bin_data:
        result["error"] = "GLB has no BIN chunk"
        return result

    # Accessor reader
    COMP_TYPE  = {5120:("b",1),5121:("B",1),5122:("h",2),5123:("H",2),5125:("I",4),5126:("f",4)}
    TYPE_COUNT = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT2":4,"MAT3":9,"MAT4":16}

    def read_accessor(idx):
        acc    = gltf["accessors"][idx]
        bv     = gltf["bufferViews"][acc["bufferView"]]
        count  = acc["count"]
        n      = TYPE_COUNT[acc["type"]]
        fmt,sz = COMP_TYPE[acc["componentType"]]
        offset = bv.get("byteOffset",0) + acc.get("byteOffset",0)
        stride = bv.get("byteStride", n*sz)
        out = [struct.unpack_from(f"<{n}{fmt}", bin_data, offset+i*stride) for i in range(count)]
        arr = np.array(out, dtype=np.float32)
        return arr.reshape(count, n) if n > 1 else arr.reshape(count)

    animations = gltf.get("animations", [])
    if not animations:
        result["error"] = "No animations in GLB"
        return result

    anim     = animations[0]
    channels = anim.get("channels", [])
    samplers = anim.get("samplers", [])
    nodes    = gltf.get("nodes", [])

    if not channels:
        result["error"] = "Animation has no channels"
        return result

    # Collect per-node animation data
    node_T = {}   # node_idx -> (times, translations 3)
    node_R = {}   # node_idx -> (times, quaternions xyzw)

    for ch in channels:
        tgt    = ch.get("target", {})
        ni     = tgt.get("node")
        path   = tgt.get("path")
        samp   = samplers[ch["sampler"]]
        if ni is None:
            continue
        times  = read_accessor(samp["input"])
        values = read_accessor(samp["output"])
        if path == "translation":
            node_T[ni] = (times, values)
        elif path == "rotation":
            node_R[ni] = (times, values)

    if not node_T and not node_R:
        result["error"] = "No translation/rotation channels found"
        return result

    # Build uniform time grid from actual keyframe range
    all_times = []
    for t, _ in node_T.values(): all_times.extend(t.tolist())
    for t, _ in node_R.values(): all_times.extend(t.tolist())
    t_min, t_max = min(all_times), max(all_times)
    duration = max(t_max - t_min, 1e-6)
    n_frames = min(1000, max(2, int(duration * 60)))
    time_grid = np.linspace(t_min, t_max, n_frames)
    print(f"  GLB time: {t_min:.3f}s..{t_max:.3f}s  n_frames={n_frames}")

    def interp_vec(times, values, t):
        if len(times) == 1:
            return values[0].copy()
        i = int(np.searchsorted(times, t, side="right")) - 1
        i = max(0, min(i, len(times)-2))
        dt = times[i+1] - times[i]
        a  = 0.0 if dt < 1e-9 else float((t - times[i]) / dt)
        return values[i]*(1-a) + values[i+1]*a

    def quat_mul(q1, q2):
        """Multiply two xyzw quaternions."""
        x1,y1,z1,w1 = q1
        x2,y2,z2,w2 = q2
        return np.array([
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
        ], dtype=np.float32)

    def quat_rotate(q, v):
        """Rotate vector v by quaternion q (xyzw)."""
        x,y,z,w = q
        # Rodrigues formula
        t = 2.0 * np.cross([x,y,z], v)
        return np.array(v) + w * t + np.cross([x,y,z], t)

    # Build node hierarchy: parent[i] = parent index of node i
    parent = [-1] * len(nodes)
    for ni, nd in enumerate(nodes):
        for child in nd.get("children", []):
            parent[child] = ni

    # Find root nodes (those with no parent that appear in animations)
    animated_nodes = set(node_T.keys()) | set(node_R.keys())

    # Rest-pose local transform for each node
    def rest_T(ni):
        return np.array(nodes[ni].get("translation", [0,0,0]), dtype=np.float32) if ni < len(nodes) else np.zeros(3,np.float32)
    def rest_R(ni):
        return np.array(nodes[ni].get("rotation", [0,0,0,1]), dtype=np.float32) if ni < len(nodes) else np.array([0,0,0,1],np.float32)

    # Forward kinematics: iterative (BFS order) — avoids recursion depth issues
    # Process ALL nodes in the hierarchy, not just animated ones,
    # so that parents without keyframes still pass through transforms correctly.

    # Topological sort: root nodes first, children after parents
    all_node_ids = list(range(len(nodes)))
    # Build children map
    children_map = {ni: [] for ni in all_node_ids}
    roots = []
    for ni in all_node_ids:
        p = parent[ni]
        if p < 0 or p >= len(nodes):
            roots.append(ni)
        else:
            children_map[p].append(ni)

    topo = []
    queue = list(roots)
    while queue:
        ni = queue.pop(0)
        topo.append(ni)
        queue.extend(children_map[ni])

    # Only output joints for animated nodes
    joint_list = sorted(animated_nodes)
    J = len(joint_list)
    ji_map = {ni: ji for ji, ni in enumerate(joint_list)}
    joint_positions = np.zeros((n_frames, J, 3), dtype=np.float32)

    for fi, t in enumerate(time_grid):
        world_T = {}  # ni -> world position (3,)
        world_R = {}  # ni -> world quaternion xyzw (4,)

        for ni in topo:
            # Local transform: use animated value if available, else rest pose
            if ni in node_T:
                loc_t = interp_vec(*node_T[ni], t)
            else:
                loc_t = rest_T(ni)

            if ni in node_R:
                loc_r = interp_vec(*node_R[ni], t)
                norm  = np.linalg.norm(loc_r)
                if norm > 1e-9:
                    loc_r = loc_r / norm
            else:
                loc_r = rest_R(ni)

            p = parent[ni]
            if p < 0 or p not in world_T:
                # Root node or parent outside hierarchy
                world_T[ni] = loc_t.copy()
                world_R[ni] = loc_r.copy()
            else:
                wp = world_T[p]
                wr = world_R[p]
                world_T[ni] = wp + quat_rotate(wr, loc_t)
                world_R[ni] = quat_mul(wr, loc_r)

        for ji, ni in enumerate(joint_list):
            if ni in world_T:
                joint_positions[fi, ji] = world_T[ni]

    # ── Remap GLB coords to match poses3d display space ─────────────────────
    # GLB world space: X=right, Y=forward, Z=up (Blender Z-up, metres)
    # poses3d space:   X=right, Y=up,      Z=depth (pixel space, Y-up)
    # Map: new_x = glb_x,  new_y = glb_z,  new_z = glb_y
    remapped = np.zeros_like(joint_positions)
    remapped[:, :, 0] = joint_positions[:, :, 0]   # X → X
    remapped[:, :, 1] = -joint_positions[:, :, 2]   # Z → Y (up, needs negation)
    remapped[:, :, 2] = joint_positions[:, :, 1]   # Y → Z (depth, flip sign)
    # Scale from metres to a comparable pixel range.
    # Estimate scale from the vertical range of the joints.
    vert_range = remapped[:, :, 1].max() - remapped[:, :, 1].min()
    if vert_range > 1e-4:
        # Target ~800px tall (matches typical poses3d range)
        scale = 800.0 / vert_range
        remapped = remapped * scale

    # Centre horizontally and vertically like poses3d (hip-centred)
    mid = remapped.mean(axis=(0, 1))
    remapped[:, :, 0] -= mid[0]
    # Shift so vertical centre matches poses3d (which is hip-centred at ~0)
    vert_mid = (remapped[:, :, 1].max() + remapped[:, :, 1].min()) / 2
    remapped[:, :, 1] -= vert_mid

    result["joints"] = remapped

    # Build edges from glTF parent-child relationships among animated nodes
    node_to_ji = {n: ji for ji, n in enumerate(joint_list)}
    edges = []
    for ji, ni in enumerate(joint_list):
        p = parent[ni] if ni < len(parent) else -1
        if p in node_to_ji:
            edges.append((node_to_ji[p], ji))
    if not edges:
        edges = [(i, i+1) for i in range(J-1)]
    result["edges"] = edges

    print(f"  GLB FK: {n_frames} frames, {J} joints, {len(edges)} edges, {duration:.2f}s")
    return result



# ---------------------------------------------------------------------------
# Three-panel side-by-side viewer
# ---------------------------------------------------------------------------

class VizWindow(QtWidgets.QMainWindow):
    PANEL_W = 420
    PANEL_H = 420

    def __init__(self, poses3d: np.ndarray, frames: list, fps: float = 30.0,
                 bvh_path: str = None, blender_exe: str = None,
                 glb_path: str = None):
        super().__init__()
        self.poses3d     = poses3d
        self.frames      = frames
        self.T           = poses3d.shape[0]
        self.bvh_path    = bvh_path
        self.blender_exe = blender_exe
        self.glb_path    = glb_path
        self.current_frame = 0
        self.paused        = True

        self.setWindowTitle("Video → 3D  |  Original · Skeleton · Animated Model")
        self.setStyleSheet("background:#1e1e1e; color:#ddd;")

        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        vbox = QtWidgets.QVBoxLayout(root)
        vbox.setSpacing(6)
        vbox.setContentsMargins(8, 8, 8, 8)

        # ── Panel labels row ─────────────────────────────────────────────────
        label_row = QtWidgets.QHBoxLayout()
        for txt in ("Original Video", "3D Skeleton", "Animated Model"):
            lbl = QtWidgets.QLabel(txt)
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lbl.setStyleSheet("font-weight:bold; font-size:13px; color:#aaa;")
            label_row.addWidget(lbl)
        vbox.addLayout(label_row)

        # ── Three panels ─────────────────────────────────────────────────────
        panels_row = QtWidgets.QHBoxLayout()
        panels_row.setSpacing(8)

        # Panel 1: original video
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(self.PANEL_W, self.PANEL_H)
        self.video_label.setStyleSheet("background:#111; border:1px solid #333;")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        panels_row.addWidget(self.video_label)

        # Panel 2: matplotlib 3D skeleton
        self.fig    = Figure(figsize=(self.PANEL_W / 96, self.PANEL_H / 96), dpi=96)
        self.fig.patch.set_facecolor("#111111")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setFixedSize(self.PANEL_W, self.PANEL_H)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_facecolor("#111111")
        self.ax.grid(False)
        self._init_skeleton_plot()
        panels_row.addWidget(self.canvas)

        # Panel 3: matplotlib 3D for animated GLB joints
        self.glb_fig    = Figure(figsize=(self.PANEL_W / 96, self.PANEL_H / 96), dpi=96)
        self.glb_fig.patch.set_facecolor("#111111")
        self.glb_canvas = FigureCanvas(self.glb_fig)
        self.glb_canvas.setFixedSize(self.PANEL_W, self.PANEL_H)
        self.glb_ax = self.glb_fig.add_subplot(111, projection="3d")
        self.glb_ax.set_facecolor("#111111")
        self.glb_ax.grid(False)
        self._init_glb_plot()
        panels_row.addWidget(self.glb_canvas)

        self.glb_data = None   # loaded animation data dict

        vbox.addLayout(panels_row)

        # ── Controls row ─────────────────────────────────────────────────────
        ctrl = QtWidgets.QHBoxLayout()

        self.play_btn = QtWidgets.QPushButton("▶  Play")
        self.play_btn.setFixedWidth(90)
        self.play_btn.setStyleSheet(self._btn_style("#2a6ebb"))
        self.play_btn.clicked.connect(self.toggle_play)

        self.replay_btn = QtWidgets.QPushButton("⟳  Restart")
        self.replay_btn.setFixedWidth(90)
        self.replay_btn.setStyleSheet(self._btn_style("#444"))
        self.replay_btn.clicked.connect(lambda: self._seek(0))

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, self.T - 1)
        self.slider.valueChanged.connect(self._seek)
        self.slider.setStyleSheet(
            "QSlider::groove:horizontal{height:4px;background:#444;border-radius:2px;}"
            "QSlider::handle:horizontal{width:14px;height:14px;margin:-5px 0;"
            "background:#2a6ebb;border-radius:7px;}"
        )

        self.frame_info = QtWidgets.QLabel(f"1 / {self.T}")
        self.frame_info.setStyleSheet("color:#888; min-width:70px;")
        self.frame_info.setAlignment(QtCore.Qt.AlignCenter)

        for w in (self.play_btn, self.replay_btn, self.slider, self.frame_info):
            ctrl.addWidget(w)
        vbox.addLayout(ctrl)

        # ── Rig & Animate button ─────────────────────────────────────────────
        rig_row = QtWidgets.QHBoxLayout()
        self.rig_btn = QtWidgets.QPushButton("🦴  Rig & Animate 3D Model…")
        self.rig_btn.setFixedHeight(36)
        self.rig_btn.setStyleSheet(self._btn_style("#1e6e2e"))
        self.rig_btn.clicked.connect(self._on_rig)
        if not bvh_path:
            self.rig_btn.setEnabled(False)
            self.rig_btn.setToolTip("Re-run with --rig to enable")
        rig_row.addWidget(self.rig_btn)

        # Load GLB button (if a glb already exists from a previous run)
        self.load_glb_btn = QtWidgets.QPushButton("📂  Load Existing GLB…")
        self.load_glb_btn.setFixedHeight(36)
        self.load_glb_btn.setStyleSheet(self._btn_style("#555"))
        self.load_glb_btn.clicked.connect(self._on_load_glb)
        rig_row.addWidget(self.load_glb_btn)

        vbox.addLayout(rig_row)

        # ── Playback timer ───────────────────────────────────────────────────
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(max(1, int(1000.0 / fps)))
        self.timer.timeout.connect(self._next_frame)

        # Load GLB immediately if path was passed in
        if glb_path and Path(glb_path).exists():
            self._load_glb(glb_path)

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _btn_style(bg: str) -> str:
        return (
            f"QPushButton{{background:{bg};color:white;border-radius:5px;"
            f"padding:4px 10px;font-weight:bold;}}"
            f"QPushButton:hover{{background:{bg}cc;}}"
            f"QPushButton:disabled{{background:#555;color:#999;}}"
        )

    def _np_to_pixmap(self, img_rgb: np.ndarray, w: int, h: int) -> QtGui.QPixmap:
        ih, iw, ch = img_rgb.shape
        qimg = QtGui.QImage(img_rgb.data, iw, ih, ch * iw, QtGui.QImage.Format_RGB888)
        return QtGui.QPixmap.fromImage(qimg).scaled(
            w, h, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )

    def _init_glb_plot(self):
        """Set up the empty GLB matplotlib axes."""
        ax = self.glb_ax
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(0, 2)
        ax.set_xlabel("X", color="#555", fontsize=7)
        ax.set_ylabel("Y", color="#555", fontsize=7)
        ax.set_zlabel("Z", color="#555", fontsize=7)
        ax.tick_params(colors="#444", labelsize=6)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        # Placeholder text
        ax.text2D(0.5, 0.5, "No GLB loaded\nUse Rig & Animate\nor Load Existing GLB",
                  transform=ax.transAxes, ha="center", va="center",
                  color="#555", fontsize=9)
        self.glb_scat  = None
        self.glb_lines = []
        self.glb_canvas.draw()

    # ── GLB loading ──────────────────────────────────────────────────────────

    def _load_glb(self, path: str):
        """Load GLB animation data and set up the matplotlib GLB panel."""
        self.glb_path = path
        self.glb_data = None

        self.glb_ax.cla()
        self.glb_ax.set_facecolor("#111111")
        self.glb_ax.text2D(0.5, 0.5, "Loading…", transform=self.glb_ax.transAxes,
                           ha="center", va="center", color="#888")
        self.glb_canvas.draw()
        QtWidgets.QApplication.processEvents()

        data = load_glb_animation(path)

        self.glb_ax.cla()
        self.glb_ax.set_facecolor("#111111")
        self.glb_ax.grid(False)
        self.glb_ax.xaxis.pane.fill = False
        self.glb_ax.yaxis.pane.fill = False
        self.glb_ax.zaxis.pane.fill = False

        if data["error"] or data["joints"] is None:
            err = data["error"] or "No animation data found"
            self.glb_ax.text2D(0.5, 0.5, err, transform=self.glb_ax.transAxes,
                               ha="center", va="center", color="#c44", fontsize=8)
            self.glb_canvas.draw()
            # Still store so mesh bounds can be used
            self.glb_data = data
            return

        self.glb_data = data
        joints = data["joints"]   # (T, J, 3)

        # Set axis limits to match the skeleton panel (same scale = easy comparison)
        all_pts  = joints.reshape(-1, 3)
        sk_pts   = self.poses3d.reshape(-1, 3)
        # Use the larger of the two ranges so both fit in the same scale
        pad = 50
        for setter, sk_dim, gl_dim in [
            (self.glb_ax.set_xlim, 0, 0),
            (self.glb_ax.set_ylim, 1, 1),
            (self.glb_ax.set_zlim, 2, 2),
        ]:
            lo = min(sk_pts[:, sk_dim].min(), all_pts[:, gl_dim].min()) - pad
            hi = max(sk_pts[:, sk_dim].max(), all_pts[:, gl_dim].max()) + pad
            setter(lo, hi)

        self.glb_ax.set_xlabel("X",       color="#666", fontsize=7)
        self.glb_ax.set_ylabel("Y (up)",  color="#666", fontsize=7)
        self.glb_ax.set_zlabel("Z (depth)", color="#666", fontsize=7)
        self.glb_ax.tick_params(colors="#555", labelsize=6)

        # Match view angle exactly to the skeleton panel so poses are comparable
        self.glb_ax.view_init(elev=self.ax.elev, azim=self.ax.azim)

        # Create scatter + lines (will be updated each frame)
        p0 = joints[0]
        self.glb_scat  = self.glb_ax.scatter(
            p0[:, 0], p0[:, 1], p0[:, 2], c="#ff8800", s=18, zorder=5)
        self.glb_lines = [
            self.glb_ax.plot(
                [p0[a, 0], p0[b, 0]],
                [p0[a, 1], p0[b, 1]],
                [p0[a, 2], p0[b, 2]],
                c="#ffaa44", lw=1.5
            )[0]
            for a, b in data["edges"]
        ]
        self.glb_canvas.draw()
        print(f"  GLB loaded: {joints.shape[0]} frames, {joints.shape[1]} joints")

    # ── Skeleton plot ────────────────────────────────────────────────────────

    def _init_skeleton_plot(self):
        pts  = self.poses3d.reshape(-1, 3)
        mins = pts.min(0)
        maxs = pts.max(0)
        pad  = 0.2 * np.max(maxs - mins)
        self.ax.set_xlim(mins[0] - pad, maxs[0] + pad)
        self.ax.set_ylim(mins[1] - pad, maxs[1] + pad)
        self.ax.set_zlim(mins[2] - pad, maxs[2] + pad)
        self.ax.set_xlabel("X", color="#666", fontsize=7)
        self.ax.set_ylabel("Y", color="#666", fontsize=7)
        self.ax.set_zlabel("Z", color="#666", fontsize=7)
        self.ax.tick_params(colors="#555", labelsize=6)
        self.ax.xaxis.pane.fill = False
        self.ax.yaxis.pane.fill = False
        self.ax.zaxis.pane.fill = False
        # Set front-facing view so skeleton looks like the original video
        self.ax.view_init(elev=100, azim=-90)
        self.scat  = self.ax.scatter([], [], [], c="#ff4444", s=20, zorder=5)
        self.lines = [self.ax.plot([], [], [], c="#4488ff", lw=1.5)[0] for _ in COCO17_EDGES]
        self.canvas.draw()

    # ── Seek (all three panels in sync) ──────────────────────────────────────

    def _seek(self, idx: int):
        idx = max(0, min(int(idx), self.T - 1))
        self.current_frame = idx

        # Panel 1: video
        frame_rgb = cv2.cvtColor(self.frames[idx], cv2.COLOR_BGR2RGB)
        self.video_label.setPixmap(
            self._np_to_pixmap(frame_rgb, self.PANEL_W, self.PANEL_H)
        )

        # Panel 2: skeleton
        pts = self.poses3d[idx]
        self.scat._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        for line, (a, b) in zip(self.lines, COCO17_EDGES):
            line.set_data([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]])
            line.set_3d_properties([pts[a, 2], pts[b, 2]])
        self.canvas.draw_idle()

        # Panel 3: GLB animated joints
        if self.glb_data is not None and self.glb_data.get("joints") is not None:
            joints  = self.glb_data["joints"]
            # Scale video frame index proportionally to GLB frame count
            t_glb   = int(round(idx / max(self.T - 1, 1) * (joints.shape[0] - 1)))
            t_glb   = max(0, min(t_glb, joints.shape[0] - 1))
            p       = joints[t_glb]
            if self.glb_scat is not None:
                self.glb_scat._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
            for line, (a, b) in zip(self.glb_lines, self.glb_data["edges"]):
                line.set_data([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]])
                line.set_3d_properties([p[a, 2], p[b, 2]])
            # Keep view angles in sync with skeleton panel
            self.glb_ax.view_init(elev=0, azim=-90)
            self.glb_canvas.draw_idle()

        # Slider + counter
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.frame_info.setText(f"{idx + 1} / {self.T}")

    def _next_frame(self):
        self._seek((self.current_frame + 1) % self.T)

    def toggle_play(self):
        self.paused = not self.paused
        if self.paused:
            self.timer.stop()
            self.play_btn.setText("▶  Play")
        else:
            self.timer.start()
            self.play_btn.setText("⏸  Pause")

    def showEvent(self, event):
        super().showEvent(event)
        self._seek(0)

    # ── Rig & Animate ────────────────────────────────────────────────────────

    def _on_load_glb(self):
        app = QtWidgets.QApplication.instance()
        path = pick_file(app, "Load GLB", "glTF Binary (*.glb);;All Files (*)")
        if path:
            self._load_glb(path)

    def _on_rig(self):
        app = QtWidgets.QApplication.instance()

        model_path = pick_file(
            app, "Select 3D Model",
            "3D Models (*.obj *.fbx *.glb *.gltf *.dae);;All Files (*)"
        )
        if not model_path:
            return

        output_path = pick_save_file(
            app, "Save Animated Model As",
            "glTF Binary (*.glb);;All Files (*)",
            default_name="animated_output.glb",
        )
        if not output_path:
            return

        blender = self.blender_exe
        if not blender:
            try:
                blender = find_blender()
            except RuntimeError as e:
                QMessageBox.critical(self, "Blender Not Found", str(e))
                return

        self.rig_btn.setEnabled(False)
        self.rig_btn.setText("⏳  Running Blender…")
        QtWidgets.QApplication.processEvents()

        try:
            ok = run_blender_pipeline(blender, model_path, self.bvh_path, output_path)
        except Exception as e:
            QMessageBox.critical(self, "Pipeline Error", str(e))
            ok = False
        finally:
            self.rig_btn.setEnabled(True)
            self.rig_btn.setText("🦴  Rig & Animate 3D Model…")

        if ok and Path(output_path).exists():
            reply = QMessageBox.question(
                self, "Done!",
                f"Animated model saved to:\n{output_path}\n\nLoad it into the viewer now?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self._load_glb(output_path)
        elif ok:
            QMessageBox.warning(self, "Warning",
                "Blender finished but the output file was not found.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert a 2-D video into a 3-D animated skeleton (+ optional rigging)."
    )
    parser.add_argument("--no-smooth",   dest="smooth", action="store_false", default=True)
    parser.add_argument("--smooth_window",  type=int,   default=7)
    parser.add_argument("--temporal_smooth",type=float, default=2.0)
    parser.add_argument(
        "--rig", action="store_true", default=False,
        help="Export BVH and enable the Rig & Animate button in the viewer",
    )
    parser.add_argument(
        "--blender", type=str, default=None, metavar="PATH",
        help="Path to Blender executable (auto-detected if not given)",
    )
    args = parser.parse_args()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    vid = pick_file(app, "Select Video", "Video Files (*.mp4 *.mov *.avi *.mkv)")
    if not vid:
        print("No video selected, exiting.")
        return

    print(f"Processing: {vid}")
    print("Extracting 2D keypoints...")
    frames2d, raw_mp, raw_mp_world, fps, frames = extract_keypoints(vid)
    print(f"  → {len(frames)} frames at {fps:.1f} fps")

    if args.smooth:
        print("Smoothing 2D keypoints...")
        frames2d = smooth_2d(frames2d, args.smooth_window)

    sigma   = float(args.temporal_smooth) * 0.5
    poses3d = create_3d_poses(frames2d, raw_mp, raw_mp_world, frames, sigma=sigma)

    hip_mid = poses3d[:, [COCO17_LEFT_HIP, COCO17_RIGHT_HIP], :].mean(axis=1, keepdims=True)
    poses3d = poses3d - hip_mid

    # ── BVH export (only when --rig is passed) ───────────────────────────────
    bvh_path    = None
    blender_exe = None

    if args.rig:
        bvh_path = str(Path(vid).with_suffix(".bvh"))
        print(f"Exporting BVH → {bvh_path}")
        export_bvh(poses3d, fps, bvh_path)

        try:
            blender_exe = args.blender or find_blender()
            print(f"Blender found: {blender_exe}")
        except RuntimeError as e:
            print(f"[WARNING] {e}")
            print("The Rig & Animate button will be disabled.")
    # ─────────────────────────────────────────────────────────────────────────

    print("Launching viewer...")
    # Check if an animated_output.glb already exists next to the video
    default_glb = str(Path(vid).with_name("animated_output.glb"))
    glb_path    = default_glb if Path(default_glb).exists() else None

    win = VizWindow(poses3d, frames, fps, bvh_path=bvh_path,
                    blender_exe=blender_exe, glb_path=glb_path)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()