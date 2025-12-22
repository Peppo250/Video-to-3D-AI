import sys, argparse, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np, mediapipe as mp
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtWidgets import QFileDialog
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

BASE_DIR = Path(__file__).resolve().parent

MP_PL = mp.solutions.pose.PoseLandmark

COCO17_FROM_MPMAP = [
    MP_PL.NOSE.value, MP_PL.LEFT_EYE.value, MP_PL.RIGHT_EYE.value,
    MP_PL.LEFT_EAR.value, MP_PL.RIGHT_EAR.value, MP_PL.LEFT_SHOULDER.value,
    MP_PL.RIGHT_SHOULDER.value, MP_PL.LEFT_ELBOW.value, MP_PL.RIGHT_ELBOW.value,
    MP_PL.LEFT_WRIST.value, MP_PL.RIGHT_WRIST.value, MP_PL.LEFT_HIP.value,
    MP_PL.RIGHT_HIP.value, MP_PL.LEFT_KNEE.value, MP_PL.RIGHT_KNEE.value,
    MP_PL.LEFT_ANKLE.value, MP_PL.RIGHT_ANKLE.value
]

COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13),
    (13, 15), (12, 14), (14, 16)
]

BONE_RATIOS = {
    'head_neck': 0.12,
    'neck_torso': 0.3,
    'shoulder_elbow': 0.186,
    'elbow_wrist': 0.146,
    'hip_knee': 0.245,
    'knee_ankle': 0.246,
    'shoulder_width': 0.259,
    'hip_width': 0.191
}

def pick_video_file():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    fname, _ = QFileDialog.getOpenFileName(None, "Select Video", "", "Video Files (*.mp4 *.mov *.avi *.mkv)")
    return fname


def extract_keypoints(video_path, show_progress=True):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    holistic = mp.solutions.holistic.Holistic()

    frames2d, raw_mp, frames = [], [], []
    for idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pose_lm = res.pose_landmarks.landmark if res.pose_landmarks else None
        coords = np.array([[lm.x, lm.y] for lm in pose_lm], np.float32)[COCO17_FROM_MPMAP] if pose_lm else np.zeros((17, 2), np.float32)
        frames2d.append(coords)
        raw_mp.append(pose_lm)
        frames.append(frame.copy())

        if show_progress and idx % 50 == 0:
            print(f"Processed {idx}/{total} frames...", end="\r")

    cap.release()
    holistic.close()
    return np.stack(frames2d), raw_mp, fps, frames


def smooth_2d(frames2d, window=7):
    if frames2d.shape[0] < window:
        return frames2d

    w = window if window % 2 else window + 1
    smoothed = []
    for j in range(frames2d.shape[1]):
        for c in range(2):
            smoothed.append(savgol_filter(frames2d[:, j, c], w, 2, mode="interp"))
    return np.stack(smoothed, -1).reshape(frames2d.shape)


def smooth_3d_temporal(poses3d, sigma=1.5):
    if poses3d.shape[0] < 3:
        return poses3d

    smoothed = poses3d.copy()
    for joint in range(poses3d.shape[1]):
        for coord in range(3):
            smoothed[:, joint, coord] = gaussian_filter1d(poses3d[:, joint, coord], sigma=sigma)
    return smoothed


def estimate_depth_from_2d(frames2d, raw_mp, img_shape):
    h, w = img_shape[:2]
    poses3d = []
    avg_height, valid_frames = 0, 0

    for frame_2d in frames2d:
        head_y = frame_2d[0, 1] * h
        hip_y = (frame_2d[11, 1] + frame_2d[12, 1]) * h / 2
        if head_y > 0 and hip_y > 0 and hip_y > head_y:
            avg_height += (hip_y - head_y)
            valid_frames += 1

    avg_height /= valid_frames if valid_frames > 0 else 1
    depth_scale = avg_height * 0.6 if valid_frames > 0 else 300

    for i, (frame_2d, mp_landmarks) in enumerate(zip(frames2d, raw_mp)):
        pts_3d = []
        center_x, center_y = w / 2, h / 2
        for j, mp_idx in enumerate(COCO17_FROM_MPMAP):
            x_2d = frame_2d[j, 0] * w - center_x
            y_2d = center_y - frame_2d[j, 1] * h
            z_depth = 0

            if mp_landmarks and len(mp_landmarks) > mp_idx:
                z_mp = mp_landmarks[mp_idx].z
                z_depth = -z_mp * depth_scale
                if j in [5, 6]:
                    z_depth -= depth_scale * 0.1
                elif j in [11, 12]:
                    z_depth = 0
                elif j in [7, 8, 9, 10]:
                    z_depth -= depth_scale * 0.15
                elif j in [13, 14, 15, 16]:
                    z_depth += depth_scale * 0.05

            pts_3d.append([x_2d, y_2d, z_depth])
        poses3d.append(pts_3d)

    return np.array(poses3d, dtype=np.float32)


def apply_bone_length_constraints(poses3d):
    poses_corrected = poses3d.copy()
    for frame_idx in range(poses3d.shape[0]):
        pose = poses_corrected[frame_idx]
        shoulders = (pose[5] + pose[6]) / 2
        hips = (pose[11] + pose[12]) / 2
        torso_length = np.linalg.norm(shoulders - hips)

        if torso_length > 0:
            # Shoulder to Elbow
            if np.any(pose[5]) and np.any(pose[7]) and np.any(pose[9]):
                target_length = torso_length * (BONE_RATIOS['shoulder_elbow'] / BONE_RATIOS['neck_torso'])
                current_vec = pose[7] - pose[5]
                current_length = np.linalg.norm(current_vec)
                if current_length > 0:
                    pose[7] = pose[5] + current_vec * (target_length / current_length)

                # Elbow to Wrist
                target_length = torso_length * (BONE_RATIOS['elbow_wrist'] / BONE_RATIOS['neck_torso'])
                current_vec = pose[9] - pose[7]
                current_length = np.linalg.norm(current_vec)
                if current_length > 0:
                    pose[9] = pose[7] + current_vec * (target_length / current_length)

    return poses_corrected


def create_enhanced_3d_poses(frames2d, raw_mp, frames, smooth_3d=True):
    print("Estimating 3D poses from 2D keypoints...")
    poses3d = estimate_depth_from_2d(frames2d, raw_mp, frames[0].shape)

    print("Applying anatomical constraints...")
    poses3d = apply_bone_length_constraints(poses3d)

    if smooth_3d:
        print("Applying temporal smoothing...")
        poses3d = smooth_3d_temporal(poses3d, sigma=1.5)

    return poses3d

class VizWindow(QtWidgets.QMainWindow):
    def __init__(self, poses3d, frames, fps=30):
        super().__init__()
        self.poses3d, self.frames, self.T = poses3d, frames, poses3d.shape[0]
        self.current_frame, self.paused = 0, True
        self.setWindowTitle("3D Pose Visualization with Temporal Smoothing")

        # Layout setup
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        hbox, right = QtWidgets.QHBoxLayout(central), QtWidgets.QVBoxLayout()
        hbox.addLayout(right)

        # Video label
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(480, 480)
        self.video_label.setStyleSheet("background:black;")
        hbox.addWidget(self.video_label)

        # Matplotlib canvas
        self.fig = Figure((6, 6))
        self.canvas = FigureCanvas(self.fig)
        right.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.grid(False)
        self._init_plot()

        # Controls
        ctrl = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("Play")
        self.replay_btn = QtWidgets.QPushButton("Replay")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.play_btn.clicked.connect(self.toggle_play)
        self.replay_btn.clicked.connect(lambda: self.update_frame(0))
        self.slider.setRange(0, self.T - 1)
        self.slider.valueChanged.connect(self.update_frame)

        for w in (self.play_btn, self.replay_btn, self.slider):
            ctrl.addWidget(w)

        right.addLayout(ctrl)
        self.frame_info = QtWidgets.QLabel(f"Frame: 0 / {self.T}")
        ctrl.addWidget(self.frame_info)

        self.timer = QtCore.QTimer(self, timeout=lambda: self.update_frame((self.current_frame + 1) % self.T))
        self.timer.setInterval(int(1000 / fps))

    def _init_plot(self):
        pts = self.poses3d.reshape(-1, 3)
        mins, maxs = pts.min(0), pts.max(0)
        pad = 0.2 * np.max(maxs - mins)
        self.ax.set(
            xlim=(mins[0] - pad, maxs[0] + pad),
            ylim=(mins[1] - pad, maxs[1] + pad),
            zlim=(mins[2] - pad, maxs[2] + pad)
        )
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
        self.ax.set_title("3D Pose with Temporal Smoothing")
        self.scat = self.ax.scatter([], [], [], c="r", s=30)
        self.lines = [self.ax.plot([], [], [], c="b", lw=2)[0] for _ in COCO17_EDGES]
        self.canvas.draw()

    def update_frame(self, idx):
        idx = int(idx)
        self.current_frame = idx
        frame_rgb = cv2.cvtColor(self.frames[idx], cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        qimg = QtGui.QImage(frame_rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        self.video_label.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(480, 480, QtCore.Qt.KeepAspectRatio))

        pts = self.poses3d[idx]
        self.scat._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        for line, (a, b) in zip(self.lines, COCO17_EDGES):
            line.set_data([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]])
            line.set_3d_properties([pts[a, 2], pts[b, 2]])

        self.canvas.draw_idle()
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.frame_info.setText(f"Frame: {idx + 1} / {self.T}")

    def toggle_play(self):
        self.paused = not self.paused
        self.play_btn.setText("Pause" if not self.paused else "Play")
        (self.timer.start if not self.paused else self.timer.stop)()

def main():
    parser = argparse.ArgumentParser(description="3D Pose Estimation with Temporal Smoothing")
    parser.add_argument("--smooth", action="store_true", default=True, help="Apply smoothing (default: True)")
    parser.add_argument("--smooth_window", type=int, default=7, help="2D smoothing window size")
    parser.add_argument("--temporal_smooth", type=int, default=2, help="3D temporal smoothing strength (1-3)")
    args = parser.parse_args()

    vid = pick_video_file()
    if not vid:
        return

    print("Extracting 2D keypoints...")
    frames2d, raw_mp, fps, frames = extract_keypoints(vid)

    if args.smooth:
        print("Smoothing 2D keypoints...")
        frames2d = smooth_2d(frames2d, args.smooth_window)

    sigma = args.temporal_smooth * 0.5
    poses3d = create_enhanced_3d_poses(frames2d, raw_mp, frames, smooth_3d=True)

    hips = poses3d[:, [COCO17_FROM_MPMAP.index(MP_PL.LEFT_HIP.value),
                       COCO17_FROM_MPMAP.index(MP_PL.RIGHT_HIP.value)], :]
    poses3d -= hips.mean(1, keepdims=True)

    print("Launching visualization with temporal smoothing...")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = VizWindow(poses3d, frames, fps)
    win.update_frame(0)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
