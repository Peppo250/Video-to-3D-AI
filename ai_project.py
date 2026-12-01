"""
Video to 3D AI - feed a video and a 3D model, get the model rigged and animated
like the person in the video.

GUI:       python ai_project.py
Headless:  python ai_project.py --video dance.mp4 --model character.fbx --output out.glb [--preview out.mp4]

Pipeline:
  video -> MediaPipe Pose (metric 3D landmarks)  -> cleaned, smoothed motion (.npz)
        -> Blender (headless): auto-rig the model, or reuse its existing rig,
           retarget the motion, export GLB/FBX/.blend, optional preview render.
"""

from __future__ import annotations

import sys
import shutil
import argparse
import subprocess
from pathlib import Path

import numpy as np

import motion_capture as mc

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILTER = "3D Models (*.obj *.fbx *.glb *.gltf *.dae *.blend);;All Files (*)"


# ---------------------------------------------------------------------------
# Blender
# ---------------------------------------------------------------------------

def find_blender(explicit: str | None = None) -> str:
    if explicit:
        if Path(explicit).exists():
            return explicit
        raise RuntimeError(f"Blender not found at {explicit}")
    found = shutil.which("blender")
    if found:
        return found
    roots = [Path(r"C:\Program Files\Blender Foundation"), Path(r"C:\Program Files (x86)\Steam\steamapps\common")]
    cands = []
    for r in roots:
        if r.exists():
            cands += sorted(r.glob("Blender*/blender.exe"), reverse=True)
    cands += [Path(p) for p in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender",
                                "/Applications/Blender.app/Contents/MacOS/Blender")]
    for c in cands:
        if c.exists():
            return str(c)
    raise RuntimeError("Blender not found. Install Blender 3.6+ from https://blender.org "
                       "or pass --blender PATH")


def blender_cmd(blender: str, model: str, motion: str, output: str, preview: str | None = None,
                force_autorig: bool = False, root_motion: bool = True, blend: str | None = None,
                views: str = "front", preview_res: int = 720):
    cmd = [blender, "--background", "--factory-startup",
           "--python", str(BASE_DIR / "blender_pipeline.py"), "--",
           "--model", model, "--motion", motion, "--output", output]
    if preview:
        cmd += ["--preview", preview, "--views", views, "--preview-res", str(preview_res)]
    if blend:
        cmd += ["--blend", blend]
    if force_autorig:
        cmd.append("--force-autorig")
    if not root_motion:
        cmd.append("--no-root-motion")
    return cmd


def run_blender(cmd, on_line=None) -> bool:
    noisy = ("Fra:", "Append frame", "Time:", "Saved:", "TBBmalloc")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    ok = False
    for line in proc.stdout:
        line = line.rstrip()
        if "=== Done ===" in line:
            ok = True
        if line and not line.startswith(noisy):
            print(line, flush=True)
            if on_line:
                on_line(line)
    proc.wait()
    return ok and proc.returncode == 0


def preview_paths(preview: str, views: str) -> list[str]:
    """Files written by blender_pipeline for each view (first view -> `preview`)."""
    p = Path(preview)
    names = [v.strip() for v in views.split(",") if v.strip()]
    return [str(p)] + [str(p.with_name(f"{p.stem}_{v}{p.suffix}")) for v in names[1:]]


def side_by_side(video: str, previews, out: str, height: int = 720) -> bool:
    """Video and one or more preview renders next to each other in one mp4."""
    ff = shutil.which("ffmpeg")
    if not ff:
        print("ffmpeg not found - skipping side-by-side video")
        return False
    if isinstance(previews, str):
        previews = [previews]
    previews = [p for p in previews if Path(p).exists()]
    inputs = [video] + previews
    if len(inputs) > 3:
        height = 480
    args = []
    for f in inputs:
        args += ["-i", f]
    chains = "".join(f"[{i}:v]scale=-2:{height},setsar=1[v{i}];" for i in range(len(inputs)))
    stack = "".join(f"[v{i}]" for i in range(len(inputs))) + f"hstack=inputs={len(inputs)}:shortest=1"
    cmd = [ff, "-v", "error", "-y", *args, "-filter_complex", chains + stack,
           "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out]
    r = subprocess.run(cmd)
    if r.returncode == 0:
        print(f"Side-by-side video -> {out}")
    return r.returncode == 0


# ---------------------------------------------------------------------------
# Headless pipeline
# ---------------------------------------------------------------------------

def run_headless(a) -> int:
    video = str(Path(a.video).resolve())
    model = str(Path(a.model).resolve())
    output = str(Path(a.output).resolve())
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    motion_path = a.motion or str(Path(output).with_suffix("")) + "_motion.npz"

    raw_path = motion_path.replace(".npz", "") + "_raw.npz"
    if a.reuse_motion and Path(raw_path).exists():
        print(f"[1/2] Reusing tracking from {raw_path}")
        raw = mc.load_raw(raw_path)
    else:
        print(f"[1/2] Tracking the person in {video}")
        raw = mc.extract_auto(video, tracker=a.tracker, pick=a.person, model_complexity=a.complexity)
        mc.save_raw(raw, raw_path)
    motion = mc.process(raw, smooth=a.smooth, root_motion=not a.no_root_motion, lifter=a.lifter,
                        fix_flips=a.fix_flips)
    mc.save_motion(motion, motion_path)

    print("[2/2] Rigging and animating the model in Blender")
    blender = find_blender(a.blender)
    preview = str(Path(a.preview).resolve()) if a.preview else None
    ok = run_blender(blender_cmd(blender, model, motion_path, output, preview,
                                 a.force_autorig, not a.no_root_motion, a.blend,
                                 a.views, a.preview_res))
    if not ok:
        print("[ERROR] Blender pipeline failed (see log above)")
        return 1
    if preview and a.compare:
        side_by_side(video, preview_paths(preview, a.views),
                     str(Path(preview).with_name(Path(preview).stem + "_compare.mp4")))
    print(f"\nDone. Animated model: {output}")
    return 0


# ---------------------------------------------------------------------------
# GLB reader (for the viewer's third panel)
# ---------------------------------------------------------------------------

def load_glb_animation(glb_path: str) -> dict:
    """Read a GLB and return per-frame joint world positions (Z-up metres) and edges."""
    import struct
    import json
    res = {"joints": None, "edges": [], "error": None}
    raw = Path(glb_path).read_bytes()
    if struct.unpack_from("<I", raw, 0)[0] != 0x46546C67:
        res["error"] = "Not a GLB file"
        return res
    jlen = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + jlen])
    boff = 20 + jlen
    blen = struct.unpack_from("<I", raw, boff)[0]
    bin_ = raw[boff + 8: boff + 8 + blen]

    CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def acc(i):
        a = gltf["accessors"][i]
        bv = gltf["bufferViews"][a["bufferView"]]
        n, dt = NC[a["type"]], np.dtype(CT[a["componentType"]])
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", n * dt.itemsize)
        out = np.empty((a["count"], n), np.float32)
        for k in range(a["count"]):
            out[k] = np.frombuffer(bin_, dt, n, off + k * stride)
        return out if n > 1 else out[:, 0]

    if not gltf.get("animations") or not gltf.get("skins"):
        res["error"] = "GLB has no skinned animation"
        return res
    nodes = gltf["nodes"]
    anim = gltf["animations"][0]
    chans = {}
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        chans[(ch["target"]["node"], ch["target"]["path"])] = (acc(s["input"]), acc(s["output"]))
    times = max((v[0] for v in chans.values()), key=len)

    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    order, seen = [], set()

    def visit(i):
        if i in seen:
            return
        if i in parent:
            visit(parent[i])
        seen.add(i)
        order.append(i)
    for i in range(len(nodes)):
        visit(i)

    def qmat(q):
        x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def sample(i, path, default, tf):
        if (i, path) not in chans:
            return np.array(nodes[i].get(path, default), float)
        ts, vs = chans[(i, path)]
        return np.array([np.interp(tf, ts, vs[:, c]) for c in range(vs.shape[1])])

    joints = gltf["skins"][0]["joints"]
    T = len(times)
    out = np.zeros((T, len(joints), 3), np.float32)
    for f in range(T):
        Mw = {}
        tf = float(times[f])
        for i in order:
            t = sample(i, "translation", [0, 0, 0], tf)
            r = sample(i, "rotation", [0, 0, 0, 1], tf)
            s = sample(i, "scale", [1, 1, 1], tf)
            M = np.eye(4)
            M[:3, :3] = qmat(np.asarray(r, float)) * np.asarray(s, float)
            M[:3, 3] = t
            Mw[i] = Mw[parent[i]] @ M if i in parent else M
        for k, j in enumerate(joints):
            p = Mw[j][:3, 3]
            out[f, k] = (p[0], -p[2], p[1])          # glTF Y-up -> Z-up
    jset = {j: k for k, j in enumerate(joints)}
    res["edges"] = [(jset[parent[j]], k) for k, j in enumerate(joints) if parent.get(j) in jset]
    res["joints"] = out
    res["fps"] = (T - 1) / max(float(times[-1] - times[0]), 1e-6)
    return res


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def run_gui(a) -> int:
    import cv2
    from PyQt5 import QtWidgets, QtCore, QtGui
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    def pick(title, flt):
        return QtWidgets.QFileDialog.getOpenFileName(None, title, str(BASE_DIR), flt)[0]

    video = a.video or pick("Select Video", "Video Files (*.mp4 *.mov *.avi *.mkv *.webm)")
    if not video:
        return 0

    # ---- pose extraction with a progress dialog
    dlg = QtWidgets.QProgressDialog("Tracking the person in the video...", "Cancel", 0, 100)
    dlg.setWindowTitle("Video to 3D AI")
    dlg.setMinimumDuration(0)
    dlg.setWindowModality(QtCore.Qt.ApplicationModal)

    class Cancelled(Exception):
        pass

    def progress(i, n):
        dlg.setMaximum(max(n, 1))
        dlg.setValue(min(i, n))
        QtWidgets.QApplication.processEvents()
        if dlg.wasCanceled():
            raise Cancelled()

    try:
        raw = mc.extract_auto(video, tracker=a.tracker, pick=a.person, model_complexity=a.complexity,
                              keep_frames_width=480, progress=progress)
    except Cancelled:
        return 0
    except Exception as e:
        QtWidgets.QMessageBox.critical(None, "Error", str(e))
        return 1
    dlg.close()
    motion = mc.process(raw, smooth=a.smooth, root_motion=not a.no_root_motion, lifter=a.lifter,
                        fix_flips=a.fix_flips)
    motion_path = str(Path(video).with_suffix("")) + "_motion.npz"
    mc.save_motion(motion, motion_path)

    try:
        blender = find_blender(a.blender)
    except RuntimeError as e:
        blender = None
        print(f"[WARNING] {e}")

    class Viewer(QtWidgets.QMainWindow):
        S = 420

        def __init__(self):
            super().__init__()
            self.frames = raw["frames"]
            self.T = len(self.frames)
            self.fps = float(motion["fps"])
            self.skel = motion["world"][:, mc.COCO17_FROM_MP] + motion["root"][:, None, :]
            self.skel[..., 2] -= self.skel[..., 2].min()
            self.glb = None
            self.cur = 0
            self.setWindowTitle("Video to 3D AI  |  Video - Skeleton - Animated Model")
            self.setStyleSheet("background:#1e1e1e; color:#ddd;")
            root = QtWidgets.QWidget()
            self.setCentralWidget(root)
            v = QtWidgets.QVBoxLayout(root)

            labels = QtWidgets.QHBoxLayout()
            for t in ("Original video", "3D skeleton (MediaPipe)", "Animated model (GLB)"):
                l = QtWidgets.QLabel(t)
                l.setAlignment(QtCore.Qt.AlignCenter)
                l.setStyleSheet("font-weight:bold; color:#aaa;")
                labels.addWidget(l)
            v.addLayout(labels)

            row = QtWidgets.QHBoxLayout()
            self.vid = QtWidgets.QLabel()
            self.vid.setFixedSize(self.S, self.S)
            self.vid.setAlignment(QtCore.Qt.AlignCenter)
            self.vid.setStyleSheet("background:#111;")
            row.addWidget(self.vid)
            self.ax1, self.c1 = self._axes(row)
            self.ax2, self.c2 = self._axes(row)
            v.addLayout(row)
            self.sk_art = self._init_plot(self.ax1, self.skel, mc.COCO17_EDGES, "#ff4444", "#4488ff")
            self.c1.draw()
            self.ax2.text2D(0.5, 0.5, "No model yet\nClick 'Rig & Animate'", transform=self.ax2.transAxes,
                            ha="center", color="#777")
            self.c2.draw()

            ctrl = QtWidgets.QHBoxLayout()
            self.play = QtWidgets.QPushButton("Play")
            self.play.clicked.connect(self.toggle)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.slider.setRange(0, self.T - 1)
            self.slider.valueChanged.connect(self.seek)
            self.info = QtWidgets.QLabel()
            for w in (self.play, self.slider, self.info):
                ctrl.addWidget(w)
            v.addLayout(ctrl)

            opts = QtWidgets.QHBoxLayout()
            self.autorig = QtWidgets.QCheckBox("Force auto-rig (ignore model's own skeleton)")
            self.preview = QtWidgets.QCheckBox("Render preview video")
            self.preview.setChecked(True)
            opts.addWidget(self.autorig)
            opts.addWidget(self.preview)
            v.addLayout(opts)

            btns = QtWidgets.QHBoxLayout()
            self.rig = QtWidgets.QPushButton("Rig && Animate 3D Model...")
            self.rig.setStyleSheet("background:#1e6e2e; padding:8px; font-weight:bold;")
            self.rig.clicked.connect(self.on_rig)
            self.rig.setEnabled(blender is not None)
            load = QtWidgets.QPushButton("Load Existing GLB...")
            load.setStyleSheet("background:#555; padding:8px;")
            load.clicked.connect(lambda: (lambda p: p and self.load_glb(p))(pick("Load GLB", "GLB (*.glb)")))
            btns.addWidget(self.rig)
            btns.addWidget(load)
            v.addLayout(btns)
            self.status = QtWidgets.QLabel("" if blender else "Blender not found - install it to rig models")
            self.status.setStyleSheet("color:#8a8;")
            v.addWidget(self.status)

            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(max(1, int(1000 / self.fps)))
            self.timer.timeout.connect(lambda: self.seek((self.cur + 1) % self.T))

        def _axes(self, row):
            fig = Figure(figsize=(self.S / 96, self.S / 96), dpi=96)
            fig.patch.set_facecolor("#111")
            canvas = FigureCanvas(fig)
            canvas.setFixedSize(self.S, self.S)
            ax = fig.add_subplot(111, projection="3d")
            ax.set_facecolor("#111")
            row.addWidget(canvas)
            return ax, canvas

        def _init_plot(self, ax, J, edges, cj, cb):
            ax.cla()
            ax.set_facecolor("#111")
            P = J.reshape(-1, 3)
            c = (P.max(0) + P.min(0)) / 2
            r = max((P.max(0) - P.min(0)).max() / 2, 0.5)
            ax.set_xlim(c[0] - r, c[0] + r)
            ax.set_ylim(c[1] - r, c[1] + r)
            ax.set_zlim(c[2] - r, c[2] + r)
            ax.view_init(elev=10, azim=-90)
            ax.tick_params(colors="#555", labelsize=6)
            for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                p.fill = False
            scat = ax.scatter([], [], [], c=cj, s=12)
            lines = [ax.plot([], [], [], c=cb, lw=1.5)[0] for _ in edges]
            return scat, lines, edges

        @staticmethod
        def _update(art, p):
            scat, lines, edges = art
            scat._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
            for ln, (i, j) in zip(lines, edges):
                ln.set_data([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]])
                ln.set_3d_properties([p[i, 2], p[j, 2]])

        def seek(self, i):
            i = max(0, min(int(i), self.T - 1))
            self.cur = i
            f = cv2.cvtColor(self.frames[i], cv2.COLOR_BGR2RGB)
            h, w, _ = f.shape
            img = QtGui.QImage(f.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
            self.vid.setPixmap(QtGui.QPixmap.fromImage(img).scaled(
                self.S, self.S, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
            self._update(self.sk_art, self.skel[i])
            self.c1.draw_idle()
            if self.glb is not None:
                J = self.glb["joints"]
                self._update(self.glb_art, J[min(i, len(J) - 1)])
                self.c2.draw_idle()
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
            self.info.setText(f"{i + 1} / {self.T}")

        def toggle(self):
            if self.timer.isActive():
                self.timer.stop()
                self.play.setText("Play")
            else:
                self.timer.start()
                self.play.setText("Pause")

        def load_glb(self, path):
            data = load_glb_animation(path)
            if data["error"]:
                QtWidgets.QMessageBox.warning(self, "GLB", data["error"])
                return
            self.glb = data
            self.glb_art = self._init_plot(self.ax2, data["joints"], data["edges"], "#ff8800", "#ffaa44")
            self.seek(self.cur)

        def on_rig(self):
            model = pick("Select 3D Model (rigged or unrigged)", MODEL_FILTER)
            if not model:
                return
            out = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Animated Model", str(Path(model).with_name(Path(model).stem + "_animated.glb")),
                "glTF Binary (*.glb);;FBX (*.fbx);;Blender (*.blend)")[0]
            if not out:
                return
            preview = str(Path(out).with_suffix("")) + "_preview.mp4" if self.preview.isChecked() else None
            self.rig.setEnabled(False)
            self.timer.stop()

            def on_line(line):
                self.status.setText(line[:140])
                QtWidgets.QApplication.processEvents()

            ok = run_blender(blender_cmd(blender, model, motion_path, out, preview,
                                         self.autorig.isChecked(), not a.no_root_motion), on_line)
            self.rig.setEnabled(True)
            if not ok:
                QtWidgets.QMessageBox.critical(self, "Blender", "Blender pipeline failed - see the console log.")
                return
            msg = f"Animated model saved:\n{out}"
            if preview and Path(preview).exists():
                cmp_path = str(Path(preview).with_name(Path(preview).stem + "_compare.mp4"))
                if side_by_side(video, preview, cmp_path):
                    msg += f"\n\nComparison video:\n{cmp_path}"
            self.status.setText("Done.")
            if out.lower().endswith(".glb"):
                self.load_glb(out)
            QtWidgets.QMessageBox.information(self, "Done", msg)

    win = Viewer()
    win.show()
    win.seek(0)
    return app.exec_()


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Animate a 3D model (rigged or not) like the person in a video.")
    p.add_argument("--video", help="input video (GUI asks if omitted)")
    p.add_argument("--model", help="3D model: .obj .fbx .glb .gltf .dae .blend (rigged or unrigged)")
    p.add_argument("--output", help="animated output: .glb (default) / .fbx / .blend")
    p.add_argument("--preview", help="render a preview .mp4 of the animated model")
    p.add_argument("--compare", action="store_true", help="also write video|preview side-by-side mp4")
    p.add_argument("--views", default="front",
                   help="preview camera angles, comma list of front,side,back,top,threequarter "
                        "(e.g. --views front,side,top,threequarter)")
    p.add_argument("--preview-res", type=int, default=720)
    p.add_argument("--tracker", default="auto", choices=("auto", "rtmpose", "mediapipe"),
                   help="2D tracking: rtmpose (person detector + tracker + RTMPose, best; "
                        "needs rtmlib + onnxruntime) or mediapipe. auto = rtmpose if installed")
    p.add_argument("--person", default=None, metavar="X,Y",
                   help="which dancer to follow in a group video: a point on them in the first "
                        "frame, as fractions of width,height (e.g. 0.5,0.6). Default: the largest person")
    p.add_argument("--fix-flips", action="store_true",
                   help="experimental: correct frames where the left/right sides are swapped")
    p.add_argument("--lifter", default="auto", choices=mc.LIFTERS,
                   help="3D depth source: videopose3d (best, needs torch), bones (2D heuristic), "
                        "none (MediaPipe's own z). auto = videopose3d if torch is installed")
    p.add_argument("--blend", help="also save the Blender scene (.blend)")
    p.add_argument("--motion", help="where to write/read the motion .npz")
    p.add_argument("--reuse-motion", action="store_true", help="skip tracking if the motion file exists")
    p.add_argument("--force-autorig", action="store_true", help="ignore the model's own skeleton")
    p.add_argument("--no-root-motion", action="store_true", help="keep the character in place")
    p.add_argument("--complexity", type=int, default=2, choices=(0, 1, 2), help="MediaPipe model (2 = most accurate)")
    p.add_argument("--smooth", type=float, default=1.0, help="temporal smoothing (frames at 30 fps)")
    p.add_argument("--blender", help="path to blender executable")
    p.add_argument("--no-gui", action="store_true")
    a = p.parse_args()
    if a.person:
        try:
            a.person = tuple(float(v) for v in a.person.split(","))
            assert len(a.person) == 2 and all(0 <= v <= 1 for v in a.person)
        except (ValueError, AssertionError):
            p.error("--person must be X,Y fractions between 0 and 1, e.g. 0.5,0.6")

    if a.video and a.model:
        if not a.output:
            a.output = str(Path(a.model).with_name(Path(a.model).stem + "_animated.glb"))
        for f, what in ((a.video, "video"), (a.model, "model")):
            if not Path(f).exists():
                p.error(f"{what} file not found: {f}")
        try:
            sys.exit(run_headless(a))
        except RuntimeError as e:          # expected failures: no person, unreadable file...
            print(f"\n[ERROR] {e}")
            sys.exit(1)
    if a.no_gui:
        p.error("--no-gui needs --video and --model")
    sys.exit(run_gui(a))


if __name__ == "__main__":
    main()
