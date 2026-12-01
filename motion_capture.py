"""
motion_capture.py - video -> 3D human motion (no GUI, no Blender).

Runs MediaPipe Pose on every frame and produces a motion file (.npz) that
blender_pipeline.py turns into an animated, rigged character.

Contents of the .npz:
    world   (T, 33, 3) float32  metric 3D landmarks, hip-centred, Blender axes
                                (X = right of screen, Y = away from camera, Z = up)
    vis     (T, 33)    float32  landmark visibility (0..1) after gap filling
    valid   (33,)      bool     landmark usable for most of the clip
    root    (T, 3)     float32  hip-centre trajectory in metres (Blender axes, Z = 0)
    fps     ()         float32
    size    (2,)       int32    video width, height

MediaPipe landmark ids used downstream:
    0 nose, 2/5 eyes, 7/8 ears, 11/12 shoulders, 13/14 elbows, 15/16 wrists,
    17/18 pinkies, 19/20 index fingers, 23/24 hips, 25/26 knees,
    27/28 ankles, 29/30 heels, 31/32 foot index (toes).   (even = right side)
"""

from __future__ import annotations

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

N_LM = 33
VIS_THRESHOLD = 0.35

# Segments used to estimate the metres-per-pixel ratio for root motion
_SCALE_SEGMENTS = [(11, 12), (23, 24), (11, 23), (12, 24),
                   (23, 25), (24, 26), (25, 27), (26, 28),
                   (11, 13), (12, 14)]


def extract(video_path: str, model_complexity: int = 2, keep_frames_width: int = 0,
            progress=None):
    """
    Run MediaPipe Pose over the video.

    Returns dict with raw arrays:
      img   (T,33,2) normalised image coords, world (T,33,3) MediaPipe world coords,
      vis (T,33), detected (T,) bool, fps, size (w,h), frames (list of downscaled BGR
      frames if keep_frames_width > 0, else []).
    """
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    img, world, vis, det, frames = [], [], [], [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks and res.pose_world_landmarks:
            lm = res.pose_landmarks.landmark
            wl = res.pose_world_landmarks.landmark
            img.append([[p.x, p.y] for p in lm])
            world.append([[p.x, p.y, p.z] for p in wl])
            vis.append([p.visibility for p in lm])
            det.append(True)
        else:
            img.append(np.zeros((N_LM, 2)))
            world.append(np.zeros((N_LM, 3)))
            vis.append(np.zeros(N_LM))
            det.append(False)
        if keep_frames_width:
            s = keep_frames_width / frame.shape[1]
            frames.append(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                          if s < 1 else frame)
        idx += 1
        if progress:
            progress(idx, total)
        elif idx % 50 == 0:
            print(f"  pose: {idx}/{total} frames", end="\r", flush=True)
    cap.release()
    pose.close()
    print()

    if not any(det):
        raise RuntimeError("No person was detected in the video.")

    return dict(
        img=np.asarray(img, np.float32),
        world=np.asarray(world, np.float32),
        vis=np.asarray(vis, np.float32),
        detected=np.asarray(det, bool),
        fps=float(fps),
        size=(w, h),
        frames=frames,
    )


# left/right landmark pairs, grouped so arms, legs and face can be un-flipped separately
_LR_GROUPS = {
    "face": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "arms": [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)],
}


def fix_left_right_flips(img: np.ndarray, world: np.ndarray, vis: np.ndarray, det: np.ndarray):
    """
    MediaPipe often swaps the person's left and right sides for a few frames when it
    cannot see the face (back to the camera, masks, fast turns). A real turn moves the
    two sides gradually across the image; a detector flip makes every pair jump at once.
    For each frame, keep or swap each group's labels, whichever continues the previous
    (already corrected) frame more smoothly in the image. Returns the number of swaps.
    """
    img, world, vis = img.copy(), world.copy(), vis.copy()
    swaps = 0
    prev = None
    for t in range(len(img)):
        if not det[t]:
            continue
        if prev is not None:
            for pairs in _LR_GROUPS.values():
                a = [p[0] for p in pairs]
                b = [p[1] for p in pairs]
                keep = np.linalg.norm(img[t, a] - img[prev, a], axis=1).sum() + \
                    np.linalg.norm(img[t, b] - img[prev, b], axis=1).sum()
                swap = np.linalg.norm(img[t, b] - img[prev, a], axis=1).sum() + \
                    np.linalg.norm(img[t, a] - img[prev, b], axis=1).sum()
                if swap < 0.6 * keep:
                    for arr in (img, world, vis):
                        arr[t, a + b] = arr[t, b + a]
                    swaps += 1
        prev = t
    return img, world, vis, swaps


def _fill_gaps(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Linearly interpolate x[t] (T, ...) over time where ok[t] is False."""
    T = len(x)
    if ok.all() or not ok.any():
        return x
    t = np.arange(T)
    flat = x.reshape(T, -1).copy()
    for c in range(flat.shape[1]):
        flat[~ok, c] = np.interp(t[~ok], t[ok], flat[ok, c])
    return flat.reshape(x.shape)


# Limb chains (parent, child), processed in order from the torso outwards
LIMB_CHAIN = [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
              (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
              (23, 25), (25, 27), (27, 29), (27, 31),
              (24, 26), (26, 28), (28, 30), (28, 32)]
_MIRROR = {11: 12, 13: 14, 15: 16, 17: 18, 19: 20, 21: 22, 23: 24, 25: 26, 27: 28,
           29: 30, 31: 32}
_MIRROR.update({v: k for k, v in list(_MIRROR.items())})
# segments used for the metres-per-pixel scale (long, reliably tracked)
_SCALE_BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27),
                (24, 26), (26, 28), (11, 23), (12, 24), (11, 12), (23, 24)]


def lift_limbs(world_b: np.ndarray, px: np.ndarray, vis: np.ndarray, fps: float) -> np.ndarray:
    """
    MediaPipe's 2D landmarks are accurate but its depth (z) is not: it underestimates
    limbs pointing at the camera (knee lifts, arms forward) and tilts shins backwards.

    For every limb bone we keep a constant length L (median over the clip, averaged
    left/right) and take the screen-plane part of the bone from the 2D track scaled to
    metres. Depth is whatever remains: d = sqrt(L^2 - planar^2), using the sign of
    MediaPipe's own depth (toward / away from the camera).
    """
    from scipy.ndimage import median_filter
    out = world_b.copy()
    win = max(3, int(fps) | 1)

    def wlen(a, b):
        return np.linalg.norm(world_b[:, a] - world_b[:, b], axis=1)

    def plen(a, b):
        return np.linalg.norm(px[:, a] - px[:, b], axis=1)

    # pass 1: rough metres/pixel from the torso (rarely foreshortened much)
    sh_mid, hip_mid = (px[:, 11] + px[:, 12]) / 2, (px[:, 23] + px[:, 24]) / 2
    torso_px = np.linalg.norm(sh_mid - hip_mid, axis=1)
    torso_m = np.median(np.linalg.norm((world_b[:, 11] + world_b[:, 12]) / 2 -
                                       (world_b[:, 23] + world_b[:, 24]) / 2, axis=1))
    s0 = median_filter(torso_m / np.maximum(torso_px, 1e-6), size=win, mode="nearest")

    # constant, symmetric bone lengths measured from the 2D track: every bone is seen
    # (nearly) side-on at some point in the clip, so a high percentile of its
    # on-screen length is its true length. MediaPipe's own 3D lengths are biased
    # toward an average body and do not fit stylised or unusual proportions.
    L = {}
    for a, b in LIMB_CHAIN + _SCALE_BONES:
        ma, mb = _MIRROR.get(a, a), _MIRROR.get(b, b)
        la = np.percentile(plen(a, b) * s0, 90)
        lb = np.percentile(plen(ma, mb) * s0, 90)
        L[(a, b)] = float(max(la, lb))
        if L[(a, b)] < 1e-3:
            L[(a, b)] = float(np.median(wlen(a, b)))

    # pass 2: metres per pixel for each frame: bones are never longer on screen than
    # their true length, so L / pixel_length >= true scale; take a low percentile
    ratios = []
    for a, b in _SCALE_BONES:
        pl = np.linalg.norm(px[:, a] - px[:, b], axis=1)
        ok = (pl > 3) & (np.minimum(vis[:, a], vis[:, b]) >= VIS_THRESHOLD)
        ratios.append(np.where(ok, L[(a, b)] / np.maximum(pl, 1e-6), np.nan))
    ratios = np.stack(ratios, 1)
    s = np.nanpercentile(ratios, 20, axis=1)
    good = np.isfinite(s)
    if not good.any():
        return world_b
    s = _fill_gaps(np.nan_to_num(s), good)
    # camera distance changes slowly: running median over ~1 s, then smooth
    s = median_filter(s, size=win, mode="nearest")
    s = gaussian_filter1d(s, sigma=max(fps / 6.0, 1.0), mode="nearest")

    for a, b in LIMB_CHAIN:
        Lab = L[(a, b)]
        d2 = px[:, b] - px[:, a]
        planar = np.stack([d2[:, 0] * s, -d2[:, 1] * s], 1)          # (X, Z) metres
        pl = np.linalg.norm(planar, axis=1)
        over = pl > Lab
        planar[over] *= (Lab / pl[over])[:, None]
        pl = np.minimum(pl, Lab)
        depth_mag = np.sqrt(np.maximum(Lab ** 2 - pl ** 2, 0.0))
        mp_depth = world_b[:, b, 1] - world_b[:, a, 1]
        # sign from MediaPipe, smoothed so near-zero depths do not flicker
        sign = np.sign(gaussian_filter1d(mp_depth, sigma=max(fps / 15.0, 1.0), mode="nearest"))
        sign[sign == 0] = 1.0
        v = np.stack([planar[:, 0], sign * depth_mag, planar[:, 1]], 1)
        out[:, b] = out[:, a] + v
    return out


def apply_videopose3d(world_b: np.ndarray, px: np.ndarray, w: int, h: int, fps: float = 50.0) -> np.ndarray:
    """VideoPose3D (temporal CNN) body joints, merged into the 33-landmark layout."""
    import videopose3d as vp
    P = vp.predict(px[:, COCO17_FROM_MP], w, h, fps)               # (T,17,3) camera axes, metres
    return _merge_h36m(world_b, P)


def _halpe_from_33(img: np.ndarray, vis: np.ndarray, w: int, h: int) -> np.ndarray:
    """Approximate Halpe-26 from the 33-landmark track (when RTMPose was not used)."""
    px = img * np.array([w, h], np.float32)
    out = np.zeros((len(px), 26, 3), np.float32)
    import pose2d
    for hi, mi in pose2d.HALPE_TO_MP.items():
        out[:, hi, :2], out[:, hi, 2] = px[:, mi], vis[:, mi]
    sh, hp = (px[:, 11] + px[:, 12]) / 2, (px[:, 23] + px[:, 24]) / 2
    ear = (px[:, 7] + px[:, 8]) / 2
    out[:, 18, :2], out[:, 19, :2] = sh, hp
    out[:, 17, :2] = ear + (ear - sh) * 0.6                         # head top
    out[:, 17:20, 2] = np.minimum(vis[:, 11], vis[:, 23])[:, None]
    return out


def _fill_halpe(halpe: np.ndarray, det: np.ndarray) -> np.ndarray:
    """
    Frames where the dancer was not tracked (left the frame, hidden) have all-zero
    keypoints. Interpolate / hold them from the neighbouring tracked frames and give them
    a low confidence, so the 3D model bridges the gap instead of collapsing.
    """
    out = halpe.copy()
    ok = det & (halpe[..., 2].max(axis=1) > 0.05)
    if ok.all() or not ok.any():
        return out
    out[..., :2] = _fill_gaps(halpe[..., :2], ok)
    out[~ok, :, 2] = 0.1
    return out


def apply_motionbert(world_b: np.ndarray, halpe: np.ndarray) -> np.ndarray:
    """MotionBERT (transformer) body joints, rescaled to metres, merged into 33 layout."""
    import motionbert as mb
    P = mb.predict(halpe)                                          # normalised units
    # metres: match MediaPipe's median torso length (pelvis -> thorax)
    torso_mb = np.median(np.linalg.norm(P[:, 8] - P[:, 0], axis=1))
    torso_mp = np.median(np.linalg.norm((world_b[:, 11] + world_b[:, 12]) / 2 -
                                        (world_b[:, 23] + world_b[:, 24]) / 2, axis=1))
    if not np.isfinite(torso_mp) or torso_mp < 0.2:
        torso_mp = 0.5
    return _merge_h36m(world_b, P * (torso_mp / max(torso_mb, 1e-6)))


def _merge_h36m(world_b: np.ndarray, P: np.ndarray) -> np.ndarray:
    """
    Put a Human3.6M-17 body estimate (camera axes) into the 33-landmark layout (Blender
    axes) and re-attach MediaPipe's hand, foot and face points (their local shape is kept).
    """
    import videopose3d as vp
    Pb = np.stack([P[..., 0], P[..., 2], -P[..., 1]], axis=-1)     # -> Blender axes
    out = world_b.copy()
    for hj, mj in vp.H36M_TO_MP.items():
        out[:, mj] = Pb[:, hj]
    attach = {15: (17, 19, 21), 16: (18, 20, 22), 27: (29, 31), 28: (30, 32)}
    for base, pts in attach.items():
        for p in pts:
            out[:, p] = out[:, base] + (world_b[:, p] - world_b[:, base])
    sh_old = (world_b[:, 11] + world_b[:, 12]) / 2
    sh_new = (out[:, 11] + out[:, 12]) / 2
    for p in range(11):                                             # face landmarks
        out[:, p] = sh_new + (world_b[:, p] - sh_old)
    return out


def level_camera_tilt(world_b: np.ndarray, max_deg: float = 30.0) -> np.ndarray:
    """
    Pose estimators work in camera axes, so a camera looking down/up makes the whole body
    lean. Rotate so the clip's median spine direction is vertical (pitch and roll only).
    """
    spine = (world_b[:, 11] + world_b[:, 12]) / 2 - (world_b[:, 23] + world_b[:, 24]) / 2
    v = np.median(spine, axis=0)
    v = v / (np.linalg.norm(v) + 1e-9)
    pitch = np.clip(np.arctan2(v[1], v[2]), -np.radians(max_deg), np.radians(max_deg))
    c, s = np.cos(pitch), np.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)
    v2 = Rx @ v
    roll = np.clip(np.arctan2(v2[0], v2[2]), -np.radians(max_deg), np.radians(max_deg))
    c, s = np.cos(-roll), np.sin(-roll)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    R = Ry @ Rx
    return (world_b @ R.T).astype(np.float32)


AUTO_LIFTER = "ensemble_mb"  # best on the ground-truth benchmark (tests/): MotionBERT + MediaPipe
LIFTERS = ("auto", "ensemble", "motionbert", "ensemble_mb", "ensemble3", "videopose3d", "bones", "none")


def process(raw: dict, smooth: float = 1.0, root_motion: bool = True,
            focal_factor: float = 1.0, lifter: str = "auto", fix_flips: bool = False) -> dict:
    """
    Clean the raw tracking output into a motion dict (see module docstring).

    smooth        temporal Gaussian sigma in frames at 30 fps (scaled by real fps)
    root_motion   estimate the hip trajectory across the floor from the 2D track
    focal_factor  assumed focal length in units of image width (1.0 ~ 53 deg FOV)
    lifter        3D source for the body:
                    videopose3d / motionbert   learned 2D->3D models
                    none                       MediaPipe's own 3D
                    ensemble                   VideoPose3D + MediaPipe averaged
                    ensemble_mb                MotionBERT + MediaPipe averaged
                    ensemble3                  all three averaged
                    bones                      2D bone-length heuristic
                    auto                       best available (see AUTO_LIFTER)
    fix_flips     experimental left/right flip correction (helps when the face is
                  visible, can hurt when it never is)
    """
    if fix_flips:
        img_, world_, vis_, n = fix_left_right_flips(raw["img"], raw["world"], raw["vis"], raw["detected"])
        raw = dict(raw, img=img_, world=world_, vis=vis_)
        print(f"left/right flips corrected: {n}")
    if lifter == "auto":
        try:
            import videopose3d as vp
            lifter = AUTO_LIFTER if vp.available() else "none"
        except ImportError:
            lifter = "none"
    print(f"3D lifting: {lifter}")
    img, world, vis, det = raw["img"], raw["world"], raw["vis"], raw["detected"]
    fps = raw["fps"]
    w, h = raw["size"]
    T = len(world)

    # --- per-landmark gap filling (undetected frames + low-visibility landmarks)
    vis = vis.copy()
    vis[~det] = 0.0
    good = vis >= VIS_THRESHOLD                      # (T,33)
    valid = good.mean(axis=0) > 0.2                  # usable for >20 % of the clip
    world = world.copy()
    img = img.copy()
    mp_ok = raw.get("mp_ok")
    if mp_ok is not None and mp_ok.any():
        # 2D came from RTMPose; MediaPipe's 3D has its own gaps -> fill them over time
        world = _fill_gaps(world, mp_ok)
    for j in range(N_LM):
        if good[:, j].any():
            if mp_ok is None:
                world[:, j] = _fill_gaps(world[:, j], good[:, j])
            img[:, j] = _fill_gaps(img[:, j], good[:, j])
    # Frames before first / after last detection: hold edge values
    vis_filled = np.where(good, vis, 0.5 * VIS_THRESHOLD)

    # --- temporal smoothing (fps aware)
    sigma = max(smooth * fps / 30.0, 0.0)
    if sigma > 0 and T > 3:
        world = gaussian_filter1d(world, sigma=sigma, axis=0, mode="nearest")
        img = gaussian_filter1d(img, sigma=sigma, axis=0, mode="nearest")

    # --- MediaPipe world (x right, y down, z away from camera) -> Blender (x, z, -y)
    world_b = np.stack([world[..., 0], world[..., 2], -world[..., 1]], axis=-1)

    # --- better depth: MediaPipe's own z is weak (knee lifts, arms toward the camera)
    px_all = img * np.array([w, h], np.float32)
    if lifter == "videopose3d":
        world_b = apply_videopose3d(world_b, px_all, w, h, fps)
    elif lifter in ("motionbert", "ensemble", "ensemble_mb", "ensemble3"):
        # averages are taken after levelling each estimate, so camera tilt does not bias them
        halpe = raw.get("halpe")
        if halpe is None or len(halpe) != len(world_b):
            halpe = _halpe_from_33(img, vis_filled, w, h)
        else:
            halpe = _fill_halpe(halpe, det)
        parts = []
        if lifter in ("motionbert", "ensemble_mb", "ensemble3"):
            parts.append(level_camera_tilt(apply_motionbert(world_b, halpe)))
        if lifter in ("ensemble", "ensemble3"):
            parts.append(level_camera_tilt(apply_videopose3d(world_b, px_all, w, h, fps)))
        if lifter != "motionbert":
            parts.append(level_camera_tilt(world_b))
        world_b = np.mean(parts, axis=0).astype(np.float32)
    elif lifter == "bones":
        world_b = lift_limbs(world_b, px_all, vis_filled, fps)
    world_b = level_camera_tilt(world_b)

    # --- root trajectory from the 2D hip track
    root = np.zeros((T, 3), np.float32)
    if root_motion:
        px = img * np.array([w, h], np.float32)       # pixels
        ratios = []
        for a, b in _SCALE_SEGMENTS:
            pix = np.linalg.norm(px[:, a] - px[:, b], axis=1)
            met = np.linalg.norm(world[:, a, :2] - world[:, b, :2], axis=1)
            r = np.where(pix > 5, met / np.maximum(pix, 1e-6), np.nan)
            ratios.append(r)
        r = np.nanmedian(np.stack(ratios, 1), axis=1)            # metres / pixel
        r = _fill_gaps(np.nan_to_num(r, nan=0.0), np.isfinite(r) & (r > 0))
        r = gaussian_filter1d(r, sigma=max(fps / 3.0, 1.0), mode="nearest")
        f = focal_factor * w
        hip_px = (px[:, 23] + px[:, 24]) / 2.0
        X = (hip_px[:, 0] - w / 2.0) * r
        Z = f * r                                                # camera distance
        root[:, 0] = X - X[0]
        root[:, 1] = Z - Z[0]
        root = gaussian_filter1d(root, sigma=max(sigma, 1.0), axis=0, mode="nearest")

    return dict(world=world_b.astype(np.float32), vis=vis_filled.astype(np.float32),
                valid=valid, root=root.astype(np.float32), fps=np.float32(fps),
                size=np.array([w, h], np.int32))


def save_raw(raw: dict, path: str) -> None:
    """Cache MediaPipe output so re-processing does not need to re-run tracking."""
    extra = {k: raw[k] for k in ("mp_ok", "boxes", "halpe") if k in raw}
    np.savez_compressed(path, img=raw["img"], world=raw["world"], vis=raw["vis"],
                        detected=raw["detected"], fps=raw["fps"], size=np.array(raw["size"]), **extra)


def load_raw(path: str) -> dict:
    d = np.load(path)
    out = dict(img=d["img"], world=d["world"], vis=d["vis"], detected=d["detected"],
               fps=float(d["fps"]), size=tuple(int(x) for x in d["size"]), frames=[])
    for k in ("mp_ok", "boxes", "halpe"):
        if k in d.files:
            out[k] = d[k]
    return out


def extract_auto(video_path: str, tracker: str = "auto", pick=None, model_complexity: int = 2,
                 keep_frames_width: int = 0, progress=None) -> dict:
    """tracker: 'rtmpose' (detector + person tracking + RTMPose 2D, best), 'mediapipe', or 'auto'."""
    if tracker == "auto":
        import pose2d
        tracker = "rtmpose" if pose2d.available() else "mediapipe"
    print(f"2D tracking: {tracker}")
    if tracker == "rtmpose":
        import pose2d
        return pose2d.extract(video_path, pick=pick, model_complexity=model_complexity,
                              keep_frames_width=keep_frames_width, progress=progress)
    return extract(video_path, model_complexity=model_complexity,
                   keep_frames_width=keep_frames_width, progress=progress)


def save_motion(motion: dict, path: str) -> None:
    np.savez_compressed(path, **motion)
    print(f"Motion saved -> {path}  ({len(motion['world'])} frames @ {float(motion['fps']):.2f} fps)")


# COCO-17 subset for the skeleton viewer
COCO17_FROM_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO17_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 7), (7, 9),
                (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
                (11, 13), (13, 15), (12, 14), (14, 16)]
