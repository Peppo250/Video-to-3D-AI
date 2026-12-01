"""
pose2d.py - robust single-person 2D tracking for video-to-3D.

Per frame:
  1. YOLOX person detector (rtmlib, ONNX)                       -> all people
  2. tracker locks onto ONE dancer (largest person in the first frames, or a point you
     choose) and follows them by box overlap + motion prediction, so other people
     crossing the frame do not steal the track
  3. RTMPose (Halpe-26: body + feet) on that dancer             -> accurate 2D keypoints
  4. MediaPipe on a crop around the same dancer                 -> 3D hands/face/body cues

Models (Apache-2.0, OpenMMLab) are downloaded once by rtmlib to ~/.cache/rtmlib.
"""

from __future__ import annotations

import numpy as np
import cv2

MODES = {
    # (detector, pose model, pose input size)
    "balanced": (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        (640, 640),
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
        (192, 256)),
    "performance": (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip",
        (640, 640),
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip",
        (288, 384)),
}

# Halpe-26 index -> MediaPipe-33 landmark index
HALPE_TO_MP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16,
               11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,
               24: 29, 25: 30, 20: 31, 21: 32}


def available() -> bool:
    try:
        import rtmlib  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class PersonTracker:
    """Keeps one person's box across frames (IoU + constant-velocity prediction)."""

    REACQUIRE_AFTER = 8             # frames without a match before searching again

    def __init__(self, pick=None):
        self.pick = pick            # None = largest person, or (x, y) in [0,1] image coords
        self.box = None
        self.vel = np.zeros(4)
        self.lost = 0
        self.last_good = None       # last confirmed box, used to re-find the same dancer

    def update(self, boxes: np.ndarray, w: int, h: int):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        if self.box is not None and self.lost >= self.REACQUIRE_AFTER:
            # lost for a while: search the whole frame again, preferring someone where
            # (and as big as) the dancer was last seen
            if len(boxes):
                ref = self.last_good if self.last_good is not None else self.box
                rc = np.array([(ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2])
                rs = max(ref[3] - ref[1], 1.0)
                cost = [np.hypot((b[0] + b[2]) / 2 - rc[0], (b[1] + b[3]) / 2 - rc[1]) / max(w, h) +
                        0.5 * abs(np.log(max(b[3] - b[1], 1.0) / rs)) for b in boxes]
                self.box = boxes[int(np.argmin(cost))]
                self.vel = np.zeros(4)
                self.lost = 0
                self.last_good = self.box
                return self.box
            self.lost += 1
            return None
        if self.box is None:
            if not len(boxes):
                return None
            if self.pick is not None:
                px, py = self.pick[0] * w, self.pick[1] * h
                inside = [i for i, b in enumerate(boxes) if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
                cand = inside or list(range(len(boxes)))
                c = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes[cand]])
                i = cand[int(np.argmin(np.linalg.norm(c - [px, py], axis=1)))]
            else:
                i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
            self.box = boxes[i]
            return self.box
        pred = self.box + self.vel
        best, best_cost = None, 1e9
        diag = np.hypot(pred[2] - pred[0], pred[3] - pred[1]) + 1e-6
        for b in boxes:
            iou = _iou(pred, b)
            dc = np.hypot((b[0] + b[2] - pred[0] - pred[2]) / 2, (b[1] + b[3] - pred[1] - pred[3]) / 2) / diag
            size = abs(np.log(((b[2] - b[0]) * (b[3] - b[1]) + 1) / ((pred[2] - pred[0]) * (pred[3] - pred[1]) + 1)))
            cost = (1 - iou) + 0.5 * dc + 0.3 * size
            if cost < best_cost:
                best, best_cost = b, cost
        if best is not None and best_cost < 1.2:
            self.vel = 0.6 * self.vel + 0.4 * (best - self.box)
            self.box = best
            self.lost = 0
            self.last_good = best
        else:                       # missed detection: coast on the prediction (kept valid)
            pred = np.array([np.clip(pred[0], 0, w - 2), np.clip(pred[1], 0, h - 2),
                             np.clip(pred[2], 1, w), np.clip(pred[3], 1, h)])
            if pred[2] - pred[0] < 8 or pred[3] - pred[1] < 8:
                pred = self.box.copy()
            self.box = pred
            self.vel *= 0.5
            self.lost += 1
            if self.lost >= self.REACQUIRE_AFTER:
                return None
        return self.box


def _crop_box(box, w, h, pad=0.25):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x2, y2 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    return x1, y1, x2, y2


def extract(video_path: str, mode: str = "balanced", pick=None, model_complexity: int = 2, det_every: int = 4,
            keep_frames_width: int = 0, progress=None) -> dict:
    """
    Track one dancer through the video. Returns the same raw dict as
    motion_capture.extract (img, world, vis, detected, fps, size, frames) plus
    'boxes' (T,4) and 'mp_ok' (T,) = frames where MediaPipe's 3D was available.
    """
    from rtmlib import YOLOX, RTMPose
    import mediapipe as mp

    det_url, det_size, pose_url, pose_size = MODES[mode]
    detector = YOLOX(det_url, model_input_size=det_size, backend="onnxruntime", device="cpu")
    poser = RTMPose(pose_url, model_input_size=pose_size, backend="onnxruntime", device="cpu")
    mpose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=model_complexity,
                                   smooth_landmarks=True, min_detection_confidence=0.4,
                                   min_tracking_confidence=0.4)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = PersonTracker(pick)

    img, world, vis, det, mp_ok, boxes, frames, halpe = [], [], [], [], [], [], [], []
    idx = 0
    kp_box = None              # box around the tracked person's keypoints in the last frame
    since_det = det_every
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # The detector is the slowest stage: run it every `det_every` frames (and whenever
        # the keypoints look unreliable); in between, follow the person's own keypoints.
        if kp_box is None or since_det >= det_every:
            found = detector(frame)
            if isinstance(found, tuple):
                found = found[0]
            box = tracker.update(found if found is not None else [], w, h)
            since_det = 1
        else:
            tracker.vel = 0.6 * tracker.vel + 0.4 * (kp_box - tracker.box)
            tracker.box = kp_box
            tracker.lost = 0
            box = kp_box
            since_det += 1
        k33 = np.zeros((33, 2), np.float32)
        v33 = np.zeros(33, np.float32)
        w33 = np.zeros((33, 3), np.float32)
        h26 = np.zeros((26, 3), np.float32)            # raw Halpe-26 (x px, y px, score)
        good = box is not None and tracker.lost < tracker.REACQUIRE_AFTER
        mok = False
        if good:
            kp, sc = poser(frame, bboxes=[list(box)])
            kp, sc = kp[0], sc[0]
            sc = np.clip(sc / 1.0, 0, 1)           # SimCC confidence, roughly 0..1
            h26[:, :2], h26[:, 2] = kp, sc
            conf = sc > 0.3
            if conf.sum() >= 8 and np.median(sc) > 0.4:
                x0, y0 = kp[conf].min(0)
                x1_, y1_ = kp[conf].max(0)
                mw, mh = (x1_ - x0) * 0.15, (y1_ - y0) * 0.12
                kp_box = np.array([max(0, x0 - mw), max(0, y0 - mh), min(w, x1_ + mw), min(h, y1_ + mh)])
            else:
                kp_box = None                      # unsure -> run the detector next frame
            for hi, mi in HALPE_TO_MP.items():
                k33[mi] = kp[hi] / [w, h]
                v33[mi] = sc[hi]
            # MediaPipe on a crop around the same person: 3D cues + hands/face shape
            x1, y1, x2, y2 = _crop_box(box, w, h)
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                res = mpose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if res.pose_landmarks and res.pose_world_landmarks:
                    mok = True
                    lm, wl = res.pose_landmarks.landmark, res.pose_world_landmarks.landmark
                    w33[:] = [[p.x, p.y, p.z] for p in wl]
                    cw, ch = x2 - x1, y2 - y1
                    for i in (1, 3, 4, 6, 9, 10, 17, 18, 19, 20, 21, 22):   # not given by RTMPose
                        k33[i] = [(x1 + lm[i].x * cw) / w, (y1 + lm[i].y * ch) / h]
                        v33[i] = min(lm[i].visibility, 0.9)
            if not mok:                        # hands/face: approximate from body points
                for a, b in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):
                    k33[a] = k33[b]
                    v33[a] = 0.0
            boxes.append(box)
        else:
            boxes.append(np.zeros(4))
            kp_box = None
        img.append(k33)
        halpe.append(h26)
        vis.append(v33)
        world.append(w33)
        det.append(good)
        mp_ok.append(mok)
        if keep_frames_width:
            s = keep_frames_width / frame.shape[1]
            frames.append(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame)
        idx += 1
        if progress:
            progress(idx, total)
        elif idx % 25 == 0:
            print(f"  tracking: {idx}/{total} frames", end="\r", flush=True)
    cap.release()
    mpose.close()
    print()
    if not any(det):
        raise RuntimeError("No person was detected in the video.")
    return dict(img=np.asarray(img, np.float32), world=np.asarray(world, np.float32),
                vis=np.asarray(vis, np.float32), detected=np.asarray(det, bool),
                mp_ok=np.asarray(mp_ok, bool), boxes=np.asarray(boxes, np.float32),
                halpe=np.asarray(halpe, np.float32),
                fps=float(fps), size=(w, h), frames=frames)
