"""
motionbert.py - 2D keypoint track -> 3D body pose with MotionBERT (Zhu et al., ICCV 2023).

Uses the official finetuned 3D pose checkpoint (MotionBERT-Lite, Human3.6M, Apache-2.0)
and the network from third_party/motionbert. Preprocessing follows the authors'
in-the-wild script (infer_wild.py): Halpe-26 -> Human3.6M-17, 2D normalised to [-1, 1]
with keypoint confidence as a third channel, 243-frame clips, flip averaging. Clips
overlap here (and are blended) so long videos have no seams.
"""

from __future__ import annotations

import hashlib
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np

URL = ("https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pose3d/"
       "FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin")
SHA256 = "9811155371db4ca5d20f31a36a232d41012e12e1333882888a564d741861148f"
WEIGHTS = Path(__file__).resolve().parent / "models" / "motionbert_lite_h36m.bin"
CLIP = 243
LEFT, RIGHT = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]

_model = None


def available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _download():
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MotionBERT weights (64 MB) -> {WEIGHTS}")
    tmp = WEIGHTS.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if h != SHA256:
        tmp.unlink()
        raise RuntimeError("MotionBERT weights checksum mismatch - download corrupted")
    tmp.replace(WEIGHTS)


def _build():
    import torch
    import torch.nn as nn
    from third_party.motionbert.DSTformer import DSTformer
    if not WEIGHTS.exists():
        _download()
    m = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4,
                  norm_layer=partial(nn.LayerNorm, eps=1e-6), maxlen=CLIP, num_joints=17)
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_pos"].items()}
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def halpe_to_h36m(x: np.ndarray) -> np.ndarray:
    """(T, 26, C) Halpe-26 -> (T, 17, C) Human3.6M order (as in MotionBERT's dataset_wild.py)."""
    y = np.zeros((len(x), 17, x.shape[2]), np.float32)
    y[:, 0] = x[:, 19]
    y[:, 1], y[:, 2], y[:, 3] = x[:, 12], x[:, 14], x[:, 16]
    y[:, 4], y[:, 5], y[:, 6] = x[:, 11], x[:, 13], x[:, 15]
    y[:, 7] = (x[:, 18] + x[:, 19]) * 0.5
    y[:, 8], y[:, 9], y[:, 10] = x[:, 18], x[:, 0], x[:, 17]
    y[:, 11], y[:, 12], y[:, 13] = x[:, 5], x[:, 7], x[:, 9]
    y[:, 14], y[:, 15], y[:, 16] = x[:, 6], x[:, 8], x[:, 10]
    return y


def _normalise(m: np.ndarray) -> np.ndarray:
    """crop_scale from the MotionBERT repo: whole-clip box -> [-1, 1], scale_range [1, 1]."""
    out = m.copy()
    valid = m[m[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros_like(m)
    xmin, ymin = valid.min(0)
    xmax, ymax = valid.max(0)
    s = max(xmax - xmin, ymax - ymin)
    if s == 0:
        return np.zeros_like(m)
    xs, ys = (xmin + xmax - s) / 2, (ymin + ymax - s) / 2
    out[..., :2] = ((m[..., :2] - [xs, ys]) / s - 0.5) * 2
    return np.clip(out, -1, 1).astype(np.float32)


def _flip(d: np.ndarray) -> np.ndarray:
    f = d.copy()
    f[..., 0] *= -1
    f[..., LEFT + RIGHT, :] = f[..., RIGHT + LEFT, :]
    return f


def predict(halpe: np.ndarray) -> np.ndarray:
    """
    halpe: (T, 26, 3) Halpe-26 keypoints (x px, y px, confidence).
    Returns (T, 17, 3) Human3.6M joints, camera axes (x right, y down, z forward),
    pelvis at the origin, in MotionBERT's normalised units (rescale before mixing).
    """
    import torch
    global _model
    if _model is None:
        _model = _build()
    x = _normalise(halpe_to_h36m(halpe))
    T = len(x)
    out = np.zeros((T, 17, 3), np.float32)
    wsum = np.zeros((T, 1, 1), np.float32)
    stride = CLIP // 3
    starts = list(range(0, max(T - CLIP, 0) + 1, stride))
    if starts[-1] + CLIP < T:
        starts.append(T - CLIP)
    for st in starts:
        clip = x[st:st + CLIP]
        n = len(clip)
        batch = np.stack([clip, _flip(clip)])
        with torch.no_grad():
            pr = _model(torch.from_numpy(batch)).numpy()
        p = (pr[0] + _flip(pr[1])) / 2
        # triangular blending weights so overlapping clips join smoothly
        w = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(np.float32)[:, None, None]
        out[st:st + n] += p * w
        wsum[st:st + n] += w
    out /= np.maximum(wsum, 1e-6)
    return out - out[:, :1]
