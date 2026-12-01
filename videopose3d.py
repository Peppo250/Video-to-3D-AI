"""
videopose3d.py - 2D keypoint track -> 3D body pose with VideoPose3D (Pavllo et al., CVPR 2019).

Uses Meta's pretrained temporal model (Human3.6M, COCO-17 input, 243-frame receptive field).
The network definition follows facebookresearch/VideoPose3D (TemporalModel). The code and
weights of that project are licensed CC BY-NC 4.0 (non-commercial use).

The weights are downloaded once to ./models/ and loaded in PyTorch's safe tensors-only mode.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

WEIGHTS_URL = "https://dl.fbaipublicfiles.com/video-pose-3d/pretrained_h36m_detectron_coco.bin"
WEIGHTS = Path(__file__).resolve().parent / "models" / "pretrained_h36m_detectron_coco.bin"

# COCO-17 input left/right pairs and Human3.6M-17 output left/right joints
KPS_LEFT, KPS_RIGHT = [1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16]
J_LEFT, J_RIGHT = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]

# Human3.6M joint -> MediaPipe landmark it replaces
H36M_TO_MP = {1: 24, 2: 26, 3: 28,          # right hip, knee, ankle
              4: 23, 5: 25, 6: 27,          # left  hip, knee, ankle
              11: 11, 12: 13, 13: 15,       # left  shoulder, elbow, wrist
              14: 12, 15: 14, 16: 16}       # right shoulder, elbow, wrist

_model = None


def available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _download():
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading VideoPose3D weights (68 MB) -> {WEIGHTS}")
    tmp = WEIGHTS.with_suffix(".part")
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    tmp.replace(WEIGHTS)


def _build():
    import torch
    import torch.nn as nn

    class TemporalModel(nn.Module):
        def __init__(self, joints=17, filter_widths=(3, 3, 3, 3, 3), channels=1024):
            super().__init__()
            self.expand_conv = nn.Conv1d(joints * 2, channels, filter_widths[0], bias=False)
            self.expand_bn = nn.BatchNorm1d(channels, momentum=0.1)
            self.pad = [filter_widths[0] // 2]
            convs, bns = [], []
            dil = filter_widths[0]
            for fw in filter_widths[1:]:
                self.pad.append((fw - 1) * dil // 2)
                convs += [nn.Conv1d(channels, channels, fw, dilation=dil, bias=False),
                          nn.Conv1d(channels, channels, 1, bias=False)]
                bns += [nn.BatchNorm1d(channels, momentum=0.1), nn.BatchNorm1d(channels, momentum=0.1)]
                dil *= fw
            self.layers_conv = nn.ModuleList(convs)
            self.layers_bn = nn.ModuleList(bns)
            self.shrink = nn.Conv1d(channels, joints * 3, 1)
            self.joints = joints

        def receptive_field(self):
            return 1 + 2 * sum(self.pad)

        def forward(self, x):                     # x: (B, T, J, 2)
            B, T = x.shape[:2]
            x = x.reshape(B, T, -1).permute(0, 2, 1)
            x = torch.relu(self.expand_bn(self.expand_conv(x)))
            for i in range(len(self.pad) - 1):
                p = self.pad[i + 1]
                res = x[:, :, p: x.shape[2] - p]
                x = torch.relu(self.layers_bn[2 * i](self.layers_conv[2 * i](x)))
                x = res + torch.relu(self.layers_bn[2 * i + 1](self.layers_conv[2 * i + 1](x)))
            x = self.shrink(x)
            return x.permute(0, 2, 1).reshape(B, -1, self.joints, 3)

    if not WEIGHTS.exists():
        _download()
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    m = TemporalModel()
    m.load_state_dict(ck["model_pos"])
    m.eval()
    return m


TRAIN_FPS = 50.0          # Human3.6M frame rate the model was trained at


def _resample(x: np.ndarray, n_out: int) -> np.ndarray:
    """Linear resampling along time of (T, ...) to n_out frames."""
    T = len(x)
    if n_out == T:
        return x
    src = np.linspace(0, T - 1, n_out)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (src - i0).reshape(-1, *([1] * (x.ndim - 1)))
    return (x[i0] * (1 - w) + x[i1] * w).astype(np.float32)


def predict(kps_px: np.ndarray, width: int, height: int, fps: float = TRAIN_FPS) -> np.ndarray:
    """
    kps_px: (T, 17, 2) COCO keypoints in pixels.
    Returns (T, 17, 3) Human3.6M joints in metres, camera axes (x right, y down, z forward),
    root (pelvis) at the origin. Uses horizontal-flip test-time augmentation. The input is
    resampled to the model's training frame rate (50 fps) and the result resampled back.
    """
    T = len(kps_px)
    if fps and abs(fps - TRAIN_FPS) > 1:
        n = max(2, int(round(T * TRAIN_FPS / fps)))
        pose = _predict(_resample(kps_px, n), width, height)
        return _resample(pose, T)
    return _predict(kps_px, width, height)


def _predict(kps_px, width, height):
    import torch
    global _model
    if _model is None:
        _model = _build()
    x = kps_px / width * 2 - np.array([1, height / width], np.float32)      # normalise
    pad = _model.receptive_field() // 2
    x = np.pad(x, ((pad, pad), (0, 0), (0, 0)), mode="edge").astype(np.float32)
    xf = x.copy()
    xf[..., 0] *= -1
    xf[:, KPS_LEFT + KPS_RIGHT] = xf[:, KPS_RIGHT + KPS_LEFT]
    with torch.no_grad():
        out = _model(torch.from_numpy(np.stack([x, xf]))).numpy()
    a, b = out[0], out[1]
    b[..., 0] *= -1
    b[:, J_LEFT + J_RIGHT] = b[:, J_RIGHT + J_LEFT]
    pose = (a + b) / 2
    pose -= pose[:, :1]
    return pose
