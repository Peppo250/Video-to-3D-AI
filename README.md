# 🎥 Video to 3D AI

Feed it **a video of a person dancing** and **a 3D character model**. It rigs the model (or uses the rig it already has) and animates it to move like the person in the video. No motion-capture hardware or GPU needed.

![Dance video (left) driving an auto-rigged 3D model, front and side view](docs/demo.gif)

*Left: input video. Middle and right: `Guy_HighPoly.obj`, auto-rigged and animated, seen from the front and the side.*

## Quick start

The repo includes sample inputs: `Dance Video.mp4`, `99591-655952664_tiny.mp4`, `Guy_HighPoly.obj` and `female_skeleton_first_anatomy_study.OBJ`. After [installing](#install):

```powershell
python ai_project.py --video "Dance Video.mp4" --model Guy_HighPoly.obj --output out/guy.glb --preview out/guy.mp4 --views front,side --compare
```

This writes:
- `out/guy.glb`: the rigged, animated model
- `out/guy_compare.mp4`: the video next to the animated model

```
video ─► person detector (YOLOX) + tracker ─► RTMPose 2D (body + feet) ─┐
                     │ (same dancer, even in group videos)               ├─► MotionBERT 3D ─┐
                     └──────────────► MediaPipe on that dancer ─────────┴─► MediaPipe 3D ──┴─► averaged, levelled,
                                                                                               smoothed motion (.npz)
model ─► Blender (headless) ─► existing rig? ─ yes ─► find humanoid bones by skeleton shape (any naming)
                                     │ no
                                     └─► auto-rig: scale, face -Y, fit skeleton to the body shape,
                                         heat-weight skinning (watertight proxy for clothes / shells)
                                                         │
                     retarget every frame: limb directions + hips/chest/head orientation,
                     root motion with feet kept on the floor
                                                         │
                     animated .glb / .fbx / .blend  (+ multi-angle preview, side-by-side video)
```

## Accuracy

Measured against ground truth: textured characters dancing a fast 438-frame samba, rendered from a front and a raised 35° camera (`tests/`).

| Pipeline | Limb direction error | PA-MPJPE | Facing error | Jitter (1.0 = like truth) |
|---|---|---|---|---|
| MediaPipe only (original approach) | 24.0–24.7° | 74–78 mm | 10–12° | 1.6 |
| **Current default** (RTMPose + MotionBERT + MediaPipe) | **18.3–19.6°** | **55–60 mm** | **9–10°** | **1.0** |
| Retargeting alone, fed perfect 3D | 2.3° | 8 mm | 0.2° | 0.96 |

Retargeting is nearly exact; what remains is the limit of estimating 3D from one camera.

## Features

- **Robust tracking:** a person detector plus a tracker follow **one dancer**, even through group choreography with people crossing. Pick a specific dancer with `--person X,Y`.
- **Accurate 3D:** [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) 2D keypoints are lifted with [MotionBERT](https://github.com/Walter0807/MotionBERT), using about 8 s of context, and averaged with MediaPipe's 3D. This captures knee lifts, crouches and arms reaching toward the camera. Camera tilt and head pitch are levelled automatically.
- **Any rigged model:** keeps your skeleton and weights. Humanoid bones are found from the **skeleton's shape** (hips where the legs split, chest where the arms branch), so naming doesn't matter. Tested with:
  - Mixamo
  - numbered joints (CesiumMan)
  - stylized robots with IK feet (RobotExpressive)
  - names in the style of Rigify, VRM, Unreal and Blender
- **Any unrigged model** (`.obj`, `.fbx`, `.glb`, `.dae`, …):
  - automatic skeleton fitting (T-pose or A-pose, any facing direction)
  - skinning that survives clothes, open shells and anatomy models
- Retargeting doesn't depend on the rest pose, bone rolls or proportions, and it keeps each rig's own spine curve. Fingers and extra bones keep their rest pose.
- The character moves across the floor like the dancer, with feet kept on the ground (`--no-root-motion` keeps it in place).
- Exports GLB, FBX or `.blend`. Optional multi-angle preview render and a side-by-side comparison video.
- PyQt GUI: video, 3D skeleton and animated model panels.

## Install

Requirements:
- **Python 3.9–3.12** (MediaPipe has no wheels for 3.13+)
- **Blender 3.6+** (tested with 4.2 LTS)
- `ffmpeg` on PATH, only for the side-by-side video

```powershell
py -3.12 -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Model weights download once on first run:
- RTMPose and YOLOX (ONNX, about 150 MB) go to `~/.cache/rtmlib`.
- MotionBERT (64 MB, checksum-verified) goes to `models/`.

The pipeline degrades gracefully:
- without `rtmlib`, it tracks with MediaPipe only
- without `torch`, it uses MediaPipe's own 3D

**Licenses:** the default pipeline (MediaPipe, RTMPose/YOLOX, MotionBERT) is all Apache-2.0. The optional `--lifter videopose3d` / `ensemble` / `ensemble3` use VideoPose3D, which is **CC BY-NC 4.0** (non-commercial).

## Use

**Command line**

```powershell
python ai_project.py --video "Dance Video.mp4" --model Guy_HighPoly.obj --output out/guy.glb --preview out/guy.mp4 --compare
```

| Option | Meaning |
|---|---|
| `--output x.glb / x.fbx / x.blend` | animated result (default: `<model>_animated.glb`) |
| `--preview p.mp4` | render the animated model; `--compare` adds `p_compare.mp4` (video and model side by side) |
| `--views front,side,top,threequarter` | preview camera angles (also `back`); several views reveal depth errors that the front view hides |
| `--person 0.5,0.6` | in a group video, follow the dancer at this point in the first frame (fractions of width,height). Default: the largest person |
| `--tracker rtmpose / mediapipe` | 2D tracking (default: rtmpose when installed) |
| `--lifter ensemble_mb / motionbert / none / …` | 3D source (default `ensemble_mb`: MotionBERT + MediaPipe, best on the benchmark) |
| `--blend s.blend` | also save the Blender scene |
| `--force-autorig` | ignore the model's own skeleton and auto-rig it |
| `--no-root-motion` | animate in place (use for moving or panning cameras) |
| `--smooth 1.0` | temporal smoothing (1.0 matches real motion sharpness on the benchmark) |
| `--fix-flips` | experimental left/right flip correction |
| `--reuse-motion` | reuse the cached tracking (`*_raw.npz`) and only redo the 3D/cleanup step |
| `--blender PATH` | Blender executable (auto-detected otherwise) |

**GUI**

```powershell
python ai_project.py
```

Pick a video, scrub or play the tracked skeleton, then click **Rig & Animate 3D Model…** and pick any model. The animated GLB loads into the third panel.

**Blender only** (with an existing motion file):

```powershell
blender --background --python blender_pipeline.py -- --model char.fbx --motion clip_motion.npz --output out.glb --preview out.mp4
```

## Tests

| Command | What it does |
|---|---|
| `blender -b --python tests/render_gt.py -- …` | render a ground-truth dance video, saving the true joints in 3D and 2D |
| `python tests/run_matrix.py --only A` | accuracy: all 3D methods scored against ground truth |
| `python tests/run_matrix.py --only B` | robustness: 7 different models × 3 dances, with multi-angle renders |
| `python tests/sweep.py …` | tune settings against ground truth |

`tests/eval_gt.py` reports:
- limb and facing angle error
- MPJPE and PA-MPJPE
- acceleration error and jitter
- foot skating

## Files

| File | Role |
|---|---|
| `ai_project.py` | CLI and GUI entry point |
| `pose2d.py` | person detection and tracking, RTMPose 2D, MediaPipe on the tracked dancer |
| `motion_capture.py` | gap filling, 3D lifting and ensembling, tilt levelling, smoothing, root trajectory, `.npz` export (also MediaPipe-only tracking) |
| `motionbert.py` | MotionBERT inference (official preprocessing, overlapping windows, flip averaging) |
| `videopose3d.py` | VideoPose3D inference (optional lifter) |
| `blender_pipeline.py` | runs inside Blender: import, auto-rig or bone mapping, retarget, export, preview |
| `third_party/motionbert/` | vendored MotionBERT network (Apache-2.0) |

## Tips and limits

- Works best with the dancer fully in frame, a mostly static camera and the **face visible at least some of the time**.
- If the face is never visible (back view only, masks, faceless mannequins), single-camera tracking can't reliably tell the dancer's front from back. Left and right then get confused, and accuracy drops sharply. Measured on the benchmark: about 45° limb error instead of about 19°.
- If the dancer leaves the frame, the motion is bridged smoothly. Once someone reappears, the tracker picks up whoever is nearest to where the dancer was last seen. In a very narrow frame with several dancers, that can be a different person.
- A moving or panning camera shows up as wrong root motion. Use `--no-root-motion`.
- Depth (motion toward or away from the camera) is less precise than sideways motion.
- Fingers and facial animation aren't captured.
- For auto-rigging, the model should be a humanoid standing upright (T-pose or A-pose works best).
- Tracking takes about 0.3 s per frame on CPU: about 2–3 min for a 15 s clip at 30 fps.
