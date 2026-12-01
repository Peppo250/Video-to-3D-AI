"""
Run the full pipeline over several videos x models and collect results.

  venv\\Scripts\\python.exe tests\\run_matrix.py

Part A (accuracy): ground-truth samba videos -> retargeted onto the same character,
          scored against the true animation (tests/eval_gt.py), for each 3D lifter.
Part B (robustness): complex dances -> many different models (rigged with various
          skeletons, and unrigged/auto-rigged), with multi-angle preview renders.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = ROOT / "out" / "tests"
TD = ROOT / "testdata"
sys.path.insert(0, str(ROOT))
from ai_project import find_blender  # noqa: E402

BLENDER = find_blender()
LOG = OUT / "log.txt"


def run(cmd, tag):
    t = time.time()
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n===== {tag}\n$ {' '.join(map(str, cmd))}\n")
        log.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    dt = time.time() - t
    print(f"[{'ok ' if r.returncode == 0 else 'ERR'}] {tag}  ({dt:.0f}s)", flush=True)
    return r.returncode == 0


def pipeline(video, model, name, motion, extra=(), preview=True):
    out = OUT / f"{name}.glb"
    cmd = [PY, "ai_project.py", "--video", video, "--model", model, "--output", out,
           "--motion", motion, "--reuse-motion", "--blend", OUT / f"{name}.blend", *extra]
    if preview:
        cmd += ["--preview", OUT / f"{name}.mp4", "--views", "front,side", "--preview-res", "320", "--compare"]
    return run(cmd, f"pipeline {name}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("A", "B"), default=None)
    ap.add_argument("--lifters", default="videopose3d,none,bones")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.write_text("")
    res_file = OUT / "results.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else {}

    # ---------------- Part A: accuracy against ground truth
    # (clip, character it was rendered with): Xbot = realistic human proportions,
    # Michelle = cartoon proportions (big head, short arms)
    clips = [("ssamba_front", TD / "Soldier" / "Soldier.glb"), ("ssamba_angle", TD / "Soldier" / "Soldier.glb"),
             ("xsamba_front", TD / "Xbot" / "Xbot.glb"), ("xsamba_angle", TD / "Xbot" / "Xbot.glb"),
             ("samba_front", TD / "Michelle" / "Michelle.glb"), ("samba_angle", TD / "Michelle" / "Michelle.glb")]
    for clip, character in (clips if args.only != "B" else []):
        video = TD / "gt" / f"{clip}.mp4"
        gt = TD / "gt" / f"{clip}_gt.npz"
        raw_src = None
        for lifter in args.lifters.split(","):
            name = f"A_{clip}_{lifter}"
            motion = OUT / f"{name}_motion.npz"
            raw = OUT / f"{name}_motion_raw.npz"
            if raw_src and not raw.exists():
                shutil.copy(raw_src, raw)               # same tracking, different lifter
            ok = pipeline(video, character, name, motion, ["--lifter", lifter], preview=False)
            raw_src = raw_src or raw
            if ok:
                js = OUT / f"{name}_eval.json"
                run([BLENDER, "-b", "--factory-startup", "--python", ROOT / "tests" / "eval_gt.py", "--",
                     "--blend", OUT / f"{name}.blend", "--gt", gt, "--json", js], f"eval {name}")
                if js.exists():
                    results[name] = json.loads(js.read_text())

    # ---------------- Part B: many models x complex dances
    models = {
        "xbot": (TD / "Xbot" / "Xbot.glb", []),
        "robot": (TD / "RobotExpressive" / "RobotExpressive.glb", []),
        "cesium": (TD / "CesiumMan" / "CesiumMan.glb", []),
        "soldier": (TD / "Soldier" / "Soldier.glb", []),
        "xbot_autorig": (TD / "Xbot" / "Xbot.glb", ["--force-autorig"]),
        "guy_obj": (ROOT / "Guy_HighPoly.obj", []),
        "skeleton_obj": (ROOT / "female_skeleton_first_anatomy_study.OBJ", []),
    }
    videos = {
        "samba": (TD / "gt" / "samba_angle.mp4", OUT / "R_samba_angle_raw.npz"),
        "kpop": (TD / "real" / "kpop_66-80s.mp4", OUT / "F_kpop_raw.npz"),
        "fortnite": (ROOT / "Dance Video.mp4", None),
    }
    for vname, (video, raw_src) in (videos.items() if args.only != "A" else []):
        for mname, (model, extra) in models.items():
            name = f"B_{vname}_{mname}"
            motion = OUT / f"B_{vname}_motion.npz"
            raw = OUT / f"B_{vname}_motion_raw.npz"
            if raw_src and Path(raw_src).exists() and not raw.exists():
                shutil.copy(raw_src, raw)
            results[name] = {"ok": pipeline(video, model, name, motion, extra)}

    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("\nAccuracy (degrees, limb directions vs ground truth):")
    for k, v in results.items():
        if "limbs_all" in v:
            print(f"  {k:28s} limbs mean {v['limbs_all']['mean']:5.1f}  median {v['limbs_all']['median']:5.1f}"
                  f"  p90 {v['limbs_all']['p90']:5.1f}   facing mean {v.get('facing', {}).get('mean', float('nan')):5.1f}")
    print("\nRobustness runs:")
    for k, v in results.items():
        if "ok" in v:
            print(f"  {k:28s} {'OK' if v['ok'] else 'FAILED'}")


if __name__ == "__main__":
    main()
