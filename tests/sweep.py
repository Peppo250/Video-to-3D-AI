"""
Parameter sweep against ground truth (reuses cached 2D tracking, so each run is fast).

  venv\\Scripts\\python.exe tests\\sweep.py --clip samba_front --raw out/tests/R_samba_front_raw.npz \
      --model testdata/Michelle/Michelle.glb --grid "lifter=ensemble,videopose3d smooth=0.5,1.0,1.5"
"""
import argparse
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_project import find_blender  # noqa: E402

OUT = ROOT / "out" / "sweep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", required=True, help='e.g. "lifter=ensemble,none smooth=0.5,1.5"')
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    blender = find_blender()
    grid = {}
    for item in a.grid.split():
        k, v = item.split("=")
        grid[k] = v.split(",")
    rows = []
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        name = f"{a.clip}{a.tag}_" + "_".join(f"{k}{v}" for k, v in params.items())
        motion = OUT / f"{name}_motion.npz"
        raw = OUT / f"{name}_motion_raw.npz"
        shutil.copy(a.raw, raw)
        cmd = [sys.executable, "ai_project.py", "--video", ROOT / "testdata" / "gt" / f"{a.clip}.mp4",
               "--model", a.model, "--output", OUT / f"{name}.glb", "--blend", OUT / f"{name}.blend",
               "--motion", motion, "--reuse-motion"]
        for k, v in params.items():
            if k == "fix_flips":
                if v == "1":
                    cmd.append("--fix-flips")
            else:
                cmd += [f"--{k}", v]
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            print("FAILED", name, r.stdout[-800:], r.stderr[-800:])
            continue
        js = OUT / f"{name}_eval.json"
        subprocess.run([blender, "-b", "--factory-startup", "--python", str(ROOT / "tests" / "eval_gt.py"), "--",
                        "--blend", str(OUT / f"{name}.blend"),
                        "--gt", str(ROOT / "testdata" / "gt" / f"{a.clip}_gt.npz"), "--json", str(js)],
                       capture_output=True, cwd=ROOT)
        res = json.loads(js.read_text())
        rows.append((params, res))
        print(f"{name:55s} limbs {res['limbs_all']['mean']:5.1f}  PA-MPJPE {res['pa_mpjpe_mm']:4.0f}  "
              f"MPJPE {res['mpjpe_mm']:4.0f}  facing {res['facing']['mean']:5.1f}  jitter x{res['jitter_ratio']:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
