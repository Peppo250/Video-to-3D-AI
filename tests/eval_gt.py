"""
Compare a pipeline result (.blend saved with --blend) against ground truth from render_gt.py.
Run inside Blender:

  blender -b --factory-startup --python tests/eval_gt.py -- --blend out/x.blend --gt testdata/gt/samba_front_gt.npz

Limb directions are compared in the hips' own frame (so camera angle and global facing do
not count as error), plus the body's facing direction after removing the clip's constant
camera-yaw offset. Prints mean / median / 90th-percentile angle errors in degrees.
"""
import sys
import os
import json
import argparse

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import blender_pipeline as bp  # noqa: E402

PAIRS = {
    "upper arm": [("upper_arm.L", "forearm.L"), ("upper_arm.R", "forearm.R")],
    "forearm": [("forearm.L", "hand.L"), ("forearm.R", "hand.R")],
    "thigh": [("thigh.L", "shin.L"), ("thigh.R", "shin.R")],
    "shin": [("shin.L", "foot.L"), ("shin.R", "foot.R")],
    "torso": [("hips", "neck")],
}


def hips_frame(J):
    side = J["thigh.L"] - J["thigh.R"]
    up = J["neck"] - J["hips"]
    x = side / np.linalg.norm(side)
    z = up - x * (up @ x)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)          # columns


def ang(a, b):
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--blend", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)

    g = np.load(a.gt)
    names = [str(n) for n in g["names"]]
    G = g["joints"]
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    arm = max([o for o in bpy.data.objects if o.type == "ARMATURE"], key=lambda o: len(o.data.bones))
    mp = bp.map_bones(arm)
    scn = bpy.context.scene
    T = min(len(G), scn.frame_end - scn.frame_start + 1)

    errs = {k: [] for k in PAIRS}
    yaw_g, yaw_r = [], []
    for t in range(T):
        scn.frame_set(scn.frame_start + t)
        R = {k: np.array((arm.matrix_world @ arm.pose.bones[v].head)[:]) for k, v in mp.items()}
        Gt = {n: G[t, i] for i, n in enumerate(names)}
        if not all(k in R and k in Gt for k in ("thigh.L", "thigh.R", "neck", "hips")):
            continue
        Fr, Fg = hips_frame(R), hips_frame(Gt)
        for part, pairs in PAIRS.items():
            for s, e in pairs:
                if all(k in R and k in Gt for k in (s, e)):
                    errs[part].append(ang(Fr.T @ (R[e] - R[s]), Fg.T @ (Gt[e] - Gt[s])))
        yaw_r.append(np.arctan2(Fr[1, 1], Fr[0, 1]))   # facing (hips y axis) in world XY
        yaw_g.append(np.arctan2(Fg[1, 1], Fg[0, 1]))
    d = np.unwrap(np.array(yaw_r)) - np.unwrap(np.array(yaw_g))
    d -= np.median(d)                                     # camera yaw offset
    yaw_err = np.degrees(np.abs((d + np.pi) % (2 * np.pi) - np.pi))

    res = {}
    print(f"\nRESULT {os.path.basename(a.blend)} vs {os.path.basename(a.gt)}  ({T} frames)")
    print(f"  {'part':10s} {'mean':>6s} {'median':>7s} {'p90':>6s}")
    allv = []
    for part, v in list(errs.items()) + [("facing", list(yaw_err))]:
        v = np.array(v)
        if not len(v):
            continue
        res[part] = dict(mean=float(v.mean()), median=float(np.median(v)), p90=float(np.percentile(v, 90)))
        if part != "facing":
            allv += list(v)
        print(f"  {part:10s} {v.mean():6.1f} {np.median(v):7.1f} {np.percentile(v, 90):6.1f}")
    allv = np.array(allv)
    res["limbs_all"] = dict(mean=float(allv.mean()), median=float(np.median(allv)),
                            p90=float(np.percentile(allv, 90)))
    print(f"  {'ALL LIMBS':10s} {allv.mean():6.1f} {np.median(allv):7.1f} {np.percentile(allv, 90):6.1f}")

    # ---- position metrics (same character, so positions are directly comparable)
    keys = [k for k in ("hips", "spine", "chest", "neck", "head", "upper_arm.L", "upper_arm.R",
                        "forearm.L", "forearm.R", "hand.L", "hand.R", "thigh.L", "thigh.R",
                        "shin.L", "shin.R", "foot.L", "foot.R") if k in mp and k in names]
    Pr, Pg = [], []
    for t in range(T):
        scn.frame_set(scn.frame_start + t)
        Pr.append([(arm.matrix_world @ arm.pose.bones[mp[k]].head)[:] for k in keys])
        Pg.append([G[t, names.index(k)] for k in keys])
    Pr, Pg = np.array(Pr), np.array(Pg)
    hi = keys.index("hips")
    Rr, Rg = Pr - Pr[:, hi:hi + 1], Pg - Pg[:, hi:hi + 1]
    # one rotation about Z for the whole clip (camera yaw), then per-joint error
    yaw = float(np.median(np.unwrap(np.array(yaw_r)) - np.unwrap(np.array(yaw_g))))
    c, s = np.cos(-yaw), np.sin(-yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Rr_al = Rr @ Rz.T
    mpjpe = np.linalg.norm(Rr_al - Rg, axis=2).mean() * 1000

    def procrustes(X, Y):            # align X to Y (similarity), return aligned X
        mx, my = X.mean(0), Y.mean(0)
        X0, Y0 = X - mx, Y - my
        U, S, Vt = np.linalg.svd(X0.T @ Y0)
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt
        sc = (S * np.diag(D)).sum() / (X0 ** 2).sum()
        return sc * X0 @ R + my
    pa = np.mean([np.linalg.norm(procrustes(Rr[t], Rg[t]) - Rg[t], axis=1).mean() for t in range(T)]) * 1000
    fps = float(scn.render.fps) / scn.render.fps_base
    acc_r = Rr_al[2:] - 2 * Rr_al[1:-1] + Rr_al[:-2]
    acc_g = Rg[2:] - 2 * Rg[1:-1] + Rg[:-2]
    accel_err = np.linalg.norm(acc_r - acc_g, axis=2).mean() * 1000 * fps * fps / 1000   # m/s^2
    jitter = np.linalg.norm(acc_r, axis=2).mean() / max(np.linalg.norm(acc_g, axis=2).mean(), 1e-9)
    # foot skating: horizontal speed of our feet while they are on the floor
    sk = []
    for f in ("foot.L", "foot.R"):
        if f in keys:
            j = keys.index(f)
            z = Pr[:, j, 2]
            ground = z < np.percentile(z, 5) + 0.03
            v = np.linalg.norm(np.diff(Pr[:, j, :2], axis=0), axis=1) * fps
            sk += list(v[ground[1:] & ground[:-1]])
    skate = float(np.mean(sk)) * 100 if sk else float("nan")                     # cm/s
    res.update(mpjpe_mm=float(mpjpe), pa_mpjpe_mm=float(pa), accel_err_ms2=float(accel_err),
               jitter_ratio=float(jitter), foot_skate_cms=skate)
    print(f"  MPJPE {mpjpe:.0f} mm   PA-MPJPE {pa:.0f} mm   accel err {accel_err:.1f} m/s^2   "
          f"jitter x{jitter:.2f} (1.0 = as smooth as ground truth)   foot skate {skate:.1f} cm/s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
