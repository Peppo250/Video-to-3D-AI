"""
blender_pipeline.py - run INSIDE Blender (headless).

    blender --background --python blender_pipeline.py -- \
        --model  character.(obj|fbx|glb|gltf|dae) \
        --motion clip_motion.npz \
        --output animated.(glb|fbx|blend) \
        [--preview preview.mp4] [--blend scene.blend] \
        [--force-autorig] [--no-root-motion]

What it does
  1. Imports the model.
  2. If the model already has an armature, it finds the humanoid bones by name and
     hierarchy (Mixamo, Rigify, VRM/Unity, Unreal, Blender, generic names) and
     keeps the original rig and skin weights.
     Otherwise it auto-rigs the mesh: it scales it to 1.8 m, makes it face -Y,
     fits a skeleton to the body shape (T-pose or A-pose) and skins it with
     Blender's heat weights, with a distance-weight fallback.
  3. Retargets the motion: for each frame, each mapped bone is turned so it points
     where the matching limb points in the video. The hips, chest and head take the
     full 3D orientation (facing, twist). This is independent of the rig's rest pose,
     bone rolls and proportions.
  4. Adds root motion (horizontal track from the video, feet pinned to the floor).
  5. Exports GLB / FBX / .blend, and optionally renders a preview video.
"""

import sys
import os
import re
import math
import argparse

import bpy
import numpy as np
from mathutils import Matrix, Vector, Quaternion


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--motion", required=True, help=".npz from motion_capture.py")
    p.add_argument("--output", required=True, help=".glb / .gltf / .fbx / .blend")
    p.add_argument("--preview", default=None, help="render a preview .mp4")
    p.add_argument("--preview-res", type=int, default=720)
    p.add_argument("--views", default="front",
                   help="comma list of preview views: front,side,back,top,threequarter")
    p.add_argument("--blend", default=None, help="also save a .blend scene")
    p.add_argument("--force-autorig", action="store_true",
                   help="ignore an existing armature and auto-rig the mesh")
    p.add_argument("--no-root-motion", action="store_true")
    p.add_argument("--height", type=float, default=1.8,
                   help="height (m) to scale unrigged models to")
    return p.parse_args(argv)


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

def import_model(path):
    ext = os.path.splitext(path)[1].lower()
    before = set(bpy.data.objects)
    if ext == ".obj":
        if bpy.app.version >= (4, 0, 0):
            bpy.ops.wm.obj_import(filepath=path)
        else:
            bpy.ops.import_scene.obj(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext in (".glb", ".gltf", ".vrm"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=path)
    elif ext == ".blend":
        with bpy.data.libraries.load(path) as (src, dst):
            dst.objects = src.objects
        for o in dst.objects:
            if o is not None:
                bpy.context.scene.collection.objects.link(o)
    else:
        raise ValueError(f"Unsupported model format: {ext}")
    new = [o for o in bpy.data.objects if o not in before]
    if not any(o.type == "MESH" for o in new):
        raise RuntimeError("No mesh found in the model file.")
    return new


def deselect_all():
    for o in bpy.context.view_layer.objects:
        if o is not None:
            o.select_set(False)


def activate(obj):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


# ---------------------------------------------------------------------------
# Auto-rig (unrigged meshes)
# ---------------------------------------------------------------------------

def prepare_mesh(meshes, height):
    """Join meshes, scale to `height`, feet on the floor, centred, facing -Y."""
    deselect_all()
    for m in meshes:
        m.parent = None
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    mesh = bpy.context.view_layer.objects.active
    mesh.name = "CharacterMesh"
    for mod in list(mesh.modifiers):
        if mod.type == "ARMATURE":
            mesh.modifiers.remove(mod)
    mesh.vertex_groups.clear()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    def verts():
        a = np.empty(len(mesh.data.vertices) * 3, np.float32)
        mesh.data.vertices.foreach_get("co", a)
        return a.reshape(-1, 3)

    def apply_matrix(m):
        mesh.data.transform(m)
        mesh.data.update()

    V = verts()
    lo, hi = V.min(0), V.max(0)
    s = height / max(hi[2] - lo[2], 1e-6)
    apply_matrix(Matrix.Diagonal((s, s, s, 1.0)) @ Matrix.Translation(
        (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))

    # If the figure is deeper than it is wide, it is facing sideways -> turn 90 deg
    V = verts()
    ext = V.max(0) - V.min(0)
    if ext[1] > ext[0] * 1.15:
        apply_matrix(Matrix.Rotation(math.radians(90), 4, "Z"))
        log("  model faced sideways -> rotated 90 deg")

    # Toes stick out forward from the ankles: use that to make the model face -Y
    V = verts()
    H = height
    ank = V[(V[:, 2] > 0.06 * H) & (V[:, 2] < 0.10 * H)]
    foot = V[V[:, 2] < 0.03 * H]
    if len(ank) > 10 and len(foot) > 10:
        ya = float(np.median(ank[:, 1]))
        fwd_neg = ya - float(np.percentile(foot[:, 1], 2))
        fwd_pos = float(np.percentile(foot[:, 1], 98)) - ya
        if fwd_pos > fwd_neg * 1.2:
            apply_matrix(Matrix.Rotation(math.radians(180), 4, "Z"))
            log("  model faced +Y -> rotated 180 deg")
    return mesh


def _gap_edge(xs, H, step=0.01):
    """Distance from centre to the first empty histogram bin (torso edge)."""
    out = []
    for side in (1, -1):
        d = xs * side
        d = d[d > 0]
        edge = None
        for k in range(3, 30):
            lo, hi = k * step * H, (k + 1) * step * H
            if not np.any((d >= lo) & (d < hi)):
                edge = lo
                break
        out.append(edge)
    return out


def fit_skeleton(mesh):
    """Estimate joint positions from the mesh shape. Returns dict name -> (head, tail, parent)."""
    V = np.array([v.co[:] for v in mesh.data.vertices], np.float32)
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    H = zmax - zmin

    def band(z0, z1, pts=V):
        return pts[(pts[:, 2] >= zmin + z0 * H) & (pts[:, 2] <= zmin + z1 * H)]

    core = band(0.55, 0.75)
    cx = float(np.median(core[:, 0]))
    core = core[np.abs(core[:, 0] - cx) < 0.15 * H]
    cx = float(np.median(core[:, 0]))

    chest_band = band(0.60, 0.68)
    eL, eR = _gap_edge(chest_band[:, 0] - cx, H)
    hip_band = band(0.44, 0.50)
    hL, hR = _gap_edge(hip_band[:, 0] - cx, H)
    log(f"  torso edge L/R: {eL} {eR}   hip edge L/R: {hL} {hR}")

    def cy_at(z0, z1, half=0.06):
        """Front-to-back middle of the body at this height. (The median vertex is not
        used: clothing detail such as pockets or zips makes it jump around, which gives
        a zig-zag spine that bends the torso when animated.)"""
        b = band(z0, z1)
        b = b[np.abs(b[:, 0] - cx) < half * H]
        if len(b) < 10:
            return 0.0
        return float((np.percentile(b[:, 1], 5) + np.percentile(b[:, 1], 95)) / 2)

    J = {}

    # ---- spine
    y_hip, y_sp, y_ch, y_nk = cy_at(0.48, 0.54), cy_at(0.56, 0.62), cy_at(0.66, 0.74), cy_at(0.82, 0.86, 0.04)
    z = lambda f: zmin + f * H
    J["hips"] = ((cx, y_hip, z(0.51)), (cx, y_sp, z(0.58)), None)
    J["spine"] = ((cx, y_sp, z(0.58)), (cx, y_ch, z(0.68)), "hips")
    J["chest"] = ((cx, y_ch, z(0.68)), (cx, y_nk, z(0.81)), "spine")
    J["neck"] = ((cx, y_nk, z(0.82)), (cx, y_nk, z(0.87)), "chest")
    J["head"] = ((cx, y_nk, z(0.87)), (cx, y_nk, zmax), "neck")

    # ---- arms
    for side, sfx, edge, hedge in ((1, "L", eL, hL), (-1, "R", eR, hR)):
        edge = edge if edge is not None else 0.11 * H
        hedge = hedge if hedge is not None else 0.11 * H
        d = (V[:, 0] - cx) * side
        zf = (V[:, 2] - zmin) / H
        arm = V[(zf > 0.40) & (zf < 0.90) & (d > edge + 0.01 * H) &
                ((zf > 0.62) | (d > hedge + 0.01 * H))]
        sh_x = cx + side * 0.8 * edge
        if len(arm) > 50:
            m = arm.mean(0)
            _, _, vt = np.linalg.svd(arm - m, full_matrices=False)
            dirv = vt[0]
            if dirv[0] * side < 0:
                dirv = -dirv
            s = (arm - m) @ dirv
            s_min, s_max = float(s.min()), float(s.max())
            if abs(dirv[0]) > 0.2:
                s_sh = min((sh_x - m[0]) / dirv[0], s_min)
            else:
                s_sh = s_min - 0.03 * H
            p = lambda t: m + t * dirv
            L = s_max - s_sh
            sh, el, wr, tip = p(s_sh), p(s_sh + 0.43 * L), p(s_sh + 0.76 * L), p(s_max)
            sh = np.array([sh_x, sh[1], sh[2]])
        else:
            log(f"  arm {sfx}: not separated from body, using proportions")
            sh = np.array([sh_x, y_ch, z(0.81)])
            el = np.array([cx + side * (edge + 0.03 * H), y_ch, z(0.63)])
            wr = np.array([cx + side * (edge + 0.04 * H), y_ch, z(0.49)])
            tip = np.array([cx + side * (edge + 0.045 * H), y_ch, z(0.40)])
        clav = np.array([cx + side * 0.02 * H, (y_ch + sh[1]) / 2, sh[2] - 0.005 * H])
        J[f"shoulder.{sfx}"] = (tuple(clav), tuple(sh), "chest")
        J[f"upper_arm.{sfx}"] = (tuple(sh), tuple(el), f"shoulder.{sfx}")
        J[f"forearm.{sfx}"] = (tuple(el), tuple(wr), f"upper_arm.{sfx}")
        J[f"hand.{sfx}"] = (tuple(wr), tuple(tip), f"forearm.{sfx}")

    # ---- legs
    for side, sfx in ((1, "L"), (-1, "R")):
        def leg_centroid(z0, z1):
            b = band(z0, z1)
            b = b[(b[:, 0] - cx) * side > 0.005 * H]
            b = b[np.abs(b[:, 0] - cx) < 0.2 * H]
            if len(b) < 5:
                return np.array([cx + side * 0.09 * H, y_hip, z((z0 + z1) / 2)])
            c = np.median(b, 0)
            c[2] = z((z0 + z1) / 2)
            return c
        hip = leg_centroid(0.44, 0.48); hip[2] = z(0.50)
        knee = leg_centroid(0.26, 0.31); knee[2] = z(0.285)
        ankle = leg_centroid(0.04, 0.08); ankle[2] = z(0.05)
        fb = band(0.0, 0.03)
        fb = fb[((fb[:, 0] - cx) * side > 0) & (np.abs(fb[:, 0] - ankle[0]) < 0.08 * H)]
        tip_y = float(fb[:, 1].min()) if len(fb) else ankle[1] - 0.12 * H
        tip = np.array([ankle[0], tip_y, z(0.01)])
        ball = ankle + 0.7 * (tip - ankle); ball[2] = z(0.015)
        J[f"thigh.{sfx}"] = (tuple(hip), tuple(knee), "hips")
        J[f"shin.{sfx}"] = (tuple(knee), tuple(ankle), f"thigh.{sfx}")
        J[f"foot.{sfx}"] = (tuple(ankle), tuple(ball), f"shin.{sfx}")
        J[f"toe.{sfx}"] = (tuple(ball), tuple(tip), f"foot.{sfx}")
    return J


def build_armature(joints):
    data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", data)
    bpy.context.scene.collection.objects.link(arm)
    deselect_all()
    activate(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for name, (h, t, parent) in joints.items():
        b = data.edit_bones.new(name)
        b.head, b.tail = Vector(h), Vector(t)
        if (b.tail - b.head).length < 1e-3:
            b.tail = b.head + Vector((0, 0, 0.02))
        eb[name] = b
    for name, (h, t, parent) in joints.items():
        b = eb[name]
        if parent:
            b.parent = eb[parent]
            b.use_connect = (Vector(h) - eb[parent].tail).length < 1e-4
        ref = Vector((0, 0, 1)) if name.startswith(("foot", "toe")) else Vector((0, -1, 0))
        if abs(b.vector.normalized().dot(ref)) < 0.95:
            b.align_roll(ref)
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def distance_weights(mesh, arm, only=None):
    """Inverse-distance-to-bone-segment weights (top 4). `only`: vertex indices to fill."""
    V = np.array([v.co[:] for v in mesh.data.vertices], np.float32)
    idx = np.arange(len(V)) if only is None else np.asarray(only)
    P = V[idx]
    names, d2 = [], []
    for b in arm.data.bones:
        if not b.use_deform:
            continue
        a, c = np.array(b.head_local[:]), np.array(b.tail_local[:])
        ab = c - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d2.append(((P - (a + t[:, None] * ab)) ** 2).sum(1) + (0.15 * b.length) ** 2)
        names.append(b.name)
    w = 1.0 / np.stack(d2, 1) ** 2
    if w.shape[1] > 4:
        thr = np.partition(w, -4, axis=1)[:, -4:].min(1, keepdims=True)
        w = np.where(w >= thr, w, 0)
    w /= w.sum(1, keepdims=True)
    for bi, n in enumerate(names):
        vg = mesh.vertex_groups.get(n) or mesh.vertex_groups.new(name=n)
        col = w[:, bi]
        for k in np.nonzero(col > 1e-3)[0]:
            vg.add([int(idx[k])], float(col[k]), "REPLACE")


def _weighted_mask(mesh):
    n = len(mesh.data.vertices)
    w = np.zeros(n, bool)
    for v in mesh.data.vertices:
        if any(g.weight > 1e-4 for g in v.groups):
            w[v.index] = True
    return w


def _heat(mesh, arm):
    """Blender automatic (bone heat) weights on `mesh`; returns fraction weighted."""
    deselect_all()
    mesh.select_set(True)
    activate(arm)
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception as e:
        log(f"  heat weighting raised: {e}")
    return float(_weighted_mask(mesh).mean())


def _heat_via_proxy(mesh, arm):
    """
    Heat weights fail on meshes made of open shells (clothes, hair cards...).
    Build a watertight voxel-remeshed proxy, weight it, then transfer the
    weights to the real mesh by nearest-surface interpolation. A coarser voxel
    size is tried next, which fuses thin, separate parts (e.g. a skeleton model).
    """
    for voxel in (0.008, 0.02, 0.035):
        if _heat_via_proxy_once(mesh, arm, voxel):
            return True
    return False


def _heat_via_proxy_once(mesh, arm, voxel):
    H = max(mesh.dimensions)
    proxy = mesh.copy()
    proxy.data = mesh.data.copy()
    proxy.name = "WeightProxy"
    bpy.context.scene.collection.objects.link(proxy)
    proxy.vertex_groups.clear()
    proxy.modifiers.clear()
    proxy.parent = None
    proxy.matrix_world = mesh.matrix_world
    rm = proxy.modifiers.new("Remesh", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = voxel * H
    rm.use_smooth_shade = False
    dec = proxy.modifiers.new("Decimate", "DECIMATE")
    dec.ratio = 0.5
    deselect_all()
    activate(proxy)
    for m in list(proxy.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    log(f"  proxy: {len(proxy.data.vertices)} verts")
    frac = _heat(proxy, arm)
    log(f"  proxy heat weights: {frac * 100:.1f}% weighted")
    # Too coarse a proxy can lose thin limbs: every limb bone must own some vertices
    limbs = [b.name for b in arm.data.bones
             if b.name.split(".")[0] in ("upper_arm", "forearm", "thigh", "shin")]
    owned = {n: 0 for n in limbs}
    gname = {g.index: g.name for g in proxy.vertex_groups}
    for v in proxy.data.vertices:
        if v.groups:
            best = max(v.groups, key=lambda g: g.weight)
            if best.weight > 0.5 and gname.get(best.group) in owned:
                owned[gname[best.group]] += 1
    lost = [n for n, c in owned.items() if c < 3]
    if lost:
        log(f"  proxy rejected: limbs without vertices {lost}")
        frac = 0.0
    if frac < 0.7:
        bpy.data.objects.remove(proxy, do_unlink=True)
        return False

    mesh.vertex_groups.clear()
    for vg in proxy.vertex_groups:
        mesh.vertex_groups.new(name=vg.name)
    dt = mesh.modifiers.new("WeightTransfer", "DATA_TRANSFER")
    dt.object = proxy
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    deselect_all()
    activate(mesh)
    bpy.ops.object.modifier_move_to_index(modifier=dt.name, index=0)
    bpy.ops.object.modifier_apply(modifier=dt.name)
    bpy.data.objects.remove(proxy, do_unlink=True)
    return True


def _limit_normalize(mesh):
    deselect_all()
    activate(mesh)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)


def skin(mesh, arm):
    frac = _heat(mesh, arm)
    log(f"  heat weights on mesh: {frac * 100:.1f}% of vertices")
    if frac < 0.95:
        mesh.vertex_groups.clear()
        if _heat_via_proxy(mesh, arm):
            log("  weights transferred from watertight proxy")
    if mesh.parent != arm:
        mesh.parent = arm
    mods = [m for m in mesh.modifiers if m.type == "ARMATURE"]
    if not mods:
        mods = [mesh.modifiers.new("Armature", "ARMATURE")]
    for m in mods[1:]:
        mesh.modifiers.remove(m)
    mods[0].object = arm

    missing = np.nonzero(~_weighted_mask(mesh))[0]
    n = len(mesh.data.vertices)
    if len(missing) > 0.3 * n:
        log("  heat weighting failed -> distance weights for the whole mesh")
        mesh.vertex_groups.clear()
        distance_weights(mesh, arm)
    elif len(missing):
        distance_weights(mesh, arm, only=missing)
        log(f"  filled {len(missing)} unweighted vertices with distance weights")
    _limit_normalize(mesh)


def autorig(meshes, height):
    log("Auto-rigging mesh...")
    mesh = prepare_mesh(meshes, height)
    joints = fit_skeleton(mesh)
    arm = build_armature(joints)
    skin(mesh, arm)
    return arm, [mesh]


# ---------------------------------------------------------------------------
# Bone mapping (rigged models)
# ---------------------------------------------------------------------------

_FINGERS = ("thumb", "index", "middle", "ring", "pinky", "little", "finger")
_JUNK = ("ik", "ctrl", "control", "target", "pole", "end", "nub", "tip", "top", "mch", "org", "helper")


def _tokens(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def _side(name):
    toks = _tokens(name)
    if "left" in toks or "l" in toks or any(t.startswith("left") for t in toks):
        return "L"
    if "right" in toks or "r" in toks or any(t.startswith("right") for t in toks):
        return "R"
    return None


def _core(name):
    toks = [t for t in _tokens(name) if t not in ("left", "right", "l", "r")]
    s = "".join(toks)
    return s.replace("left", "").replace("right", "")


def _depth(b):
    d = 0
    while b.parent:
        b, d = b.parent, d + 1
    return d


def _skip_twist_up(b):
    p = b.parent
    while p is not None and any(k in _core(p.name) for k in ("twist", "roll")):
        p = p.parent
    return p


def _ancestors(b):
    out = []
    while b is not None:
        out.append(b)
        b = b.parent
    return out


def _lca(a, b):
    anc = set(x.name for x in _ancestors(a))
    for x in _ancestors(b):
        if x.name in anc:
            return x
    return None


def map_bones(arm):
    """Find the humanoid bones: by skeleton structure first, by names as a fallback."""
    need = {"hips", "upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R",
            "thigh.L", "thigh.R", "shin.L", "shin.R"}
    try:
        m = map_bones_structural(arm)
    except Exception as e:                 # never let the heuristic crash the run
        log(f"  structural mapping failed: {e}")
        m = {}
    if need.issubset(m):
        log("  bone mapping: structural")
        return m
    n = map_bones_by_name(arm)
    log(f"  bone mapping: by name (structural found {len(m)})")
    return n if len(n) >= len(m) else m


def map_bones_structural(arm):
    """
    Identify humanoid bones from the skeleton's shape (works with any naming, e.g.
    numbered joints): hips = where two downward chains split left/right, chest = where
    the arms branch off the upward chain, upper arm/forearm and thigh/shin = the two
    longest consecutive segments of each limb chain. Detached (IK-style) feet are found
    by position at the end of the leg.
    """
    Mw = arm.matrix_world
    allb = list(arm.data.bones)
    junk = ("ik", "pole", "target", "ctrl", "control", "mch", "end", "nub", "helper", "twist", "roll")
    deform = [b for b in allb if b.use_deform]
    pool = [b for b in (deform if len(deform) >= 10 else allb)
            if not any(j in _tokens(b.name) for j in junk)]
    names = {b.name for b in pool}
    kids = {b.name: [c for c in b.children if c.name in names] for b in pool}
    W = {b.name: Mw @ b.head_local for b in pool}
    Wt = {b.name: Mw @ b.tail_local for b in pool}

    def sub(b):
        out, st = [], [b]
        while st:
            x = st.pop()
            out.append(x)
            st.extend(kids[x.name])
        return out

    # Bone tails are NOT used for measuring: formats like glTF store joints only, and the
    # importer invents tails (they can be metres long or point anywhere).
    zs = [v.z for v in W.values()]
    zlo, zhi = min(zs), max(zs)
    H = max(zhi - zlo, 1e-6)
    zmin = {b.name: min(W[x.name].z for x in sub(b)) for b in pool}
    zmax = {b.name: max(W[x.name].z for x in sub(b)) for b in pool}
    xmean = {b.name: float(np.mean([W[x.name].x for x in sub(b)])) for b in pool}

    def chain(start, pick):
        out, cur = [], start
        while cur is not None:
            out.append(cur)
            k = kids[cur.name]
            cur = pick(k) if k else None
        return out

    def seglen(ch, i):
        if i + 1 < len(ch):
            return (W[ch[i + 1].name] - W[ch[i].name]).length
        return min((Wt[ch[i].name] - W[ch[i].name]).length, 0.08 * H)   # leaf: tail unreliable

    def best_pair(ch):
        if len(ch) < 2:
            return None
        return max(range(len(ch) - 1), key=lambda i: seglen(ch, i) + seglen(ch, i + 1))

    # --- hips: bone with two downward-reaching child chains on opposite sides
    cands = []
    for b in pool:
        legs = [c for c in kids[b.name]
                if zmin[c.name] < W[b.name].z - 0.12 * H and len(chain(c, lambda k: min(k, key=lambda x: zmin[x.name]))) >= 2]
        lx = [c for c in legs if xmean[c.name] > W[b.name].x + 0.02 * H]
        rx = [c for c in legs if xmean[c.name] < W[b.name].x - 0.02 * H]
        if lx and rx:
            cands.append((b, max(lx, key=lambda c: len(sub(c))), max(rx, key=lambda c: len(sub(c)))))
    if not cands:
        return {}
    # legs are the chains that reach lowest (A-pose arms also hang down); ties -> higher bone
    hips, legA, legB = min(cands, key=lambda c: (round(max(zmin[c[1].name], zmin[c[2].name]) / H, 2),
                                                 -W[c[0].name].z))
    m = {"hips": hips}

    # --- which side is the character's left? names first, else facing from the toes
    def side_by_name(b):
        for x in sub(b):
            s = _side(x.name)
            if s:
                return s
        return None
    sA = side_by_name(legA)
    if sA is None:
        down = lambda k: min(k, key=lambda x: zmin[x.name])
        ch = chain(legA, down)
        fwd_y = (Wt[ch[-1].name].y - W[ch[-1].name].y) if len(ch) >= 3 else -1.0
        facing_neg_y = fwd_y <= 0
        sA = "L" if (xmean[legA.name] > W[hips.name].x) == facing_neg_y else "R"
    sides = {legA.name: sA, legB.name: "R" if sA == "L" else "L"}
    left_is_pos_x = (xmean[legA.name] > W[hips.name].x) == (sA == "L")

    # --- legs
    in_chain = set()
    for leg in (legA, legB):
        s = sides[leg.name]
        ch = chain(leg, lambda k: min(k, key=lambda x: zmin[x.name]))
        in_chain.update(x.name for x in ch)
        i = best_pair(ch)
        m[f"thigh.{s}"], m[f"shin.{s}"] = ch[i], ch[i + 1]
        rest = ch[i + 2:]
        if rest and W[rest[0].name].z < zlo + 0.25 * H:
            m[f"foot.{s}"] = rest[0]
            if len(rest) > 1:
                m[f"toe.{s}"] = rest[1]
        else:
            # detached foot (IK rig): a bone near the floor, below the shin, same side
            knee = W[ch[i + 1].name]
            near = [b for b in pool if b.name not in in_chain and b != hips
                    and W[b.name].z < knee.z - 0.05 * H and W[b.name].z < zlo + 0.3 * H
                    and abs(W[b.name].x - knee.x) < 0.1 * H]
            if near:
                foot = min(near, key=lambda b: (W[b.name] - knee).length)
                m[f"foot.{s}"] = foot
                tk = kids[foot.name]
                if tk:
                    m[f"toe.{s}"] = tk[0]

    # --- spine, chest, neck, head: follow the highest-reaching chain upward
    leg_names = {legA.name, legB.name}
    up_kids = [c for c in kids[hips.name] if c.name not in leg_names]
    if hips.parent is not None and hips.parent.name in names and not up_kids:
        up_kids = []
    if up_kids:
        up = chain(max(up_kids, key=lambda c: zmax[c.name]), lambda k: max(k, key=lambda x: zmax[x.name]))
        chest = None
        for b in up:
            ks = kids[b.name]
            lft = [c for c in ks if (xmean[c.name] - W[b.name].x) * (1 if left_is_pos_x else -1) > 0.05 * H]
            rgt = [c for c in ks if (xmean[c.name] - W[b.name].x) * (1 if left_is_pos_x else -1) < -0.05 * H]
            if lft and rgt:
                chest = (b, lft, rgt)
                break
        if chest:
            cb, lft, rgt = chest
            m["chest"] = cb
            idx = up.index(cb)
            if idx >= 1:
                m["spine"] = up[0]
            after = up[idx + 1:]
            if len(after) >= 2:
                m["neck"], m["head"] = after[0], after[1]
            elif len(after) == 1:
                m["head"] = after[0]
            sgn = 1 if left_is_pos_x else -1
            for s, cands_ in (("L", lft), ("R", rgt)):
                root = max(cands_, key=lambda c: sgn * (xmean[c.name] - W[cb.name].x) * (1 if s == "L" else -1))
                def far(k, cb=cb):
                    # follow the farthest-reaching child; among near-equals prefer a
                    # "middle" finger/palm (the hand's centre line)
                    reach = {x.name: max((W[y.name] - W[cb.name]).length for y in sub(x)) for x in k}
                    best = max(reach.values())
                    close = [x for x in k if reach[x.name] > best - 0.03 * H]
                    mid = [x for x in close if "middle" in _core(x.name) or "2" in x.name]
                    return (mid or close)[0] if len(close) > 1 else max(k, key=lambda x: reach[x.name])
                ch = chain(root, far)
                i = best_pair(ch)
                if i is None:
                    continue
                m[f"upper_arm.{s}"], m[f"forearm.{s}"] = ch[i], ch[i + 1]
                if i + 2 < len(ch):
                    m[f"hand.{s}"] = ch[i + 2]
    return {k: v.name for k, v in m.items()}


def map_bones_by_name(arm):
    bones = list(arm.data.bones)
    deform = [b for b in bones if b.use_deform]
    pool = deform if len(deform) >= 10 else bones

    def find(words, side, exclude=()):
        c = []
        for b in pool:
            core = _core(b.name)
            if _side(b.name) != side:
                continue
            if not any(w in core for w in words):
                continue
            toks = _tokens(b.name)
            if any(f in core for f in _FINGERS) or any(j in toks for j in _JUNK) \
                    or any(e in core for e in exclude):
                continue
            c.append(b)
        return min(c, key=_depth) if c else None

    m = {}
    for s in ("L", "R"):
        hand = find(("hand", "wrist"), s)
        foot = find(("foot", "ankle"), s, exclude=("toe", "ball", "heel"))
        if hand:
            fore = _skip_twist_up(hand)
            upper = _skip_twist_up(fore) if fore else None
            m[f"hand.{s}"], m[f"forearm.{s}"], m[f"upper_arm.{s}"] = hand, fore, upper
        if foot:
            shin = _skip_twist_up(foot)
            thigh = _skip_twist_up(shin) if shin else None
            m[f"foot.{s}"], m[f"shin.{s}"], m[f"thigh.{s}"] = foot, shin, thigh
            toes = [c for c in foot.children if any(k in _core(c.name) for k in ("toe", "ball"))]
            if toes:
                m[f"toe.{s}"] = toes[0]

    head = find(("head",), None)
    neck = find(("neck",), None) or (head.parent if head else None)
    if head:
        m["head"] = head
    if neck:
        m["neck"] = neck
    if m.get("thigh.L") and m.get("thigh.R"):
        m["hips"] = _lca(m["thigh.L"], m["thigh.R"])
    if m.get("upper_arm.L") and m.get("upper_arm.R"):
        chest = _lca(m["upper_arm.L"], m["upper_arm.R"])
        if chest is not None and chest != m.get("hips") and chest != neck:
            m["chest"] = chest
    if m.get("chest") and m.get("hips"):
        path = []
        b = m["chest"].parent
        while b is not None and b != m["hips"]:
            path.append(b)
            b = b.parent
        if b == m["hips"] and path:
            m["spine"] = path[-1]          # first bone above the hips

    m = {k: v.name for k, v in m.items() if v is not None}
    # A bone may only be driven once
    seen, clean = set(), {}
    for k, v in m.items():
        if v not in seen:
            clean[k] = v
            seen.add(v)
    return clean


# ---------------------------------------------------------------------------
# Retargeting
# ---------------------------------------------------------------------------

LM = dict(nose=0, eye_l=2, eye_r=5, ear_l=7, ear_r=8, sh_l=11, sh_r=12, el_l=13, el_r=14,
          wr_l=15, wr_r=16, pk_l=17, pk_r=18, ix_l=19, ix_r=20, hip_l=23, hip_r=24,
          kn_l=25, kn_r=26, an_l=27, an_r=28, he_l=29, he_r=30, ft_l=31, ft_r=32)

# limb bones: semantic -> (from landmarks, to landmarks); each side is averaged
LIMBS = {
    "spine": (("hip_l", "hip_r"), ("sh_l", "sh_r")),
    "neck": (("sh_l", "sh_r"), ("ear_l", "ear_r")),
}
for _s, _x in (("L", "l"), ("R", "r")):
    LIMBS.update({
        f"upper_arm.{_s}": ((f"sh_{_x}",), (f"el_{_x}",)),
        f"forearm.{_s}": ((f"el_{_x}",), (f"wr_{_x}",)),
        f"hand.{_s}": ((f"wr_{_x}",), (f"pk_{_x}", f"ix_{_x}")),
        f"thigh.{_s}": ((f"hip_{_x}",), (f"kn_{_x}",)),
        f"shin.{_s}": ((f"kn_{_x}",), (f"an_{_x}",)),
        f"foot.{_s}": ((f"an_{_x}",), (f"ft_{_x}",)),
    })
# semantic child used to measure the rest direction of each limb
LIMB_CHILD = {"spine": "chest", "neck": "head"}
for _s in ("L", "R"):
    LIMB_CHILD.update({f"upper_arm.{_s}": f"forearm.{_s}", f"forearm.{_s}": f"hand.{_s}",
                       f"thigh.{_s}": f"shin.{_s}", f"shin.{_s}": f"foot.{_s}",
                       f"foot.{_s}": f"toe.{_s}", f"hand.{_s}": None})


def _frame(side, up):
    """Orthonormal basis (3x3, columns) from a left-pointing and an up-pointing vector."""
    x = side.normalized()
    z = (up - x * up.dot(x)).normalized()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed()


def _mid(W, names):
    v = Vector((0, 0, 0))
    for n in names:
        v += Vector(W[LM[n]])
    return v / len(names)


def retarget(arm, mapping, motion, root_motion=True):
    world = motion["world"]               # (T,33,3) Blender axes, hip centred
    valid = motion["valid"]
    vis = motion["vis"]
    root = motion["root"]
    T = len(world)
    bones = arm.data.bones
    sem_of = {v: k for k, v in mapping.items()}

    def lm_ok(*names):
        return all(valid[LM[n]] for n in names)

    # --- armature-space helpers
    Mw = arm.matrix_world.copy()
    Rw = Mw.to_3x3().normalized()                  # world -> armature rotation (inverse)
    Rw_inv = Rw.inverted()
    Mw3_inv = Mw.to_3x3().inverted()               # with scale, for offsets
    rest = {b.name: b.matrix_local.copy() for b in bones}
    rest_inv = {k: v.inverted() for k, v in rest.items()}

    def head(sem):
        return bones[mapping[sem]].head_local.copy()

    # rest-pose reference frames (armature space)
    def rest_up():
        if "upper_arm.L" in mapping and "upper_arm.R" in mapping and "thigh.L" in mapping:
            return (head("upper_arm.L") + head("upper_arm.R")) / 2 - (head("thigh.L") + head("thigh.R")) / 2
        if "head" in mapping and "hips" in mapping:
            return head("head") - head("hips")
        return Rw_inv @ Vector((0, 0, 1))

    # Rest poses stand upright, so "up" is world up. (The hip->shoulder line is not:
    # on many models the shoulder joints sit well in front of the hip joints, and using
    # it would tilt the whole torso back by that angle.)
    up0 = Rw_inv @ Vector((0, 0, 1))
    side_hips0 = (head("thigh.L") - head("thigh.R")) if "thigh.L" in mapping and "thigh.R" in mapping \
        else (head("upper_arm.L") - head("upper_arm.R"))
    side_chest0 = (head("upper_arm.L") - head("upper_arm.R")) if "upper_arm.L" in mapping and "upper_arm.R" in mapping \
        else side_hips0
    F0 = {"hips": _frame(side_hips0, up0), "chest": _frame(side_chest0, up0),
          "head": _frame(side_hips0, up0)}

    # Rest vector of each limb: from its head to its child's head. Bone tails are only
    # trusted when the rig has real ones (not glTF, whose importer invents them); a leaf
    # bone with no usable direction is not aimed and simply follows its parent.
    trust_tails = not arm.get("v2d_invented_tails", False)
    rest_vec = {}
    for sem in LIMBS:
        if sem not in mapping:
            continue
        b = bones[mapping[sem]]
        child = LIMB_CHILD.get(sem)
        mids = [c for c in b.children if "middle" in _core(c.name)]
        if child and child in mapping:
            v = bones[mapping[child]].head_local - b.head_local
        elif mids:
            v = mids[0].head_local - b.head_local
        elif b.children:
            v = sum((c.head_local for c in b.children), Vector()) / len(b.children) - b.head_local
        elif trust_tails:
            v = b.tail_local - b.head_local
        else:
            continue
        if v.length > 1e-6:
            rest_vec[sem] = v

    # topological bone order
    order = []
    def visit(b):
        order.append(b)
        for c in b.children:
            visit(c)
    for b in bones:
        if b.parent is None:
            visit(b)

    # feet points for floor pinning: joint positions (heads) of foot, toe and toe tip
    pin_pts = []
    for s in ("L", "R"):
        for sem in (f"foot.{s}", f"toe.{s}"):
            if sem in mapping:
                b = bones[mapping[sem]]
                pin_pts.append((b.name, b.head_local.copy()))
                for c in b.children:                 # e.g. Mixamo "ToeBase" -> "Toe_End"
                    pin_pts.append((b.name, c.head_local.copy()))
                if not b.children and trust_tails:
                    pin_pts.append((b.name, b.tail_local.copy()))
    if not pin_pts and "shin.L" in mapping:
        for s in ("L", "R"):
            b = bones[mapping[f"shin.{s}"]]
            pin_pts.append((b.name, b.head_local.copy()))

    rest_floor = min(((Mw @ p).z for _, p in pin_pts), default=0.0)

    # source -> model scale for root motion
    def seg_len(a, b):
        return np.linalg.norm(world[:, LM[a]] - world[:, LM[b]], axis=1)
    if lm_ok("hip_l", "kn_l", "an_l") and "thigh.L" in mapping and "foot.L" in mapping:
        src = np.median(seg_len("hip_l", "kn_l") + seg_len("kn_l", "an_l"))
        dst = (Mw.to_3x3() @ (head("foot.L") - head("thigh.L"))).length
    else:
        src = np.median(np.linalg.norm((world[:, 11] + world[:, 12]) / 2 - (world[:, 23] + world[:, 24]) / 2, axis=1))
        dst = (Mw.to_3x3() @ rest_up()).length
    root_scale = float(dst / max(src, 1e-6))
    log(f"  root motion scale model/source = {root_scale:.3f}")

    hips_name = mapping.get("hips")
    root_bone = hips_name or order[0].name

    locals_q = {mapping[s]: np.zeros((T, 4), np.float32) for s in mapping}
    root_loc = np.zeros((T, 3), np.float32)
    pin = np.zeros(T, np.float32)
    joint_track = []                      # world positions for the preview camera

    # --- pass 1: absolute orientation change (from rest) of hips, chest and head
    rabs_all = []
    for t in range(T):
        W = world[t]
        A = lambda n: Rw_inv @ Vector(W[LM[n]])      # landmark in armature axes
        Rabs = {}
        up = (A("sh_l") + A("sh_r")) / 2 - (A("hip_l") + A("hip_r")) / 2
        side_h = (A("hip_l") - A("hip_r")) if lm_ok("hip_l", "hip_r") else (A("sh_l") - A("sh_r"))
        Rabs["hips"] = (_frame(side_h, up) @ F0["hips"].transposed()).to_quaternion()
        Rabs["chest"] = (_frame(A("sh_l") - A("sh_r"), up) @ F0["chest"].transposed()).to_quaternion()
        # eyes hidden (back to camera) -> the head just follows the chest
        if lm_ok("ear_l", "ear_r", "eye_l", "eye_r") and \
                min(vis[t, LM["eye_l"]], vis[t, LM["eye_r"]]) > 0.5:
            side = A("ear_l") - A("ear_r")
            fwd = (A("eye_l") + A("eye_r")) / 2 - (A("ear_l") + A("ear_r")) / 2
            Rabs["head"] = (_frame(side, fwd.cross(side)) @ F0["head"].transposed()).to_quaternion()
        else:
            Rabs["head"] = None
        rabs_all.append(Rabs)

    # The eye->ear line is not level on every face (stylised characters, MediaPipe bias),
    # which tips the head up or down for the whole clip. Remove the clip's average head
    # rotation relative to the chest, i.e. assume the person looks straight on average.
    rel = [r["chest"].inverted() @ r["head"] for r in rabs_all if r["head"] is not None]
    if rel:
        acc = np.zeros(4)
        for q in rel:
            v = np.array(q[:])
            acc += v if np.dot(v, acc) >= 0 else -v
        neutral = Quaternion(acc / np.linalg.norm(acc)).inverted()
        log(f"  head neutral offset removed: {math.degrees(neutral.angle):.1f} deg")
    else:
        neutral = Quaternion()
    for r in rabs_all:
        if r["head"] is None:
            r["head"] = r["chest"]
        else:
            r["head"] = r["chest"] @ neutral @ (r["chest"].inverted() @ r["head"])
        # in-between bones share the rotation of their neighbours, which keeps the
        # rig's own spine / neck curvature instead of forcing them straight
        r["spine"] = r["hips"].slerp(r["chest"], 0.5)
        r["neck"] = r["chest"].slerp(r["head"], 0.5)

    # Detached (IK-style) feet: the foot bone is not a child of the shin (e.g. it hangs
    # off the root). Plain FK will not carry it, so it is placed at the shin's end.
    detached = {}
    for s in ("L", "R"):
        f, sh = mapping.get(f"foot.{s}"), mapping.get(f"shin.{s}")
        if f and sh and sh not in {a.name for a in _ancestors(bones[f])}:
            detached[f] = sh
    det_head = {f: np.zeros((T, 3), np.float32) for f in detached}
    det_P = {}
    if detached:
        log(f"  detached feet (IK rig): {list(detached)}")

    def refresh_subtree(M, b):
        for c in b.children:
            M[c.name] = M[b.name] @ rest_inv[b.name] @ rest[c.name]
            refresh_subtree(M, c)

    # --- pass 2: forward kinematics and limb directions
    for t in range(T):
        W = world[t]
        Rabs = rabs_all[t]
        M = {}
        for b in order:
            name = b.name
            P = (M[b.parent.name] @ rest_inv[b.parent.name] @ rest[name]) if b.parent else rest[name].copy()
            sem = sem_of.get(name)
            Q = None
            if name in detached:
                det_P[name] = P
                sem = None                       # handled after the FK pass
            if sem in Rabs:
                Q = Rabs[sem].to_matrix() @ rest[name].to_3x3()
            elif sem in rest_vec:
                a_names, b_names = LIMBS[sem]
                if lm_ok(*a_names, *b_names):
                    tgt = (_mid(W, b_names) - _mid(W, a_names))
                    tgt = Rw_inv @ tgt
                    delta = P.to_3x3() @ rest[name].to_3x3().inverted()
                    cur = delta @ rest_vec[sem]
                    if tgt.length > 1e-6 and cur.length > 1e-6:
                        S = cur.rotation_difference(tgt).to_matrix()
                        Q = S @ P.to_3x3()
            if Q is not None:
                Md = Matrix.Translation(P.to_translation()) @ Q.to_4x4()
                L = P.inverted() @ Md
                M[name] = Md
                q = L.to_quaternion().normalized()
            else:
                M[name] = P
                q = Quaternion()
            if name in locals_q:
                prev = locals_q[name][t - 1] if t else None
                qa = np.array(q[:], np.float32)
                if prev is not None and np.dot(prev, qa) < 0:
                    qa = -qa
                locals_q[name][t] = qa

        for f, sh in detached.items():
            P = det_P[f]
            head = M[sh] @ rest_inv[sh] @ bones[f].head_local      # shin end, posed
            delta = (M[sh] @ rest_inv[sh]).to_3x3()
            Q = delta @ rest[f].to_3x3()
            sem = sem_of[f]
            a_names, b_names = LIMBS[sem]
            if sem in rest_vec and lm_ok(*a_names, *b_names):
                tgt = Rw_inv @ (_mid(W, b_names) - _mid(W, a_names))
                cur = delta @ rest_vec[sem]
                if tgt.length > 1e-6 and cur.length > 1e-6:
                    Q = cur.rotation_difference(tgt).to_matrix() @ Q
            Md = Matrix.Translation(head) @ Q.to_4x4()
            q = (P.inverted() @ Md).to_quaternion().normalized()
            qa = np.array(q[:], np.float32)
            if t and np.dot(locals_q[f][t - 1], qa) < 0:
                qa = -qa
            locals_q[f][t] = qa
            det_head[f][t] = head[:]
            M[f] = Md
            refresh_subtree(M, bones[f])

        if pin_pts:
            low = min((Mw @ (M[n] @ rest_inv[n] @ p)).z for n, p in pin_pts)
            pin[t] = rest_floor - low
        joint_track.append([(Mw @ M[s].to_translation())[:] for s in mapping.values()])

    pin = _smooth(pin, 1.0)
    extra_loc = {f: np.zeros((T, 3), np.float32) for f in detached}
    R_rest_root = rest[root_bone].to_3x3()
    for t in range(T):
        off_w = Vector((0.0, 0.0, float(pin[t])))
        if root_motion:
            off_w += Vector(root[t]) * root_scale
        off_a = Mw3_inv @ off_w
        # pose-bone location is applied in the bone's rest frame (parents above
        # the hips, e.g. an Unreal "root", are never animated)
        root_loc[t] = (R_rest_root.inverted() @ off_a)[:]
        for f in detached:                   # detached feet move with the body too
            P = det_P[f]
            extra_loc[f][t] = (P.to_3x3().inverted() @
                               (Vector(det_head[f][t]) + off_a - P.to_translation()))[:]
    track = np.array(joint_track, np.float32)
    track[:, :, 2] += pin[:, None]
    if root_motion:
        track += (root * root_scale)[:, None, :]
    return locals_q, root_bone, root_loc, track, extra_loc


def _smooth(x, sigma):
    if len(x) < 3 or sigma <= 0:
        return x
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xp = np.pad(x, r, mode="edge")
    return np.convolve(xp, k, mode="valid")


def write_action(arm, locals_q, root_bone, root_loc, fps, extra_loc=None):
    scn = bpy.context.scene
    T = len(root_loc)
    scn.frame_start, scn.frame_end = 1, T
    ifps = round(fps)
    scn.render.fps = ifps
    scn.render.fps_base = ifps / fps if fps > 0 else 1.0

    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
    # Drop actions that came with the model (e.g. Mixamo's "mixamo.com" or an empty
    # "Armature|Scene"), otherwise exporters write them out as extra/first clips.
    for old in list(bpy.data.actions):
        bpy.data.actions.remove(old)
    action = bpy.data.actions.new("VideoMocap")
    arm.animation_data.action = action
    frames = np.arange(1, T + 1, dtype=np.float32)

    def add_curve(path, idx, values, group):
        try:
            fc = action.fcurves.new(path, index=idx, action_group=group)
        except AttributeError:            # Blender 5 layered actions
            fc = action.fcurve_ensure_for_datablock(arm, path, index=idx, group_name=group)
        fc.keyframe_points.add(T)
        fc.keyframe_points.foreach_set("co", np.stack([frames, values], 1).ravel())
        fc.update()

    for name, q in locals_q.items():
        p = f'pose.bones["{name}"].rotation_quaternion'
        for i in range(4):
            add_curve(p, i, q[:, i], name)
    p = f'pose.bones["{root_bone}"].location'
    for i in range(3):
        add_curve(p, i, root_loc[:, i], root_bone)
    for name, loc in (extra_loc or {}).items():
        p = f'pose.bones["{name}"].location'
        for i in range(3):
            add_curve(p, i, loc[:, i], name)
    scn.frame_set(1)
    return action


# ---------------------------------------------------------------------------
# Export / preview
# ---------------------------------------------------------------------------

def skinned_meshes(arm):
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        if any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers) or o.parent == arm:
            out.append(o)
    return out


def export(path, arm, meshes):
    deselect_all()
    for o in [arm] + meshes:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.export_scene.gltf(
            filepath=path, export_format="GLB" if ext == ".glb" else "GLTF_SEPARATE",
            use_selection=True, export_animations=True, export_skins=True,
            export_apply=False, export_yup=True)
    elif ext == ".fbx":
        bpy.ops.export_scene.fbx(
            filepath=path, use_selection=True, add_leaf_bones=False,
            bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
            object_types={"ARMATURE", "MESH"}, path_mode="COPY", embed_textures=True)
    elif ext == ".blend":
        bpy.ops.wm.save_as_mainfile(filepath=path)
    else:
        raise ValueError(f"Unsupported output format: {ext}")
    log(f"  exported -> {path}")


# view name -> direction the camera looks along (world), small downward tilt for floors
VIEWS = {
    "front": Vector((0, 1, -0.14)),         # from the video camera's position
    "side": Vector((-1, 0, -0.14)),         # from the character's left (+X)
    "back": Vector((0, -1, -0.14)),
    "top": Vector((0, 0.02, -1)),
    "threequarter": Vector((-0.7, 0.7, -0.45)),
}


def render_preview(path, arm, meshes, track, fps, res, views=("front",)):
    """Render one preview video per view: `path` for the first, `<stem>_<view>.mp4` for the rest."""
    scn = bpy.context.scene
    T = scn.frame_end
    # Floor and framing from the deformed mesh at the first frame (models are not always
    # placed with their feet at z = 0) plus the animated joint track (world space)
    scn.frame_set(scn.frame_start)
    dg = bpy.context.evaluated_depsgraph_get()
    zs = []
    for o in meshes:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        zs += [(e.matrix_world @ v.co).z for v in list(me.vertices)[::7]]
        e.to_mesh_clear()
    floor_z, mesh_top = min(zs), max(zs)
    pts = track.reshape(-1, 3)
    head_z = float(track[0, :, 2].max())
    body = mesh_top - floor_z
    lo = pts.min(0) - 0.2 * body
    hi = pts.max(0) + 0.2 * body
    lo[2] = floor_z
    hi[2] = float(pts[:, 2].max()) + max(mesh_top - head_z, 0.08 * body)
    center = Vector(((lo + hi) / 2).tolist())
    size = float((hi - lo).max()) * 1.12

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = size
    cam_data.clip_end = 40 * size
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scn.collection.objects.link(cam)
    scn.camera = cam

    bpy.ops.mesh.primitive_plane_add(size=40 * max(body, 1.0), location=(0, 0, floor_z - 0.002 * body))
    floor = bpy.context.active_object
    floor.name = "PreviewFloor"
    floor.color = (0.35, 0.35, 0.38, 1)

    if scn.world is None:
        scn.world = bpy.data.worlds.new("PreviewWorld")
    scn.world.color = (0.16, 0.18, 0.22)
    scn.render.engine = "BLENDER_WORKBENCH"
    sh = scn.display.shading
    sh.light = "STUDIO"
    sh.color_type = "MATERIAL"
    sh.show_shadows = True
    sh.show_cavity = True
    scn.render.resolution_x = res
    scn.render.resolution_y = res
    scn.render.resolution_percentage = 100
    step = max(1, round(fps / 30.0))
    scn.frame_step = step
    scn.render.fps_base = scn.render.fps_base * step
    scn.render.image_settings.file_format = "FFMPEG"
    scn.render.ffmpeg.format = "MPEG4"
    scn.render.ffmpeg.codec = "H264"
    scn.render.ffmpeg.constant_rate_factor = "MEDIUM"
    stem, ext = os.path.splitext(path)
    for k, view in enumerate(views):
        d = VIEWS[view].normalized()
        cam.location = center - d * (4.0 * size)
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        out = path if k == 0 else f"{stem}_{view}{ext}"
        scn.render.filepath = out
        log(f"  rendering {view} preview ({T // step} frames) -> {out}")
        bpy.ops.render.render(animation=True)
        # Blender may append the frame range to the name; normalise it
        if not os.path.exists(out):
            dd, base = os.path.split(out)
            st = os.path.splitext(base)[0]
            for f in os.listdir(dd or "."):
                if f.startswith(st) and f[len(st):len(st) + 1].isdigit() and f.endswith(".mp4"):
                    os.replace(os.path.join(dd, f), out)
                    break
    bpy.data.objects.remove(floor, do_unlink=True)
    bpy.data.objects.remove(cam, do_unlink=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    log(f"\n=== Blender pipeline ({bpy.app.version_string}) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)

    d = np.load(args.motion)
    motion = {k: d[k] for k in d.files}
    fps = float(motion["fps"])
    log(f"Motion: {len(motion['world'])} frames @ {fps:.2f} fps, "
        f"valid landmarks {int(motion['valid'].sum())}/33")

    log(f"Importing model: {args.model}")
    new = import_model(args.model)
    arms = [o for o in new if o.type == "ARMATURE"]
    meshes = [o for o in new if o.type == "MESH"]

    arm, mapping = None, {}
    if arms and not args.force_autorig:
        arm = max(arms, key=lambda a: len(a.data.bones))
        if os.path.splitext(args.model)[1].lower() in (".glb", ".gltf", ".vrm"):
            arm["v2d_invented_tails"] = True     # glTF stores joints only
        mapping = map_bones(arm)
        log(f"Existing armature '{arm.name}' ({len(arm.data.bones)} bones)")
        need = {"hips", "upper_arm.L", "upper_arm.R", "thigh.L", "thigh.R"}
        if not need.issubset(mapping):
            log(f"  [!] could not identify humanoid bones {sorted(need - set(mapping))}; auto-rigging instead")
            arm = None
        else:
            meshes = skinned_meshes(arm) or meshes
            if arm.animation_data:
                arm.animation_data.action = None
    if arm is None:
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        # detach meshes from the old skeleton, keeping their placement and bind shape
        for o in meshes:
            mw = o.matrix_world.copy()
            for mod in [m for m in o.modifiers if m.type == "ARMATURE"]:
                o.modifiers.remove(mod)
            o.parent = None
            o.matrix_world = mw
        for a in arms:
            bpy.data.objects.remove(a, do_unlink=True)
        # drop empties left behind by importers (glTF "RootNode", etc.)
        for o in [o for o in bpy.data.objects if o.type == "EMPTY"]:
            bpy.data.objects.remove(o, do_unlink=True)
        arm, meshes = autorig(meshes, args.height)
        mapping = map_bones(arm)

    log("Bone mapping:")
    for k in sorted(mapping):
        log(f"  {k:12s} -> {mapping[k]}")

    log("Retargeting...")
    locals_q, root_bone, root_loc, track, extra_loc = retarget(arm, mapping, motion, not args.no_root_motion)
    write_action(arm, locals_q, root_bone, root_loc, fps, extra_loc)
    log(f"  keyed {len(locals_q)} bones x {len(root_loc)} frames (root: {root_bone})")

    log("Exporting...")
    export(args.output, arm, meshes)
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.blend))
        log(f"  saved -> {args.blend}")
    if args.preview:
        views = [v.strip() for v in args.views.split(",") if v.strip()]
        bad = [v for v in views if v not in VIEWS]
        if bad:
            raise ValueError(f"unknown view(s) {bad}; choose from {list(VIEWS)}")
        render_preview(os.path.abspath(args.preview), arm, meshes, track, fps,
                       args.preview_res, views)
    log("=== Done ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
