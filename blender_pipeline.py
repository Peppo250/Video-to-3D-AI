"""
blender_pipeline.py — run INSIDE Blender headless.

Usage (called automatically by AI Project.py):
    blender --background --python blender_pipeline.py -- \
        --model path/to/model.obj \
        --bvh   path/to/pose.bvh  \
        --output path/to/output.glb

What this script does:
  1. Deletes the default Blender scene objects.
  2. Imports the user's 3D model (.obj / .fbx / .glb / .dae).
  3. Centres and normalises the model to 2 m tall.
  4. Builds a standard human armature (Rigify-style bone names).
  5. Positions the armature bones using the model's bounding box proportions.
  6. Auto-weights the mesh to the armature (Envelope + Heat Diffuse weights).
  7. Imports the BVH animation and retargets it onto the armature via constraints.
  8. Bakes the retargeted animation to the armature's pose bones.
  9. Exports the result as a .glb file.
"""

import sys
import argparse
import math

# bpy is only available when running inside Blender
import bpy
import mathutils

# ---------------------------------------------------------------------------
# Argument parsing  (args come after "--" in the blender command line)
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True, help="Path to 3D model file")
    parser.add_argument("--bvh",    required=True, help="Path to BVH motion file")
    parser.add_argument("--output", required=True, help="Output .glb path")
    return parser.parse_args(argv)

# ---------------------------------------------------------------------------
# Scene helpers
# ---------------------------------------------------------------------------

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)


def link_to_scene(obj):
    if obj.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(obj)


def set_active(obj):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

# ---------------------------------------------------------------------------
# Model import
# ---------------------------------------------------------------------------

def _blender_version():
    """Return (major, minor) as ints."""
    v = bpy.app.version  # e.g. (4, 2, 0)
    return v[0], v[1]


def import_model(path: str):
    """
    Import supported 3D model formats, return the imported mesh objects.

    Blender 4.0+ renamed several importers:
      OBJ:  bpy.ops.wm.obj_import        (was bpy.ops.import_scene.obj)
      FBX:  bpy.ops.import_scene.fbx     (unchanged)
      glTF: bpy.ops.import_scene.gltf    (unchanged)
      DAE:  bpy.ops.wm.collada_import    (unchanged)
    We detect the version and call the right operator.
    """
    import os
    ext = os.path.splitext(path)[1].lower()
    major, _ = _blender_version()
    before = set(bpy.data.objects.keys())

    if ext == ".obj":
        # Blender 4.0+ uses wm.obj_import; 3.x used import_scene.obj
        if major >= 4:
            bpy.ops.wm.obj_import(filepath=path)
        else:
            bpy.ops.import_scene.obj(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=path)
    else:
        raise ValueError(f"Unsupported model format: {ext}")

    after = set(bpy.data.objects.keys())
    new_objs = [bpy.data.objects[n] for n in (after - before)]
    mesh_objs = [o for o in new_objs if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No mesh objects found after import.")
    return mesh_objs


def normalise_model(mesh_objs, target_height=2.0):
    """
    Combine all mesh objects into one, centre at origin, scale so total
    height == target_height metres (Blender units = metres by default).
    Returns the single joined mesh object.
    """
    # Join into one object
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.join()
    mesh = bpy.context.active_object
    mesh.name      = "CharacterMesh"
    mesh.data.name = "CharacterMesh"

    # Apply transforms
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Centre origin to geometry
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    mesh.location = (0, 0, 0)
    bpy.ops.object.transform_apply(location=True)

    # Scale to target_height
    bbox = [mesh.matrix_world @ mathutils.Vector(c) for c in mesh.bound_box]
    min_z = min(v.z for v in bbox)
    max_z = max(v.z for v in bbox)
    current_h = max_z - min_z
    if current_h > 1e-6:
        scale = target_height / current_h
        mesh.scale = (scale, scale, scale)
        bpy.ops.object.transform_apply(scale=True)

    # Move so feet are at z=0
    bbox2 = [mesh.matrix_world @ mathutils.Vector(c) for c in mesh.bound_box]
    min_z2 = min(v.z for v in bbox2)
    mesh.location.z -= min_z2
    bpy.ops.object.transform_apply(location=True)

    return mesh

# ---------------------------------------------------------------------------
# Armature construction
# ---------------------------------------------------------------------------

# Each bone: (name, parent_or_None, head_frac, tail_frac)
# Fractions are of the model's bounding-box height (0=feet, 1=top of head).
# head_frac / tail_frac = (z_fraction, x_fraction_from_centre, y_offset)
# Format: (name, parent, head=(z,x,y), tail=(z,x,y))
# z is 0..1 of model height; x is ±half_width; y is forward offset

def build_armature(mesh_obj):
    """
    Build a human armature fitted to the actual mesh geometry.

    Samples vertex positions at anatomical Z-slices to place joints
    precisely inside the mesh, regardless of model proportions or scale.
    """
    import numpy as np

    verts = np.array(
        [(mesh_obj.matrix_world @ v.co)[:] for v in mesh_obj.data.vertices],
        dtype=np.float32,
    )
    min_z = float(verts[:, 2].min())
    max_z = float(verts[:, 2].max())
    H     = max_z - min_z
    cx    = float(verts[:, 0].mean())

    def band(z_lo_frac, z_hi_frac):
        z_lo = min_z + z_lo_frac * H
        z_hi = min_z + z_hi_frac * H
        return verts[(verts[:, 2] >= z_lo) & (verts[:, 2] <= z_hi)]

    def x_half_width(z_lo_f, z_hi_f):
        b = band(z_lo_f, z_hi_f)
        if len(b) == 0:
            return 0.2
        return (float(b[:, 0].max()) - float(b[:, 0].min())) * 0.5

    def torso_half_width(z_lo_f, z_hi_f):
        """
        Measure shoulder-to-shoulder width from the torso only.
        Excludes arm vertices by taking the central 60% of the X distribution
        (arms are outliers at the extremes).
        """
        b = band(z_lo_f, z_hi_f)
        if len(b) == 0:
            return 0.2
        xs   = b[:, 0]
        p20  = float(np.percentile(xs, 20))
        p80  = float(np.percentile(xs, 80))
        return (p80 - p20) * 0.5

    # Anatomical Z heights
    z_top      = max_z
    z_neck     = min_z + H * 0.87
    z_shoulder = min_z + H * 0.82
    z_chest    = min_z + H * 0.72
    z_navel    = min_z + H * 0.60
    z_hip      = min_z + H * 0.52
    z_knee     = min_z + H * 0.27
    z_ankle    = min_z + H * 0.06

    # Torso shoulder width (excludes arm span) — used for shoulder joint placement
    tsw = torso_half_width(0.78, 0.86)   # torso shoulder half-width
    # Full arm span half-width — used for wrist placement
    sw  = x_half_width(0.78, 0.86)
    hw  = x_half_width(0.48, 0.56) * 0.55  # hip joint offset

    lx  = cx + tsw         # left  shoulder joint x
    rx  = cx - tsw         # right shoulder joint x
    lhx = cx + hw          # left  hip x
    rhx = cx - hw          # right hip x

    print(f"  Torso shoulder hw={tsw:.3f}  full arm hw={sw:.3f}  hip hw={hw:.3f}")

    # Arm reach: 60% of full half-width = elbow, 90% = wrist
    # This keeps arm bones inside the mesh for T-pose models
    arm_elbow_x  = tsw + (sw - tsw) * 0.55
    arm_wrist_x  = tsw + (sw - tsw) * 0.92

    bone_defs = [
        # Spine
        ("hips",           None,             (cx,  0, z_hip),      (cx,  0, z_navel)),
        ("spine",          "hips",           (cx,  0, z_navel),    (cx,  0, z_chest)),
        ("chest",          "spine",          (cx,  0, z_chest),    (cx,  0, z_shoulder)),
        ("neck",           "chest",          (cx,  0, z_neck),     (cx,  0, z_neck + H*0.05)),
        ("head",           "neck",           (cx,  0, z_neck + H*0.05), (cx, 0, z_top)),
        # Left arm (+X): shoulder joint at torso edge, elbow/wrist interpolated to arm span
        ("left_shoulder",  "chest",          (lx,            0, z_shoulder),         (cx + arm_elbow_x, 0, z_shoulder - H*0.06)),
        ("left_elbow",     "left_shoulder",  (cx + arm_elbow_x, 0, z_shoulder - H*0.06), (cx + arm_wrist_x, 0, z_shoulder - H*0.12)),
        ("left_wrist",     "left_elbow",     (cx + arm_wrist_x, 0, z_shoulder - H*0.12), (cx + sw,          0, z_shoulder - H*0.16)),
        # Right arm (-X)
        ("right_shoulder", "chest",          (rx,            0, z_shoulder),         (cx - arm_elbow_x, 0, z_shoulder - H*0.06)),
        ("right_elbow",    "right_shoulder", (cx - arm_elbow_x, 0, z_shoulder - H*0.06), (cx - arm_wrist_x, 0, z_shoulder - H*0.12)),
        ("right_wrist",    "right_elbow",    (cx - arm_wrist_x, 0, z_shoulder - H*0.12), (cx - sw,          0, z_shoulder - H*0.16)),
        # Left leg (+X)
        ("left_hip",       "hips",           (lhx, 0, z_hip),     (lhx, 0, z_knee)),
        ("left_knee",      "left_hip",       (lhx, 0, z_knee),    (lhx, 0, z_ankle)),
        ("left_ankle",     "left_knee",      (lhx, 0, z_ankle),   (lhx, H*0.07, min_z)),
        # Right leg (-X)
        ("right_hip",      "hips",           (rhx, 0, z_hip),     (rhx, 0, z_knee)),
        ("right_knee",     "right_hip",      (rhx, 0, z_knee),    (rhx, 0, z_ankle)),
        ("right_ankle",    "right_knee",     (rhx, 0, z_ankle),   (rhx, H*0.07, min_z)),
    ]

    print(f"  Rig fit: H={H:.3f}m  cx={cx:.3f}  sw={sw:.3f}  hw={hw:.3f}")

    arm_data = bpy.data.armatures.new("HumanArmature")
    arm_obj  = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = arm_data.edit_bones
    created = {}
    for name, parent, head, tail in bone_defs:
        bone      = edit_bones.new(name)
        bone.head = mathutils.Vector(head)
        bone.tail = mathutils.Vector(tail)
        if (bone.tail - bone.head).length < 0.001:
            bone.tail = bone.head + mathutils.Vector((0, 0, H * 0.04))
        if parent:
            bone.parent      = created[parent]
            bone.use_connect = False
        created[name] = bone

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj

# ---------------------------------------------------------------------------
# Skinning (auto-weights)
# ---------------------------------------------------------------------------

def skin_mesh_to_armature(mesh_obj, arm_obj):
    """
    Skin the mesh to the armature using a clean two-phase approach:

    Phase A — Vertex groups (automatic heat-diffuse via ops, with Python fallback)
    Phase B — Armature modifier (added directly via Python API, never via parent_set)

    Keeping these two phases separate avoids the duplicate-modifier and
    wrong-object-reference bugs that occur when parent_set(ARMATURE_AUTO)
    is called after parent_set(ARMATURE_NAME) in headless mode.
    """
    import numpy as np

    import numpy as np

    # ── Phase A: vertex groups via pure Python distance weights ──────────────
    # We deliberately avoid parent_set(ARMATURE_AUTO) because in headless
    # Blender it sometimes adds a second armature modifier or clears the one
    # we add in Phase B.  Distance weights are reliable and work on any mesh.
    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    if len(mesh_obj.vertex_groups) > 0:
        bpy.ops.object.vertex_group_remove(all=True)

    # Vertex positions in local space (faster than world transform per vertex)
    verts_np = np.array(
        [[v.co.x, v.co.y, v.co.z] for v in mesh_obj.data.vertices],
        dtype=np.float32,
    )

    # Bone positions transformed into mesh local space
    mw_inv = mesh_obj.matrix_world.inverted()
    bones_data = []
    for bone in arm_obj.data.bones:
        head_w = arm_obj.matrix_world @ bone.head_local
        tail_w = arm_obj.matrix_world @ bone.tail_local
        head_l = mw_inv @ head_w
        tail_l = mw_inv @ tail_w
        mid_l  = (head_l + tail_l) / 2.0
        length = max((tail_l - head_l).length, 0.05)
        bones_data.append((
            bone.name,
            np.array([head_l.x, head_l.y, head_l.z], dtype=np.float32),
            np.array([tail_l.x, tail_l.y, tail_l.z], dtype=np.float32),
            np.array([mid_l.x,  mid_l.y,  mid_l.z],  dtype=np.float32),
            length,
        ))

    def point_to_segment_dist(pts, a, b):
        """Vectorised squared distance from N points to segment a→b."""
        ab  = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-12:
            return np.sum((pts - a) ** 2, axis=1)
        t       = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
        closest = a + t[:, None] * ab
        return np.sum((pts - closest) ** 2, axis=1)   # squared — sharper falloff

    n_verts = len(verts_np)
    n_bones = len(bones_data)
    # sq_dist[v, b] = squared distance from vertex v to bone b segment
    sq_dist = np.zeros((n_verts, n_bones), dtype=np.float32)
    lengths = np.zeros(n_bones, dtype=np.float32)

    for bi, (bname, head_l, tail_l, mid_l, length) in enumerate(bones_data):
        sq_dist[:, bi] = point_to_segment_dist(verts_np, head_l, tail_l)
        lengths[bi]    = length

    # Inverse-distance weight: w = 1 / (d^2 + epsilon)
    # epsilon = (bone_length * 0.15)^2 prevents division-by-zero at bone surface
    eps    = (lengths * 0.15) ** 2
    raw_w  = 1.0 / (sq_dist + eps[None, :])

    # Keep only top-4 influences per vertex (GLB limit) — zero out the rest
    TOP_K = 4
    if n_bones > TOP_K:
        # For each vertex, find the 4 bones with highest raw weight
        threshold = np.partition(raw_w, -TOP_K, axis=1)[:, -TOP_K:].min(axis=1, keepdims=True)
        raw_w     = np.where(raw_w >= threshold, raw_w, 0.0)

    # Normalise
    row_sums = raw_w.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums < 1e-9, 1.0, row_sums)
    norm_w   = (raw_w / row_sums).astype(np.float32)

    # Write vertex groups — only store non-zero entries
    for bi, (bname, *_) in enumerate(bones_data):
        vg   = mesh_obj.vertex_groups.new(name=bname)
        col  = norm_w[:, bi]
        idxs = np.where(col > 1e-4)[0].tolist()
        if idxs:
            vg.add(idxs, 0.0, "REPLACE")
            for vi in idxs:
                vg.add([vi], float(col[vi]), "REPLACE")

    # Sanity check: every vertex should sum to ~1.0
    total = norm_w.sum(axis=1)
    bad   = int(np.sum(np.abs(total - 1.0) > 0.01))
    print(f"  ✓ Weights: {n_verts} verts, top-{TOP_K} per vertex, {bad} verts with bad sum")

    # ── Phase B: armature modifier (clean, single, explicit) ─────────────────
    for m in list(mesh_obj.modifiers):
        if m.type == "ARMATURE":
            mesh_obj.modifiers.remove(m)

    arm_mod                   = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object            = arm_obj
    arm_mod.use_vertex_groups = True
    arm_mod.use_bone_envelopes = False   # vertex groups only, not envelopes
    print(f"  ✓ Armature modifier: object={arm_mod.object.name}  use_vertex_groups={arm_mod.use_vertex_groups}")

    # ── Phase C: parent relationship (Python only, no parent_set ops) ────────
    mesh_obj.parent      = arm_obj
    mesh_obj.parent_type = "OBJECT"
    mesh_obj.matrix_parent_inverse.identity()
    print("  ✓ Parent relationship set")

# ---------------------------------------------------------------------------
# BVH import and retargeting
# ---------------------------------------------------------------------------

# Bone names in the armature now match BVH joint names 1-to-1,
# so retargeting just iterates over the BVH bones directly.
# This list is the canonical set of joint names (must match BVH_HIERARCHY
# in AI Project.py).
ARMATURE_BONE_NAMES = [
    "hips", "spine", "chest", "neck", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
    "left_hip", "left_knee", "left_ankle",
    "right_hip", "right_knee", "right_ankle",
]


def import_bvh(bvh_path: str):
    """
    Import BVH and return the resulting armature object.
    The BVH is in metres (exported that way by AI Project.py).
    We hide it from the viewport so only our rigged armature is visible.
    """
    before = set(bpy.data.objects.keys())
    bpy.ops.import_anim.bvh(
        filepath=bvh_path,
        rotate_mode="XYZ",         # matches our BVH channel order (Xrotation Yrotation Zrotation)
        axis_forward="Y",          # our BVH is Z-up (Blender native), not Y-up
        axis_up="Z",
        use_fps_scale=True,
        update_scene_fps=True,
        update_scene_duration=True,
    )
    after = set(bpy.data.objects.keys())
    new   = list(after - before)
    if not new:
        raise RuntimeError("BVH import produced no objects.")
    bvh_obj = bpy.data.objects[new[0]]
    bvh_obj.name = "BVH_source"

    # The BVH is exported Y-up; Blender imports it with axis_forward="Y" axis_up="Z"
    # which should handle the mapping, but the armature object itself may still
    # have a residual rotation. Apply a -90° X rotation to bring it upright,
    # then apply transforms so constraints work in the correct space.
    import math
    bvh_obj.rotation_euler = (math.radians(-90), 0, 0)
    bpy.context.view_layer.objects.active = bvh_obj
    bvh_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Hide in viewport (it's only a driver for constraints, not the output)
    bvh_obj.hide_set(True)
    bvh_obj.hide_render = True

    print(f"  ✓ BVH imported: {bvh_obj.name}  ({len(bvh_obj.pose.bones)} bones)")
    return bvh_obj


def retarget_via_constraints(arm_obj, bvh_obj):
    """
    Add Copy Rotation (+ Copy Location for root) constraints on each bone
    of arm_obj pointing to the matching bone in bvh_obj.
    Bone names in our armature now match BVH joint names directly.
    """
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")

    bvh_bone_names  = {b.name for b in bvh_obj.pose.bones}
    arm_bone_names  = {b.name for b in arm_obj.pose.bones}
    matched, skipped = 0, 0

    for name in ARMATURE_BONE_NAMES:
        if name not in bvh_bone_names:
            print(f"    [skip] BVH has no bone named '{name}'")
            skipped += 1
            continue
        if name not in arm_bone_names:
            print(f"    [skip] Armature has no bone named '{name}'")
            skipped += 1
            continue

        pbone = arm_obj.pose.bones[name]

        # Set rotation mode to match what the BVH bake will produce
        pbone.rotation_mode = "XYZ"

        crot = pbone.constraints.new("COPY_ROTATION")
        crot.target       = bvh_obj
        crot.subtarget    = name
        crot.target_space = "WORLD"
        crot.owner_space  = "WORLD"
        crot.mix_mode     = "REPLACE"

        if name == "hips":
            cloc = pbone.constraints.new("COPY_LOCATION")
            cloc.target       = bvh_obj
            cloc.subtarget    = name
            cloc.target_space = "WORLD"
            cloc.owner_space  = "WORLD"

        matched += 1

    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"  ✓ Retargeting constraints applied ({matched} matched, {skipped} skipped)")


def bake_animation(arm_obj, frame_start, frame_end):
    """
    Bake all constraint-driven animation to keyframes, then remove constraints.
    Sets a uniform ZXY rotation mode on all pose bones first to avoid the
    'Multiple rotation mode' warning during GLB export.
    """
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")

    # Unify rotation mode so the exporter doesn't complain
    for pbone in arm_obj.pose.bones:
        pbone.rotation_mode = "XYZ"

    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(
        frame_start=frame_start,
        frame_end=frame_end,
        step=1,
        only_selected=True,
        visual_keying=True,
        clear_constraints=True,
        bake_types={"POSE"},
    )

    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"  ✓ Animation baked ({frame_start}→{frame_end})")

# ---------------------------------------------------------------------------
# GLB export
# ---------------------------------------------------------------------------

def export_glb(output_path: str, mesh_obj, arm_obj):
    """
    Export the rigged mesh + armature as GLB.

    The GLB exporter determines "has skin" by checking whether the mesh
    object is a child of an armature AND the mesh data name matches an
    object that the armature knows about.  The safest approach is:
    1. Rename both the Object AND its mesh Data block to "CharacterMesh"
    2. Set the armature as the mesh parent explicitly
    3. Select only these two objects and export with use_selection=True
    """
    # Rename object AND mesh data block — exporter uses the data block name
    mesh_obj.name      = "CharacterMesh"
    mesh_obj.data.name = "CharacterMesh"
    arm_obj.name       = "Armature"
    if arm_obj.data:
        arm_obj.data.name = "Armature"

    # Ensure parent relationship is correct
    if mesh_obj.parent != arm_obj:
        mesh_obj.parent      = arm_obj
        mesh_obj.parent_type = "OBJECT"

    # Verify armature modifier points to the right object
    arm_mod = next((m for m in mesh_obj.modifiers if m.type == "ARMATURE"), None)
    if arm_mod is None:
        arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object           = arm_obj
    arm_mod.use_vertex_groups = True

    print(f"  mesh object name : {mesh_obj.name}")
    print(f"  mesh data name   : {mesh_obj.data.name}")
    print(f"  armature mod obj : {arm_mod.object.name if arm_mod.object else None}")
    print(f"  vertex groups    : {len(mesh_obj.vertex_groups)}")

    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.hide_set(False)
    arm_obj.hide_set(False)
    mesh_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=output_path,
        export_format="GLB",
        export_animations=True,
        export_skins=True,
        export_apply=False,       # don't apply modifiers — keep armature deform live
        use_selection=True,       # only selected objects
    )
    print(f"  ✓ Exported → {output_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def diagnose_scene(label=""):
    """Print a full scene object inventory for debugging."""
    print(f"\n  --- Scene objects {label} ---")
    for obj in bpy.data.objects:
        mods  = [m.type for m in obj.modifiers] if hasattr(obj, "modifiers") else []
        vgrps = len(obj.vertex_groups) if hasattr(obj, "vertex_groups") else 0
        print(f"    {obj.name:35s} type={obj.type:8s} mods={mods} vgroups={vgrps} hide={obj.hide_get()}")
    print()


def main():
    args = parse_args()
    print("\n=== Blender Pipeline ===")
    print(f"  model  : {args.model}")
    print(f"  bvh    : {args.bvh}")
    print(f"  output : {args.output}")
    print(f"  Blender: {bpy.app.version_string}")
    print()

    # 1. Clean scene
    print("[1/7] Clearing scene...")
    clear_scene()
    diagnose_scene("after clear")

    # 2. Import model
    print("[2/7] Importing 3D model...")
    mesh_objs = import_model(args.model)
    print(f"  ✓ {len(mesh_objs)} mesh object(s) imported")
    diagnose_scene("after model import")

    # 3. Normalise
    print("[3/7] Normalising model (2 m tall, feet at origin)...")
    mesh_obj = normalise_model(mesh_objs, target_height=2.0)
    bbox     = [mesh_obj.matrix_world @ mathutils.Vector(c) for c in mesh_obj.bound_box]
    width    = max(v.x for v in bbox) - min(v.x for v in bbox)
    print(f"  ✓ Model: height=2.0 m, width={width:.3f} m")
    print(f"  Mesh object name: '{mesh_obj.name}'")
    print(f"  Mesh vertex count: {len(mesh_obj.data.vertices)}")

    # 4. Build armature
    print("[4/7] Building armature...")
    arm_obj = build_armature(mesh_obj)
    print(f"  ✓ Armature created ({len(arm_obj.data.bones)} bones)")
    print(f"  Bone names: {[b.name for b in arm_obj.data.bones]}")
    diagnose_scene("after armature build")

    # 5. Skin
    print("[5/7] Skinning mesh to armature...")
    skin_mesh_to_armature(mesh_obj, arm_obj)

    # --- Post-skin diagnostic ---
    diagnose_scene("after skinning")
    print(f"  Mesh modifiers: {[(m.name, m.type) for m in mesh_obj.modifiers]}")
    print(f"  Vertex groups : {[vg.name for vg in mesh_obj.vertex_groups]}")
    arm_mod = next((m for m in mesh_obj.modifiers if m.type == "ARMATURE"), None)
    if arm_mod:
        print(f"  Armature mod target: {arm_mod.object}")
    else:
        print("  [CRITICAL] No ARMATURE modifier on mesh after skinning!")

    # 6. Import BVH
    print("[6/7] Importing BVH motion data...")
    bvh_obj = import_bvh(args.bvh)
    diagnose_scene("after BVH import")

    # 7. Retarget + bake
    print("[7a/7] Applying retargeting constraints...")
    retarget_via_constraints(arm_obj, bvh_obj)

    frame_end = bpy.context.scene.frame_end
    print(f"[7b/7] Baking animation (1 → {frame_end})...")
    bake_animation(arm_obj, frame_start=1, frame_end=frame_end)

    # Remove BVH source armature (no longer needed)
    try:
        bvh_obj.hide_set(False)
        bpy.data.objects.remove(bvh_obj, do_unlink=True)
    except Exception:
        pass

    # Always re-assert modifier after bake (bake can leave modifier orphaned)
    arm_mod_post = next((m for m in mesh_obj.modifiers if m.type == "ARMATURE"), None)
    if arm_mod_post is None:
        print("  [fix] Re-adding armature modifier post-bake...")
        arm_mod_post = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod_post.object            = arm_obj
    arm_mod_post.use_vertex_groups = True
    print(f"  Post-bake modifier: target={arm_mod_post.object.name}, vgroups={arm_mod_post.use_vertex_groups}, vertex_groups_on_mesh={len(mesh_obj.vertex_groups)}")

    diagnose_scene("before export")

    # Names are set inside export_glb along with data block names

    # Export
    print("[Export] Writing GLB...")
    export_glb(args.output, mesh_obj, arm_obj)

    print("\n=== Done ===")


if __name__ == "__main__":
    main()