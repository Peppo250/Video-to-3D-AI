"""
Render a ground-truth dance video from an animated character, and save the true joint
positions per frame. Run inside Blender:

  blender -b --factory-startup --python tests/render_gt.py -- \
      --model testdata/Michelle/Michelle.glb --action SambaDance --out testdata/gt/samba_front.mp4 \
      [--yaw 0] [--elev 0] [--res 960x540] [--fps 30]

Writes <out>.mp4 and <out>_gt.npz (joint world positions for the mapped humanoid bones).
"""
import sys
import os
import math
import argparse

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import blender_pipeline as bp  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--action", required=True, help="substring of the action name")
    p.add_argument("--action-from", default=None,
                   help="take the action from this other model (same bone names, e.g. two Mixamo rigs)")
    p.add_argument("--dist", type=float, default=2.2, help="camera distance in body sizes")
    p.add_argument("--out", required=True)
    p.add_argument("--yaw", type=float, default=0.0, help="camera yaw around the dancer (deg)")
    p.add_argument("--elev", type=float, default=5.0, help="camera elevation (deg)")
    p.add_argument("--res", default="960x540")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--no-render", action="store_true", help="only (re)write the ground-truth file")
    a = p.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if a.action_from:                      # load the donor's actions, then delete the donor
        donor = bp.import_model(os.path.abspath(a.action_from))
        for o in donor:
            bpy.data.objects.remove(o, do_unlink=True)
        for x in bpy.data.actions:
            x.use_fake_user = True
        keep = {x.name for x in bpy.data.actions if a.action.lower() in x.name.lower()}
        for x in list(bpy.data.actions):
            if x.name not in keep:
                bpy.data.actions.remove(x)
    new = bp.import_model(os.path.abspath(a.model))
    arm = max([o for o in new if o.type == "ARMATURE"], key=lambda o: len(o.data.bones))
    act = next(x for x in bpy.data.actions if a.action.lower() in x.name.lower())
    arm.animation_data_create()
    arm.animation_data.action = act
    scn = bpy.context.scene
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    if a.max_frames:
        f1 = min(f1, f0 + a.max_frames - 1)
    scn.frame_start, scn.frame_end = f0, f1
    scn.render.fps = a.fps

    mapping = bp.map_bones(arm)

    # ground truth joint positions (world) + framing
    gt, names = [], list(mapping.keys())
    for f in range(f0, f1 + 1):
        scn.frame_set(f)
        gt.append([(arm.matrix_world @ arm.pose.bones[mapping[k]].head)[:] for k in names])
    gt = np.array(gt, np.float32)
    np.savez(os.path.splitext(a.out)[0] + "_gt.npz", joints=gt, names=np.array(names),
             frame_start=f0, fps=a.fps)

    pts = gt.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    center = Vector(((lo + hi) / 2).tolist())
    height = float(hi[2] - lo[2]) + 0.25
    span = max(float(hi[0] - lo[0]), float(hi[1] - lo[1])) + 0.8

    # camera: perspective, like a phone on a tripod
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 35
    cam = bpy.data.objects.new("Cam", cam_d)
    scn.collection.objects.link(cam)
    scn.camera = cam
    yaw, el = math.radians(a.yaw), math.radians(a.elev)
    dist = max(height, span) * a.dist
    d = Vector((math.sin(yaw) * math.cos(el), -math.cos(yaw) * math.cos(el), math.sin(el)))
    cam.location = center + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()

    # floor, lights
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, float(lo[2]) - 0.02))
    floor = bpy.context.active_object
    mat = bpy.data.materials.new("Floor")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.42, 0.40, 0.38, 1)
    floor.data.materials.append(mat)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scn.collection.objects.link(sun)
    if scn.world is None:
        scn.world = bpy.data.worlds.new("World")
    scn.world.use_nodes = True
    scn.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.58, 0.62, 1)
    scn.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8

    w, h = (int(x) for x in a.res.split("x"))
    scn.render.resolution_x, scn.render.resolution_y = w, h
    # ground truth in image space (pixels) for checking the 2D detector
    from bpy_extras.object_utils import world_to_camera_view
    gt2d = []
    for i, f in enumerate(range(f0, f1 + 1)):
        uv = [world_to_camera_view(scn, cam, Vector(p)) for p in gt[i]]
        gt2d.append([(c.x * w, (1 - c.y) * h) for c in uv])
    np.savez(os.path.splitext(a.out)[0] + "_gt.npz", joints=gt, names=np.array(names),
             frame_start=f0, fps=a.fps, joints2d=np.array(gt2d, np.float32))
    if a.no_render:
        return
    scn.render.engine = "BLENDER_EEVEE_NEXT" if bpy.app.version >= (4, 2, 0) else "BLENDER_EEVEE"
    scn.render.resolution_x, scn.render.resolution_y = w, h
    scn.render.image_settings.file_format = "FFMPEG"
    scn.render.ffmpeg.format = "MPEG4"
    scn.render.ffmpeg.codec = "H264"
    scn.render.ffmpeg.constant_rate_factor = "HIGH"
    out = os.path.abspath(a.out)
    scn.render.filepath = out
    print(f"rendering {f1 - f0 + 1} frames -> {out}", flush=True)
    bpy.ops.render.render(animation=True)
    if not os.path.exists(out):
        dd, base = os.path.split(out)
        st = os.path.splitext(base)[0]
        for fn in os.listdir(dd):
            if fn.startswith(st) and fn.endswith(".mp4") and fn != base:
                os.replace(os.path.join(dd, fn), out)
                break
    print("done", flush=True)


if __name__ == "__main__":
    main()
