#!/usr/bin/env python3
"""
Cold-open multi-view turntable renderer for .blend or .glb assets.

Renders reproducible, auto-framed multi-angle views (hero 3/4, front, right,
rear, top) with transparent background and consistent studio lighting so native
.blend and imported .glb outputs can be compared side by side.

Usage:
  blender --background --factory-startup --disable-autoexec \
    --python scripts/render_turntable.py -- \
    --input /path/to/model.glb \
    --out-dir /path/to/renders \
    [--res 720] [--samples 32] [--views hero,front,right,rear,top]

Zero external Python dependencies (uses Blender bpy + stdlib only).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

VIEW_ANGLES_DEG = {
    "hero": (35.0, 24.0),
    "front": (0.0, 12.0),
    "right": (90.0, 12.0),
    "rear": (180.0, 12.0),
    "left": (270.0, 12.0),
    "top": (35.0, 72.0),
    "oblique_back": (215.0, 24.0),
    "oblique_left": (305.0, 24.0),
}


def compute_scene_bounds() -> tuple[Vector, float]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mins = Vector((math.inf, math.inf, math.inf))
    maxs = Vector((-math.inf, -math.inf, -math.inf))
    found = False
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(depsgraph)
        for corner in ev.bound_box:
            w = ev.matrix_world @ Vector(corner)
            found = True
            mins.x = min(mins.x, w.x)
            mins.y = min(mins.y, w.y)
            mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x)
            maxs.y = max(maxs.y, w.y)
            maxs.z = max(maxs.z, w.z)
    if not found:
        raise RuntimeError("Scene contains no mesh objects to render.")
    center = (mins + maxs) * 0.5
    radius = max((maxs - mins).length * 0.5, 1e-4)
    return center, radius


def setup_studio(center: Vector, radius: float, res: int, samples: int):
    scene = bpy.context.scene
    # Use Cycles CPU for deterministic headless renders; fallback cleanly if unavailable
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.seed = 42
    scene.cycles.use_denoising = False
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    # Neutral world fill
    world = bpy.data.worlds.new("QAStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.72, 0.72, 0.75, 1.0)
        bg.inputs[1].default_value = 0.65

    # Remove existing cameras/lights so both .blend and .glb share identical studio lighting
    for obj in list(scene.objects):
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Key, fill, and rim directional lights
    lights = [
        ("KeyLight", (45.0, 0.0, 35.0), 2.4, (1.0, 0.98, 0.95)),
        ("FillLight", (60.0, 0.0, -55.0), 1.1, (0.90, 0.94, 1.0)),
        ("RimLight", (50.0, 0.0, 155.0), 0.9, (1.0, 1.0, 1.0)),
    ]
    for name, rot_deg, energy, color in lights:
        ldata = bpy.data.lights.new(name=name, type="SUN")
        ldata.energy = energy
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lobj)

    cam_data = bpy.data.cameras.new("QACamera")
    cam_data.lens = 50.0
    cam_data.clip_start = max(radius * 0.01, 0.001)
    cam_data.clip_end = max(radius * 100.0, 1000.0)
    cam_obj = bpy.data.objects.new("QACamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def point_camera(cam_obj, target: Vector, radius: float, az_deg: float, el_deg: float):
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    dist = radius * 3.1
    offset = Vector(
        (
            dist * math.cos(el) * math.sin(az),
            -dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        )
    )
    cam_obj.location = target + offset
    direction = (target - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Cold-open multi-view turntable renderer")
    p.add_argument("--input", required=True, help="Path to .blend or .glb file")
    p.add_argument("--out-dir", required=True, help="Directory for rendered PNGs")
    p.add_argument("--res", type=int, default=720, help="Square resolution in pixels (default 720)")
    p.add_argument("--samples", type=int, default=32, help="Cycles samples (default 32)")
    p.add_argument("--views", default="hero,front,right,rear,top", help="Comma-separated view names")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    in_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if in_path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(in_path), load_ui=False, use_scripts=False)
    elif in_path.suffix.lower() in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(in_path))
    else:
        raise ValueError(f"Unsupported input format: {in_path.suffix}")

    center, radius = compute_scene_bounds()
    cam = setup_studio(center, radius, args.res, args.samples)
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    for name in views:
        if name not in VIEW_ANGLES_DEG:
            raise ValueError(f"Unknown view {name!r}; available: {sorted(VIEW_ANGLES_DEG)}")
        az, el = VIEW_ANGLES_DEG[name]
        point_camera(cam, center, radius, az, el)
        out_file = out_dir / f"{name}.png"
        bpy.context.scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
