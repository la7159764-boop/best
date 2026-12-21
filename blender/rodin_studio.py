"""Blender 5.3: assemble the attributed Hyper3D collection for the room in room.ts."""
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.request import urlopen

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from campus_cast import STAGING, OUT, simplify, surface, export, weld


def source(db, name):
    item = db["objects"][name]
    def matches(path):
        return hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    for path in STAGING.glob("*.glb"):
        if matches(path):
            return path
    path = STAGING / (name + ".glb")
    url = db["source"] + "/resolve/" + db["revision"] + "/" + item["file"]
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(name + " source changed")
    path.write_bytes(data)
    return path


def build():
    db = json.loads((OUT / "rodin-sources.json").read_text("utf8"))
    STAGING.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects = []
    # x, base height, z and yaw in Three.js coordinates. The chair becomes a seat prototype.
    setting = {
        "Bentwood": (14000, 0, 0, 0, 180, .54),
        "Biplane": (19000, -1.70, 1.39, -2.25, 34, .86),
        "Camera": (15500, -1.72, .79, -2.26, 23, .44),
        "Robot": (18000, 1.68, 1.39, -2.26, -22, .43),
        "Rover": (14000, 1.70, .79, -2.26, -54, .65),
    }
    for name, (count, x, y, z, yaw, size) in setting.items():
        bpy.ops.import_scene.gltf(filepath=str(source(db, name)), import_shading='NORMALS')
        obj = next(o for o in bpy.context.selected_objects if o.type == 'MESH')
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        obj.name = obj.data.name = name
        weld(obj)
        simplify(obj, count)
        surface(obj, name, 768 if name == "Bentwood" else 512)
        low = Vector([min(p[i] for p in obj.bound_box) for i in range(3)])
        high = Vector([max(p[i] for p in obj.bound_box) for i in range(3)])
        center = Vector(((high.x + low.x)/2, (high.y + low.y)/2, low.z))
        for v in obj.data.vertices:
            v.co -= center
        if name == "Bentwood":
            obj.dimensions = (.54, .62, .855)
        else:
            obj.scale *= size / max(high-low)
        obj.rotation_mode = "XYZ"
        obj.rotation_euler.z = math.radians(yaw)
        obj.location = (x, -z, y)
        objects.append(obj)
        print("STUDIO", name, list(obj.dimensions), flush=True)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    export(OUT / "rodin-studio.glb")


build()
