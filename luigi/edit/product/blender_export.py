"""Run inside Blender (headless): export a .blend's product to GLB. Conversion only; the Blender render bridge stays
Later (P8_DECISIONS.md). Called by luigi.edit.product.models.convert_blend:

    Blender -b product.blend --python blender_export.py -- out.glb [root object name]

Exports the named root object and everything under it (or every visible mesh when no root is named), with modifiers
applied, +Y up, packed textures embedded in the GLB. Our own code (Blender's Python API).
"""
import sys

import bpy  # type: ignore[import-not-found]  # only inside Blender

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = argv[0]
root = argv[1] if len(argv) > 1 else None
bpy.ops.object.select_all(action="DESELECT")
picked = []
if root:
    r = bpy.data.objects.get(root)
    if r is None:
        raise SystemExit(f"blender_export: no object named {root!r}")
    for o in [r, *r.children_recursive]:
        if o.visible_get() and not o.hide_render:
            o.select_set(True)
            picked.append(o.name)
else:
    for o in bpy.data.objects:
        if o.type == "MESH" and o.visible_get() and not o.hide_render:
            o.select_set(True)
            picked.append(o.name)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_apply=True, export_yup=True)
print("LUIGI_EXPORTED", out, len(picked), ",".join(picked))
