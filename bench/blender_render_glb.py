"""Render a mesh deliverable with the benchmark rig (executed inside Blender).

Usage:
    blender --background --factory-startup --python-use-system-env \
        --python bench/blender_render_glb.py -- \
        --glb model.glb --output-dir renders/ --resolution 512 --samples 64

Imports the mesh (with explicit axis handling for `.obj` files, e.g. Z-up
Procedura outputs via `--obj-forward-axis Y --obj-up-axis Z` or sibling
`deliverable_meta.json`), realizes Geometry Nodes instances, optionally exports
a standardized Y-up GLB, applies the vendored 3DHarnessBench camera/light rig,
and writes the four canonical views Image_005/015/025/035.png.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import bpy
from mathutils import Vector

SCENE_RIG_VERSION = "benchmark_extent_squared_v1"
GEOMETRY_PREP_VERSION = "realize_gn_instances_v1"
RENDERABLE_TYPES = (
    "MESH", "CURVE", "SURFACE", "FONT", "META",
    "VOLUME", "POINTCLOUD", "CURVES", "GREASEPENCIL",
)
VIEWS = (
    (5, "Image_005.png"),
    (15, "Image_015.png"),
    (25, "Image_025.png"),
    (35, "Image_035.png"),
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--engine", default="CYCLES",
                        choices=("CYCLES", "BLENDER_EEVEE"))
    parser.add_argument("--export-glb", default=None,
                        help="optional path to export a normalised Y-up GLB")
    parser.add_argument("--light-power", type=float, default=1.0)
    parser.add_argument("--light-ref-extent", type=float, default=2.5)
    parser.add_argument("--grey-shaded", action="store_true")
    parser.add_argument("--grey-value", type=float, default=0.55)
    parser.add_argument("--strip-materials", action="store_true")
    parser.add_argument("--obj-forward-axis", default=None,
                        help="Blender obj_import forward_axis (e.g. Y for Z-up OBJ)")
    parser.add_argument("--obj-up-axis", default=None,
                        help="Blender obj_import up_axis (e.g. Z for Z-up OBJ)")
    return parser.parse_args(argv)


def _resolve_obj_axes(path: Path, forward_axis: str | None,
                      up_axis: str | None) -> tuple[str, str]:
    """Resolve OBJ import axes from explicit flags or sibling deliverable_meta.json."""
    if forward_axis and up_axis:
        return forward_axis, up_axis
    meta_path = path.parent / "deliverable_meta.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    resolved_up = up_axis or meta.get("up_axis") or "Y"
    resolved_fwd = forward_axis or meta.get("forward_axis") or (
        "Y" if resolved_up == "Z" else "NEGATIVE_Z"
    )
    return str(resolved_fwd), str(resolved_up)


def _realize_geometry_node_instances(modifier) -> int:
    if modifier.type != "NODES" or modifier.node_group is None:
        return 0
    tree = modifier.node_group
    inserted = 0
    for output in [
        node for node in tree.nodes
        if node.bl_idname == "NodeGroupOutput"
        and getattr(node, "is_active_output", True)
    ]:
        for socket in output.inputs:
            if getattr(socket, "type", None) != "GEOMETRY" or not socket.is_linked:
                continue
            link = socket.links[0]
            if link.from_node.bl_idname == "GeometryNodeRealizeInstances":
                continue
            source = link.from_socket
            realize = tree.nodes.new("GeometryNodeRealizeInstances")
            realize.name = f"__bench_realize_instances_{inserted}"
            realize.location = (output.location.x - 180,
                                output.location.y - 80 * inserted)
            tree.links.remove(link)
            tree.links.new(source, realize.inputs["Geometry"])
            tree.links.new(realize.outputs["Geometry"], socket)
            inserted += 1
    return inserted


def import_mesh(path: Path, *, obj_forward_axis: str | None = None,
                obj_up_axis: str | None = None) -> tuple[str | None, str | None]:
    suffix = path.suffix.lower()
    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
        return None, None
    if suffix == ".obj":
        fwd, up = _resolve_obj_axes(path, obj_forward_axis, obj_up_axis)
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis=fwd, up_axis=up)
        return fwd, up
    if suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
        return None, None
    raise ValueError(f"Unsupported mesh format: {path.suffix}")


def _prepare_geometry(*, strip_materials: bool = False) -> list:
    for obj in list(bpy.context.scene.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)
    geometry = [o for o in bpy.context.scene.objects if o.type in RENDERABLE_TYPES]
    if len(geometry) > 1:
        for obj in list(geometry):
            if obj.name == "Cube" and obj.location == Vector((0, 0, 0)):
                bpy.data.objects.remove(obj, do_unlink=True)
    geometry = [o for o in bpy.context.scene.objects if o.type in RENDERABLE_TYPES]
    for obj in geometry:
        for mod in list(obj.modifiers):
            _realize_geometry_node_instances(mod)
        if strip_materials and hasattr(obj.data, "materials"):
            obj.data.materials.clear()
    return geometry


def _greyify_all_materials(value: float) -> int:
    """Replace every material with the benchmark neutral grey shader."""
    grey = (value, value, value, 1.0)
    n_materials = 0
    for material in bpy.data.materials:
        try:
            material.use_nodes = True
            node_tree = material.node_tree
            for node in list(node_tree.nodes):
                node_tree.nodes.remove(node)
            bsdf = node_tree.nodes.new("ShaderNodeBsdfPrincipled")
            output = node_tree.nodes.new("ShaderNodeOutputMaterial")
            output.location = (300, 0)
            bsdf.inputs["Base Color"].default_value = grey
            bsdf.inputs["Roughness"].default_value = 0.5
            bsdf.inputs["Metallic"].default_value = 0.0
            for key, socket_value in (
                ("Specular IOR Level", 0.3),
                ("Specular", 0.3),
                ("Alpha", 1.0),
                ("Transmission Weight", 0.0),
                ("Emission Strength", 0.0),
            ):
                socket = bsdf.inputs.get(key)
                if socket is not None:
                    socket.default_value = socket_value
            node_tree.links.new(bsdf.outputs[0], output.inputs[0])
            material.diffuse_color = grey
            for attr, attr_val in (("blend_method", "OPAQUE"),
                                   ("use_backface_culling", False)):
                if hasattr(material, attr):
                    try:
                        setattr(material, attr, attr_val)
                    except (AttributeError, TypeError):
                        pass
            n_materials += 1
        except Exception:
            pass
    if bpy.data.materials:
        bpy.context.view_layer.material_override = bpy.data.materials[0]
    bpy.context.view_layer.update()
    return n_materials


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log: dict[str, object] = {
        "source": str(args.glb),
        "samples": args.samples,
        "resolution": args.resolution,
        "engine": args.engine,
        "rig_version": SCENE_RIG_VERSION,
        "geometry_prep_version": GEOMETRY_PREP_VERSION,
        "light_power": args.light_power,
        "light_ref_extent": args.light_ref_extent,
        "grey_shaded": bool(args.grey_shaded),
        "grey_value": args.grey_value if args.grey_shaded else None,
        "obj_forward_axis": None,
        "obj_up_axis": None,
        "status": None,
        "n_meshes": 0,
        "n_materials_greyed": 0,
        "extent": None,
        "n_views_rendered": 0,
        "latency_s": None,
        "error": None,
    }
    try:
        from core.blender_scene_setup import clear_scene, setup_scene
        clear_scene()
        fwd, up = import_mesh(
            Path(args.glb),
            obj_forward_axis=args.obj_forward_axis,
            obj_up_axis=args.obj_up_axis,
        )
        log["obj_forward_axis"] = fwd
        log["obj_up_axis"] = up

        geometry = _prepare_geometry(strip_materials=args.strip_materials)
        log["n_meshes"] = len(geometry)
        if not geometry:
            raise ValueError("Imported file contains no renderable geometry")

        if args.export_glb:
            export_path = Path(args.export_glb)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.object.select_all(action="DESELECT")
            for obj in geometry:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = geometry[0]
            bpy.ops.export_scene.gltf(
                filepath=str(export_path),
                export_format="GLB",
                use_selection=True,
                export_apply=True,
                export_yup=True,
                export_materials="NONE" if args.strip_materials else "EXPORT",
            )
            log["exported_glb"] = str(export_path)

        cam, center, cam_r, cam_h, extent = setup_scene(
            geometry,
            args.resolution,
            args.samples,
            args.engine,
            light_power=args.light_power,
            light_ref_extent=args.light_ref_extent,
        )
        log["extent"] = float(extent)
        if args.grey_shaded:
            log["n_materials_greyed"] = _greyify_all_materials(args.grey_value)
        scene = bpy.context.scene
        for frame, name in VIEWS:
            angle = 2 * math.pi * frame / 40
            cam.location = (cam_r * math.cos(angle), cam_r * math.sin(angle), cam_h)
            cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(out_dir / name)
            bpy.ops.render.render(write_still=True)
            log["n_views_rendered"] = int(log["n_views_rendered"]) + 1
        log["status"] = "OK" if log["n_views_rendered"] == 4 else "ERR_RENDER"
    except Exception as exc:
        log["status"] = "ERR_RENDER"
        log["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        log["latency_s"] = round(time.monotonic() - started, 2)
        (out_dir / "render_log.json").write_text(json.dumps(log, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
