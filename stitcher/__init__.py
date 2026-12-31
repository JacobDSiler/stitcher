bl_info = {
    "name": "Stitcher",
    "author": "Serpe",
    "version": (2, 24, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Stitcher",
    "description": "Detect and visualize boundary seams for mesh stitching (Marvelous Designer workflow). Stable UID identity model.",
    "category": "Mesh",
}

import sys

# "Reload Scripts" re-runs only this file, so drop the submodules first:
# otherwise Blender keeps running the old code after a file changes.
for _name in [n for n in sys.modules if n.startswith(__name__ + ".")]:
    del sys.modules[_name]

import bpy

from . import detection, drape, drawing, identity, jobs, matching, operators, pairing_ops, panels, properties, sides, stitching, toolbar
from .data import sew_pairs as data_sew_pairs
from .drawing import draft_view, pattern_window as sheet_drawing, sew_indicators, sides_view
from .operators import (
    add_finish, add_mannequin, bake_maps, clearance, deform_density, edit_pattern, edit_sewing, export_pdf, findings, flip_sides, free_sewing, garments, guide,
    import_md, magic_run, draw_pattern, mirror_patterns, pattern_window, production, reduce, retopo, retopo_native, retopo_prep, sew_free,
    sew_group, simulate, thickness, uv_pack, uv_relax,
    wear_test,
)

_MODULES = (
    jobs, operators, pairing_ops, sew_free, sew_group, edit_sewing, free_sewing,
    panels, import_md, magic_run, simulate, add_mannequin, retopo, retopo_prep, retopo_native, garments, uv_pack,
    bake_maps, thickness, add_finish, flip_sides, uv_relax, production, reduce, clearance, deform_density, wear_test, findings,
    export_pdf, mirror_patterns, draw_pattern, edit_pattern, pattern_window, guide, toolbar,
)


def _depsgraph_update_handler(scene, depsgraph):
    """Refresh cached data when objects with boundary data change.

    Identity lives in the ``stitcher_uid`` mesh attribute, so this handler
    only refreshes DISPLAY CACHES (vertex_index / world_co). It is
    read-only on meshes — safe inside a depsgraph callback. Transform-only
    updates skip the uid-map rebuild for speed.
    """
    props = getattr(scene, "stitcher", None)

    if props is None or not props.has_detection_data:
        return

    tracked_names = {ob.object_name for ob in props.object_boundaries}
    if not tracked_names:
        return

    if any(scene.objects.get(name) is None for name in tracked_names):
        properties.follow_renames(scene)

    # Collect which tracked objects changed, and how
    to_refresh = {}  # name -> geometry_changed (bool)
    for update in depsgraph.updates:
        uid_data = update.id
        if not isinstance(uid_data, bpy.types.Object):
            continue
        name = uid_data.name
        if name not in tracked_names or name in drape.running:
            continue
        geometry = bool(getattr(update, "is_updated_geometry", True))
        transform = bool(getattr(update, "is_updated_transform", True))
        if not (geometry or transform):
            continue
        to_refresh[name] = to_refresh.get(name, False) or geometry

    for obj_name, geometry_changed in to_refresh.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            continue
        properties.refresh_object_caches(
            props, obj, update_indices=geometry_changed
        )


def register():
    # Clean up any leftover state from a previous failed register attempt.
    # unregister() is step-resilient, so this always cleans everything it
    # can, and each module's register is itself self-healing (see reg.py) —
    # enabling works regardless of what state a previous session left.
    try:
        unregister()
    except Exception:
        pass

    # Register data types first (SewPair needs to exist before SceneProps)
    data_sew_pairs.register()
    properties.register()

    # Add sew_pairs collection to SceneProps now that both types are registered
    bpy.types.Scene.sew_pairs = bpy.props.CollectionProperty(
        type=data_sew_pairs.STITCHER_SewPair
    )

    for module in _MODULES:
        module.register()
    sides_view.register_draw_handler()
    drawing.register_draw_handler()
    sew_indicators.register_draw_handler()
    sheet_drawing.register_draw_handler()
    draft_view.register_draw_handler()  # over the patterns
    if _depsgraph_update_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_update_handler)


def unregister():
    # Every step runs independently — one failure (e.g. after a partial
    # register) must never block the cleanup of the remaining state, or
    # the addon becomes un-enableable until Blender restarts.
    def _try(fn):
        try:
            fn()
        except Exception:
            pass

    _try(lambda: bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_update_handler))
    _try(draft_view.unregister_draw_handler)
    _try(sheet_drawing.unregister_draw_handler)
    _try(sew_indicators.unregister_draw_handler)
    _try(drawing.unregister_draw_handler)
    _try(sides_view.unregister_draw_handler)
    for module in reversed(_MODULES):
        _try(module.unregister)

    def _del_scene_props():
        if hasattr(bpy.types.Scene, "sew_pairs"):
            del bpy.types.Scene.sew_pairs

    _try(_del_scene_props)
    _try(properties.unregister)
    _try(data_sew_pairs.unregister)


if __name__ == "__main__":
    register()
