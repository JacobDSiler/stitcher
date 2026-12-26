bl_info = {
    "name": "Stitcher",
    "author": "Serpe",
    "version": (2, 10, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Stitcher",
    "description": "Detect and visualize boundary seams for mesh stitching (Marvelous Designer workflow). Stable UID identity model.",
    "category": "Mesh",
}

import bpy
from . import properties, detection, identity, matching, stitching, operators, pairing_ops, panels, drawing
from .data import sew_pairs as data_sew_pairs
from .operators import sew_free, sew_group, edit_sewing, free_sewing, export_pdf, import_md, magic_run, retopo_prep, retopo_native, garments, uv_pack, bake_maps, thickness, uv_relax, production, reduce, findings, clearance, deform_density
from .drawing import sew_indicators


def _depsgraph_update_handler(scene, depsgraph):
    """Refresh cached data when objects with boundary data change.

    Identity lives in the ``stitcher_uid`` mesh attribute, so this handler
    only refreshes DISPLAY CACHES (vertex_index / world_co). It is
    read-only on meshes — safe inside a depsgraph callback. Transform-only
    updates skip the uid-map rebuild for speed.
    """
    props = scene.stitcher

    if not props.has_detection_data:
        return

    tracked_names = {ob.object_name for ob in props.object_boundaries}
    if not tracked_names:
        return

    # Collect which tracked objects changed, and how
    to_refresh = {}  # name -> geometry_changed (bool)
    for update in depsgraph.updates:
        uid_data = update.id
        name = getattr(uid_data, "name", None)
        if name not in tracked_names:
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

    operators.register()
    pairing_ops.register()
    sew_free.register()
    sew_group.register()
    edit_sewing.register()
    free_sewing.register()
    panels.register()
    export_pdf.register()
    import_md.register()
    magic_run.register()
    retopo_prep.register()
    retopo_native.register()
    garments.register()
    uv_pack.register()
    bake_maps.register()
    thickness.register()
    uv_relax.register()
    production.register()
    reduce.register()
    clearance.register()
    deform_density.register()
    findings.register()
    drawing.register_draw_handler()
    sew_indicators.register_draw_handler()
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
    _try(sew_indicators.unregister_draw_handler)
    _try(drawing.unregister_draw_handler)
    _try(findings.unregister)
    _try(clearance.unregister)
    _try(deform_density.unregister)
    _try(reduce.unregister)
    _try(production.unregister)
    _try(uv_relax.unregister)
    _try(thickness.unregister)
    _try(bake_maps.unregister)
    _try(uv_pack.unregister)
    _try(garments.unregister)
    _try(retopo_native.unregister)
    _try(retopo_prep.unregister)
    _try(magic_run.unregister)
    _try(import_md.unregister)
    _try(export_pdf.unregister)
    _try(panels.unregister)
    _try(free_sewing.unregister)
    _try(edit_sewing.unregister)
    _try(sew_group.unregister)
    _try(sew_free.unregister)
    _try(pairing_ops.unregister)
    _try(operators.unregister)

    def _del_scene_props():
        if hasattr(bpy.types.Scene, "sew_pairs"):
            del bpy.types.Scene.sew_pairs

    _try(_del_scene_props)
    _try(properties.unregister)
    _try(data_sew_pairs.unregister)


if __name__ == "__main__":
    register()
