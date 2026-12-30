"""Hatches the wrong side of the cloth, so that a pattern lying the wrong way out is
plain to see. Amber where the wrong side is all one sees of a pattern."""

import bpy
import numpy as np

from .. import sides

INSIDE = (0.20, 0.21, 0.24, 0.62), (0.34, 0.36, 0.40, 0.75)  # cloth, hatching
ALARM = (0.72, 0.36, 0.05, 0.70), (1.0, 0.74, 0.25, 0.95)

_handle = None
_stamps = {}  # object name -> goes up when its shape changes
_all = [0]
_batches = {}
_shaders = {}


def shader(dimensions):
    import gpu

    if dimensions not in _shaders:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "cloth")
        info.push_constant("VEC4", "line")
        info.push_constant("FLOAT", "size")
        info.vertex_in(0, "VEC3" if dimensions == 3 else "VEC2", "pos")
        info.fragment_out(0, "VEC4", "color")
        place = "vec4(pos, 1.0)" if dimensions == 3 else "vec4(pos, 0.0, 1.0)"
        info.vertex_source(f"void main(){{ gl_Position = ModelViewProjectionMatrix * {place};"
                           " gl_Position.z -= 2e-6 * gl_Position.w; }")
        info.fragment_source("void main(){ float at = mod(gl_FragCoord.x + gl_FragCoord.y, 9.0 * size);"
                             " color = at < 1.6 * size ? line : cloth; }")
        _shaders[dimensions] = gpu.shader.create_from_info(info)
    return _shaders[dimensions]


def use(dimensions, look):
    import gpu

    s = shader(dimensions)
    s.bind()
    s.uniform_float("ModelViewProjectionMatrix",
                    gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    s.uniform_float("cloth", look[0])
    s.uniform_float("line", look[1])
    s.uniform_float("size", bpy.context.preferences.system.ui_scale)
    return s


def stamp(name):
    return _all[0], _stamps.get(name, 0)


@bpy.app.handlers.persistent
def _changed(_scene, depsgraph):
    for update in depsgraph.updates:
        if isinstance(update.id, bpy.types.Object) and update.is_updated_geometry:
            _stamps[update.id.name] = _stamps.get(update.id.name, 0) + 1


@bpy.app.handlers.persistent
def _all_changed(*_args):
    _all[0] += 1


def triangles(obj, graph):
    """(points, vertices per triangle, pattern per triangle) as the 3D view shows them."""
    me = obj.evaluated_get(graph).data
    if "md_pattern" not in me.attributes:
        return None
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    return (sides._get(me.vertices, "co", len(me.vertices), 3, np.float32),
            sides._get(me.loop_triangles, "vertices", count, 3),
            sides.patterns_of(me)[sides._get(me.loop_triangles, "polygon_index", count)])


def _is_solid(obj):
    from ..operators import add_finish

    modifier = add_finish.modifier_of(obj)
    return "stitcher_finished" in obj or (modifier is not None and modifier.show_viewport)


def _batch(obj, graph):
    from gpu_extras.batch import batch_for_shader

    known = sides.known(obj)
    key = stamp(obj.name), len(obj.data.polygons), tuple(known)
    kept = _batches.get(obj.name)
    if kept is not None and kept[0] == key:
        return kept[1]
    parts, found = [], triangles(obj, graph)
    if found is not None:
        co, tris, pattern = found
        wrong = np.isin(pattern, known)
        for mine, look in ((~wrong, INSIDE), (wrong, ALARM)):
            if mine.any():
                parts.append((batch_for_shader(shader(3), "TRIS", {"pos": co}, indices=tris[mine]), look))
    _batches[obj.name] = key, parts
    return parts


def _draw():
    from . import wanted

    context = bpy.context
    if not wanted(context) or not context.scene.stitcher.show_sides or bpy.app.is_job_running("OBJECT_BAKE") \
            or context.space_data.shading.type == "WIREFRAME":
        return
    objects = [o for o in context.visible_objects if o.type == "MESH" and o.mode == "OBJECT"
               and "md_pattern" in o.data.attributes and not _is_solid(o)]
    if not objects:
        return
    import gpu

    # As it is: bringing it up to date from here would wait for ever while something bakes
    graph = context.view_layer.depsgraph
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    try:
        for obj in objects:
            gpu.state.face_culling_set("FRONT" if obj.matrix_world.determinant() >= 0 else "BACK")
            for batch, look in _batch(obj, graph):
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(obj.matrix_world)
                    batch.draw(use(3, look))
    finally:
        gpu.state.face_culling_set("NONE")
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


_LISTEN = (("depsgraph_update_post", _changed), ("frame_change_post", _all_changed), ("undo_post", _all_changed),
           ("redo_post", _all_changed), ("load_post", _all_changed))


def register_draw_handler():
    global _handle
    if bpy.app.background or _handle is not None:
        return
    # Before the highlights and the sewing, which belong on top
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    for name, function in _LISTEN:
        getattr(bpy.app.handlers, name).append(function)


def unregister_draw_handler():
    global _handle
    for name, function in _LISTEN:
        handlers = getattr(bpy.app.handlers, name)
        for old in [h for h in handlers if h.__name__ == function.__name__ and h.__module__ == function.__module__]:
            handlers.remove(old)
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    _batches.clear()
    _shaders.clear()
