"""Finding edges, editing segment points, and selecting."""

import bpy
from bpy.props import IntProperty, StringProperty

from .. import detection, identity, properties
from ..drawing import sew_indicators
from ..picking import find_loop
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import ViewportTool


def target_meshes(context):
    objects = [o for o in context.selected_objects if o.type == "MESH"]
    active = context.active_object
    if active is not None and active.type == "MESH" and active not in objects:
        objects.insert(0, active)
    return objects


def selected_garments(context):
    """Selected objects that already have outlines."""
    properties.follow_renames(context.scene)
    known = properties.tracked_names(context.scene.stitcher)
    return [o for o in target_meshes(context) if o.name in known]


def leave_edit_mode(context):
    if context.mode != "OBJECT" and context.active_object is not None:
        bpy.ops.object.mode_set(mode="OBJECT")


class STITCHER_OT_detect_boundaries(bpy.types.Operator):
    """Find the outlines and corners of the selected pattern pieces"""

    bl_idname = "stitcher.detect_boundaries"
    bl_label = "Find Edges"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(target_meshes(context))

    def execute(self, context):
        leave_edit_mode(context)
        count = detection.detect_boundaries(context, target_meshes(context))
        if not count:
            self.report({"WARNING"}, "No open edges found. Sewing needs unjoined pattern pieces")
            return {"CANCELLED"}
        segments = len(context.scene.stitcher.seam_segments)
        self.report({"INFO"}, f"Found {count} outlines and {segments} segments")
        return {"FINISHED"}


class STITCHER_OT_clear_boundaries(bpy.types.Operator):
    """Forget the seams of the selected garments, or of all if none is selected. The mesh is not changed"""

    bl_idname = "stitcher.clear_boundaries"
    bl_label = "Clear"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        chosen = selected_garments(context)
        if chosen:
            properties.clear_objects(context.scene, [o.name for o in chosen])
        else:
            properties.clear_all(context.scene)
        return {"FINISHED"}


class STITCHER_OT_auto_detect_seam_points(bpy.types.Operator):
    """Replace the segment points with one at every corner"""

    bl_idname = "stitcher.auto_detect_seam_points"
    bl_label = "Find Corners"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene.stitcher.has_detection_data

    def execute(self, context):
        leave_edit_mode(context)
        detection.find_corners(context, selected_garments(context) or None)
        props = context.scene.stitcher
        self.report({"INFO"}, f"{len(props.seam_points)} points, {len(props.seam_segments)} segments")
        return {"FINISHED"}


def toggle_point(props, object_name, loop_id, position):
    """Add a segment point there, or remove the one already there."""
    ref = find_loop(props, object_name, loop_id).vertices[position]
    for i, point in enumerate(props.seam_points):
        if point.object_name == object_name and point.uid == ref.uid:
            props.seam_points.remove(i)
            return False
    detection.add_point(props, object_name, loop_id, ref)
    return True


class STITCHER_OT_click_place_seam_point(ViewportTool, bpy.types.Operator):
    """Click an outline to add a segment point, or a point to remove it"""

    bl_idname = "stitcher.click_place_seam_point"
    bl_label = "Edit Segment Points"
    bl_options = {"REGISTER", "UNDO"}

    def hint(self, context):
        return "Click an outline to add a point, or a point to remove it"

    def on_move(self, context, view, event):
        hit = self.vertex(view)
        props = context.scene.stitcher
        sew_indicators.live["points"][:] = (
            [tuple(find_loop(props, *hit[:2]).vertices[hit[2]].world_co)] if hit else []
        )

    def vertex(self, view):
        """(object, outline, vertex position) nearest the mouse."""
        hit = self.picker.place(view)
        if hit is None:
            return None
        o, position = hit
        return (*o.key, round(position) % o.count)

    def on_click(self, context, view, event):
        hit = self.vertex(view)
        if hit is not None:
            toggle_point(context.scene.stitcher, *hit)
            detection.rebuild_segments(context.scene)
            self.changed = True
        return "KEEP"

    def on_key(self, context, event):
        return "FINISH" if event.type in {"RET", "NUMPAD_ENTER"} else None


class STITCHER_OT_add_seam_point(bpy.types.Operator):
    """Add segment points at the outline vertices selected in Edit Mode"""

    bl_idname = "stitcher.add_seam_point"
    bl_label = "Add Segment Points"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and context.scene.stitcher.has_detection_data

    def execute(self, context):
        props = context.scene.stitcher
        obj = context.active_object
        bpy.ops.object.mode_set(mode="OBJECT")
        uids = identity.read_uids(obj)
        chosen = set()
        if uids is not None:
            chosen = {int(uids[v.index]) for v in obj.data.vertices if v.select}
        existing = {p.uid for p in props.seam_points if p.object_name == obj.name}
        added = 0
        for bounds in props.object_boundaries:
            if bounds.object_name != obj.name:
                continue
            for loop in bounds.loops:
                for ref in loop.vertices:
                    if ref.uid in chosen and ref.uid not in existing:
                        detection.add_point(props, obj.name, loop.loop_id, ref)
                        added += 1
        if added:
            detection.rebuild_segments(context.scene)
        bpy.ops.object.mode_set(mode="EDIT")
        if not added:
            self.report({"WARNING"}, "Select vertices on an open edge first")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added {added} segment points")
        return {"FINISHED"}


def select_vertices(context, object_name, indices, closed=False):
    obj = bpy.data.objects.get(object_name)
    if obj is None:
        return False
    leave_edit_mode(context)
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    context.tool_settings.mesh_select_mode = (False, True, False)
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    wanted = set(zip(indices, indices[1:]))
    if closed:
        wanted.add((indices[-1], indices[0]))
    wanted |= {(b, a) for a, b in wanted}
    mesh = obj.data
    for edge in mesh.edges:
        if tuple(edge.vertices) in wanted:
            edge.select = True
            for v in edge.vertices:
                mesh.vertices[v].select = True
    bpy.ops.object.mode_set(mode="EDIT")
    return True


class STITCHER_OT_select_seam(bpy.types.Operator):
    """Select this segment in Edit Mode"""

    bl_idname = "stitcher.select_seam"
    bl_label = "Select Segment"
    bl_options = {"REGISTER", "UNDO"}

    segment_id: IntProperty()

    def execute(self, context):
        seg = properties.resolve_segment_ref(context.scene.stitcher, self.segment_id)
        if seg is None or not select_vertices(
            context, seg.object_name, [v.vertex_index for v in seg.vertices]
        ):
            return {"CANCELLED"}
        return {"FINISHED"}


class STITCHER_OT_select_boundary_loop(bpy.types.Operator):
    """Select this outline in Edit Mode"""

    bl_idname = "stitcher.select_boundary_loop"
    bl_label = "Select Outline"
    bl_options = {"REGISTER", "UNDO"}

    object_name: StringProperty()
    loop_index: IntProperty()

    def execute(self, context):
        loop = find_loop(context.scene.stitcher, self.object_name, self.loop_index)
        if loop is None or not select_vertices(
            context, self.object_name, [v.vertex_index for v in loop.vertices], loop.is_closed
        ):
            return {"CANCELLED"}
        return {"FINISHED"}


classes = (
    STITCHER_OT_detect_boundaries,
    STITCHER_OT_clear_boundaries,
    STITCHER_OT_auto_detect_seam_points,
    STITCHER_OT_click_place_seam_point,
    STITCHER_OT_add_seam_point,
    STITCHER_OT_select_seam,
    STITCHER_OT_select_boundary_loop,
)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
