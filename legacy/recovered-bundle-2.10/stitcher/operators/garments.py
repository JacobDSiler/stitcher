"""
Garment groups for imported MD projects.

A project can hold several garments (shirt + trousers, duplicate copies at
different resolutions...). MD's file does not say which pattern belongs to
which, so Stitcher guesses from the seams on import and lets the user fix it:

  md_garment  (face int)  garment index per pattern
  md_weld     (point int) seam-weld id (never crosses garments)

Both live on the mesh, so they survive splitting the mesh in edit mode.
"""

import bmesh
import bpy
from bpy.props import IntProperty

from ..reg import safe_register_classes, safe_unregister_classes
from . import retopo_prep


def _has_md(context):
    ob = context.active_object
    return ob is not None and ob.type == "MESH" and "md_pattern" in ob.data.attributes


def garment_summary(obj):
    """{garment index: [pattern ids]} from the stored face attributes."""
    import numpy as np
    me = obj.data
    pat = me.attributes.get("md_pattern")
    gar = me.attributes.get("md_garment")
    if pat is None or me.is_editmode:
        return {}
    nf = len(me.polygons)
    p = np.empty(nf, np.int32)
    pat.data.foreach_get("value", p)
    g = np.zeros(nf, np.int32)
    if gar is not None:
        gar.data.foreach_get("value", g)
    out = {}
    for gi in np.unique(g):
        out[int(gi)] = np.unique(p[g == gi]).tolist()
    return out


class STITCHER_OT_garment_detect(bpy.types.Operator):
    """Re-detect which patterns belong to which garment from the MD seams"""

    bl_idname = "stitcher.garment_detect"
    bl_label = "Detect Garments"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _has_md(context)

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        project = retopo_prep._project_for(context)
        if not project:
            self.report({"ERROR"}, "No MD project linked (set it in the Stitcher panel).")
            return {"CANCELLED"}
        rep = retopo_prep.tag_garment(obj, project)
        obj["md_weak_links"] = [int(v) for t in rep["weak"] for v in t]
        self.report({"INFO"}, f"{rep['garments']} garment(s) found")
        return {"FINISHED"}


class STITCHER_OT_garment_assign(bpy.types.Operator):
    """Put the patterns of the selected faces into a garment (edit mode)"""

    bl_idname = "stitcher.garment_assign"
    bl_label = "Assign Selected Patterns to Garment"
    bl_options = {"REGISTER", "UNDO"}

    garment: IntProperty(
        name="Garment", default=1, min=1, max=99,
        description="Garment number (an unused number creates a new garment)")

    @classmethod
    def poll(cls, context):
        return _has_md(context) and context.mode == "EDIT_MESH"

    def invoke(self, context, event):
        used = garment_summary_edit(context.active_object)
        self.garment = (max(used) + 2) if used else 1
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        pl = bm.faces.layers.int.get("md_pattern")
        gl = bm.faces.layers.int.get("md_garment")
        if pl is None:
            self.report({"ERROR"}, "Mesh has no pattern data.")
            return {"CANCELLED"}
        if gl is None:
            gl = bm.faces.layers.int.new("md_garment")
        pats = {f[pl] for f in bm.faces if f.select}
        if not pats:
            self.report({"WARNING"}, "Select some faces first.")
            return {"CANCELLED"}
        for f in bm.faces:
            if f[pl] in pats:
                f[gl] = self.garment - 1
        bmesh.update_edit_mesh(obj.data)
        # seam welds must not cross the new boundary: re-split on next retopo
        self.report({"INFO"}, f"{len(pats)} pattern(s) assigned to garment {self.garment}")
        return {"FINISHED"}


def garment_summary_edit(obj):
    bm = bmesh.from_edit_mesh(obj.data)
    gl = bm.faces.layers.int.get("md_garment")
    if gl is None:
        return set()
    return {f[gl] for f in bm.faces}


class STITCHER_OT_garment_select(bpy.types.Operator):
    """Select every face of one garment"""

    bl_idname = "stitcher.garment_select"
    bl_label = "Select Garment"
    bl_options = {"REGISTER", "UNDO"}

    garment: IntProperty(name="Garment", default=1, min=1, max=99)

    @classmethod
    def poll(cls, context):
        return _has_md(context)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.active_object
        was_edit = obj.mode == "EDIT"
        if was_edit:
            bpy.ops.object.mode_set(mode="OBJECT")
        me = obj.data
        gar = me.attributes.get("md_garment")
        for i, p in enumerate(me.polygons):
            p.select = bool(gar is not None and gar.data[i].value == self.garment - 1)
        if was_edit:
            bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class STITCHER_OT_garment_split(bpy.types.Operator):
    """Split the mesh into one object per garment (keeps all pattern data)"""

    bl_idname = "stitcher.garment_split"
    bl_label = "Split Garments into Objects"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _has_md(context) and context.mode == "OBJECT"

    def execute(self, context):
        obj = context.active_object
        groups = garment_summary(obj)
        if len(groups) < 2:
            self.report({"INFO"}, "Only one garment — nothing to split.")
            return {"CANCELLED"}
        made = []
        for g, pats in groups.items():
            me = obj.data.copy()
            nob = bpy.data.objects.new(f"{obj.name}_G{g + 1}", me)
            for c in obj.users_collection:
                c.objects.link(nob)
            nob.matrix_world = obj.matrix_world
            for k in obj.keys():
                try:
                    nob[k] = obj[k]
                except Exception:
                    pass
            bm = bmesh.new()
            bm.from_mesh(me)
            gl = bm.faces.layers.int.get("md_garment")
            kill = [f for f in bm.faces if f[gl] != g]
            bmesh.ops.delete(bm, geom=kill, context="FACES")
            loose = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            bm.to_mesh(me)
            bm.free()
            made.append(nob)
        obj.hide_set(True)
        for o in context.selected_objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        context.view_layer.objects.active = made[0]
        self.report({"INFO"}, f"Split into {len(made)} garment objects")
        return {"FINISHED"}


classes = (STITCHER_OT_garment_detect, STITCHER_OT_garment_assign,
           STITCHER_OT_garment_select, STITCHER_OT_garment_split)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
