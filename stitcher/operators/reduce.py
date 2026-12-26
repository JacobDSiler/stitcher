"""Polycount reduction for retopo'd garments (native code, no third-party reuse)."""

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
from ..reg import safe_register_classes, safe_unregister_classes

PRESETS = [
    ("OFF", "Keep Density", "No reduction"),
    ("HALF", "Light (50%)", "Roughly half the faces"),
    ("QUARTER", "Medium (25%)", "A quarter of the faces"),
    ("TENTH", "Aggressive (10%)", "A tenth of the faces, for mobile / background characters"),
]
PRESET_RATIO = {"OFF": 1.0, "HALF": 0.5, "QUARTER": 0.25, "TENTH": 0.10}


def _border_group(ob, name="stitcher_keep"):
    """Vertex group (weight 1) on the garment's open borders and UV island
    borders, so collapsing leaves hems, seams and texture cuts intact."""
    me = ob.data
    vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
    bm = bmesh.new()
    bm.from_mesh(me)
    uv = bm.loops.layers.uv.active
    keep = set()
    for e in bm.edges:
        if e.is_boundary:
            keep.update(v.index for v in e.verts)
            continue
        if uv is not None and len(e.link_loops) >= 2:
            # a UV cut: the two faces disagree about the edge's UV positions
            l0, l1 = e.link_loops[0], e.link_loops[1]
            a0 = l0[uv].uv
            b0 = l0.link_loop_next[uv].uv
            if l1.vert == l0.vert:
                a1, b1 = l1[uv].uv, l1.link_loop_next[uv].uv
            else:
                a1, b1 = l1.link_loop_next[uv].uv, l1[uv].uv
            if (a0 - a1).length > 1e-5 or (b0 - b1).length > 1e-5:
                keep.update(v.index for v in e.verts)
    bm.free()
    vg.add(list(keep), 1.0, "REPLACE")
    return vg


def reduce_object(ob, ratio, keep_borders=True, planar=True):
    """Reduce *ob* in place to about *ratio* of its faces. Returns (before, after)."""
    before = len(ob.data.polygons)
    if ratio >= 0.999 or before < 8:
        return before, before
    ctx = bpy.context
    if planar:
        m = ob.modifiers.new("st_planar", "DECIMATE")
        m.decimate_type = "DISSOLVE"
        m.angle_limit = 0.0087  # 0.5 degrees: only genuinely flat areas
        m.delimit = {"UV", "SEAM"}
        _apply(ob, m)
    now = len(ob.data.polygons)
    want = max(8, int(before * ratio))
    if now > want:
        grp = _border_group(ob) if keep_borders else None
        m = ob.modifiers.new("st_collapse", "DECIMATE")
        m.decimate_type = "COLLAPSE"
        m.ratio = max(0.01, min(1.0, want / now))
        m.use_collapse_triangulate = False
        if grp is not None:
            m.vertex_group = grp.name
            m.invert_vertex_group = True       # grouped verts are protected
            m.vertex_group_factor = 1.0
        _apply(ob, m)
        if grp is not None and ob.vertex_groups.get(grp.name):
            ob.vertex_groups.remove(ob.vertex_groups[grp.name])
    return before, len(ob.data.polygons)


def _apply(ob, mod):
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def _targets(context):
    return [o for o in context.selected_objects
            if o.type == "MESH" and "stitcher_source" in o]


class STITCHER_OT_reduce_poly(bpy.types.Operator):
    """Reduce the polygon count of the retopo'd garment while keeping its
    borders, seams and UV cuts. Do this before baking"""

    bl_idname = "stitcher.reduce_poly"
    bl_label = "Reduce Polycount"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(name="Target", items=PRESETS + [("CUSTOM", "Custom", "Pick a ratio")],
                         default="QUARTER")
    ratio: FloatProperty(name="Ratio", default=0.25, min=0.01, max=1.0,
                         description="Fraction of the faces to keep")
    keep_borders: BoolProperty(name="Protect Borders & Seams", default=True)
    planar: BoolProperty(name="Dissolve Flat Areas First", default=True,
                         description="Merge perfectly flat faces before collapsing, which keeps shapes cleaner")

    @classmethod
    def poll(cls, context):
        return bool(_targets(context))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context):
        c = self.layout.column()
        c.prop(self, "preset")
        if self.preset == "CUSTOM":
            c.prop(self, "ratio")
        c.prop(self, "keep_borders")
        c.prop(self, "planar")

    def execute(self, context):
        ratio = self.ratio if self.preset == "CUSTOM" else PRESET_RATIO[self.preset]
        was = context.object.mode if context.object else "OBJECT"
        if was != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        tot0 = tot1 = 0
        for ob in _targets(context):
            a, b = reduce_object(ob, ratio, self.keep_borders, self.planar)
            tot0 += a
            tot1 += b
        self.report({"INFO"}, f"Reduced {tot0:,} -> {tot1:,} faces")
        return {"FINISHED"}


def register():
    safe_register_classes((STITCHER_OT_reduce_poly,))


def unregister():
    safe_unregister_classes((STITCHER_OT_reduce_poly,))
