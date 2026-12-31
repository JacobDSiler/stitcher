"""Finding one's way: what comes next, the user guide, and the way back to the quads."""

import os
import webbrowser
from pathlib import Path

import bpy

from .. import jobs
from ..reg import safe_register_classes, safe_unregister_classes

GUIDE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "guide", "index.html")


def has_look(obj):
    return any(m is not None for m in obj.data.materials)


def next_step(context):
    """(lines, icon) that tell what to do next with the active object."""
    from . import flip_sides

    if jobs.running:
        return ["Working. Esc stops it"], "SORTTIME"
    obj = context.active_object
    if obj is not None and "stitcher_garment" in obj and obj.parent is not None:
        obj = obj.parent  # a button
    if obj is not None and "stitcher_finished" in obj:
        if has_look(obj):
            return ["Done: File > Export"], "CHECKMARK"
        return ["Next: Bake and Texture"], "FORWARD"
    if obj is None or obj.type != "MESH" or "md_pattern" not in obj.data.attributes:
        garment = flip_sides._meant(context)
        if garment is None:
            return ["Start: pick an MD file,", "or draw your own patterns"], "FORWARD"
        return ["Click a garment to go on"], "FORWARD"
    if "stitcher_source" in obj:
        if has_look(obj):
            return ["Next: Make Game-Ready", "for the final mesh"], "FORWARD"
        return ["Next: Make Game-Ready", "(white until baked)"], "FORWARD"
    if "stitcher_drawn" in obj and "stitcher_settled" not in obj:
        if not obj.get("stitcher_placed"):
            return ["Next: point at the body to", "place each piece (A)"], "FORWARD"
        if not len(context.scene.sew_pairs):
            return ["Next: Auto Sew, or sew", "the edges yourself (N)"], "FORWARD"
        if any(not p.is_sewn for p in context.scene.sew_pairs):
            return ["Next: Simulate, then", "Sew Garment"], "FORWARD"
    if any(not p.is_sewn for p in context.scene.sew_pairs):
        return ["Next: Sew Garment"], "FORWARD"
    return ["Next: Retopo"], "FORWARD"


class STITCHER_OT_guide(bpy.types.Operator):
    """Open the Stitcher guide in the browser. It is on this computer, so it works offline"""

    bl_idname = "stitcher.guide"
    bl_label = "Stitcher Guide"

    def execute(self, _context):
        if not os.path.isfile(GUIDE):
            self.report({"ERROR"}, "The guide is missing from this copy of Stitcher")
            return {"CANCELLED"}
        webbrowser.open(Path(GUIDE).as_uri())
        return {"FINISHED"}


class STITCHER_OT_back_to_quads(bpy.types.Operator):
    """Hide the final mesh and show the retopo it was made of, to change the finish or bake again"""

    bl_idname = "stitcher.back_to_quads"
    bl_label = "Back to the Quads"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return context.mode == "OBJECT" and obj is not None and "stitcher_finished" in obj

    def execute(self, context):
        final = context.active_object
        quads = context.view_layer.objects.get(final["stitcher_finished"])
        if quads is None:
            self.report({"WARNING"}, "The quads of this mesh are no longer in the scene")
            return {"CANCELLED"}
        final.hide_set(True)
        final.hide_render = True
        quads.hide_set(False)
        quads.hide_viewport = quads.hide_render = False
        for o in context.selected_objects:
            o.select_set(False)
        quads.select_set(True)
        context.view_layer.objects.active = quads
        return {"FINISHED"}


classes = (STITCHER_OT_guide, STITCHER_OT_back_to_quads)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
