"""A Stitcher entry in the 3D View toolbar.

While it is picked, MD's own keys start the sewing tools. Blender uses those
keys for other things, so they are left alone the rest of the time.
"""

import bpy

from .operators.modal_tool import TOOL_KEYS


class STITCHER_TL_sewing(bpy.types.WorkSpaceTool):
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_idname = "stitcher.sewing_tool"
    bl_label = "Stitcher"
    bl_description = "B: Edit Sewing\nN: Segment Sewing\nM: Free Sewing"
    bl_icon = "ops.gpencil.draw.line"
    bl_widget = None
    bl_keymap = (
        *((f"stitcher.{name}", {"type": key, "value": "PRESS"}, None) for key, name in TOOL_KEYS.items()),
        ("stitcher.pattern_pick", {"type": "LEFTMOUSE", "value": "PRESS"}, None),
        ("stitcher.pattern_pick", {"type": "LEFTMOUSE", "value": "PRESS", "shift": True},
         {"properties": [("extend", True)]}),
        ("view3d.select", {"type": "LEFTMOUSE", "value": "PRESS"}, {"properties": [("deselect_all", True)]}),
    )

    def draw_settings(context, layout, tool):
        layout.operator("stitcher.edit_sewing", text="Edit (B)")
        layout.operator("stitcher.sew_segments", text="Segment (N)")
        layout.operator("stitcher.free_sewing", text="Free (M)")


def register():
    try:
        bpy.utils.register_tool(STITCHER_TL_sewing, separator=True)
    except ValueError:  # still there from an earlier enable
        unregister()
        bpy.utils.register_tool(STITCHER_TL_sewing, separator=True)


def unregister():
    try:
        bpy.utils.unregister_tool(STITCHER_TL_sewing)
    except Exception:
        pass
