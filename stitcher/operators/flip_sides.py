"""Turning patterns over, and saying so when one shows the wrong side of its cloth."""

import bpy
import numpy as np
from bpy.props import EnumProperty

from .. import drape, drawing, flat, identity, properties, sides
from ..reg import safe_register_classes, safe_unregister_classes


def sewn_together(scene, obj, pattern):
    """A number for each pattern; the same for those joined, or to be joined, by sewing."""
    me = obj.data
    group = list(range(int(pattern.max(initial=0)) + 1))

    def find(p):
        while group[p] != p:
            p = group[p]
        return p

    corner = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", corner)
    total = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", total)
    owner = np.repeat(pattern, total)
    pairs = np.unique(np.stack([corner, owner], 1), axis=0)  # points that two patterns share
    links = set(zip(*(pairs[at, 1].tolist() for at in (np.nonzero(pairs[1:, 0] == pairs[:-1, 0])[0],
                                                       np.nonzero(pairs[1:, 0] == pairs[:-1, 0])[0] + 1))))
    of = dict(pairs.tolist())
    index = None
    for pair in properties.pairs_of(scene, obj):
        index = index or identity.index_map(obj)
        found = []
        for ref in (*pair.group_a, *pair.group_b):
            segment = properties.resolve_segment_ref(scene.stitcher, ref.segment_id)
            if segment is not None and segment.object_name == obj.name and len(segment.vertices):
                middle = index.get(segment.vertices[len(segment.vertices) // 2].uid)
                if middle in of:
                    found.append(of[middle])
        links |= set(zip(found, found[1:]))
    for a, b in links:
        group[find(a)] = find(b)
    return np.array([find(p) for p in group])


def _objects(obj):
    return {o.name for o in sides.family(obj)}


def _meant(context):
    """A garment, its retopo, or None."""
    obj = context.active_object
    if obj is None or obj.type != "MESH" or "md_pattern" not in obj.data.attributes:
        obj = drape.meant(context)
    if obj is None or obj.type != "MESH" or "md_pattern" not in obj.data.attributes or "stitcher_finished" in obj:
        return None
    return obj


def picked(obj):
    """Patterns picked in the 2D window or the 3D view, on the garment or its retopo."""
    if not flat.selected:
        return set()
    names = _objects(obj)
    return {p for n, p in flat.selected if n in names} & set(sides.patterns_of(obj.data).tolist())


def redraw(objects):
    from . import add_finish

    flat.forget()
    flat.touch()
    drawing.tag_dirty()
    for o in objects:
        if add_finish.modifier_of(o) is not None:
            add_finish.refresh(o)


class STITCHER_OT_flip_patterns(bpy.types.Operator):
    """Turn patterns over: swap the right and the wrong side of the cloth. Sewing and shape stay as they are"""

    bl_idname = "stitcher.flip_patterns"
    bl_label = "Flip Fabric Side (Normals)"
    bl_options = {"REGISTER", "UNDO"}

    which: EnumProperty(
        name="Patterns", default="PICKED",
        items=[("PICKED", "Picked", "Only the picked patterns"),
               ("SEWN", "And What Is Sewn to Them", "The picked patterns and all that is sewn to them"),
               ("WRONG", "Showing the Wrong Side", "The patterns that now show their wrong side"),
               ("MD", "As in MD", "The patterns that an older Stitcher turned over when it read the MD file"),
               ("ALL", "All", "The whole garment")])

    @classmethod
    def description(cls, _context, properties):
        return {
            "PICKED": "Swap the right and the wrong side of the picked patterns. Sewing and shape stay as they are",
            "SEWN": "Swap the sides of the picked patterns and of everything that is sewn to them",
            "WRONG": "Turn over the patterns that now show their wrong side",
            "MD": "An older version of Stitcher turned some patterns over on import. Give them the sides they have in MD",
        }.get(properties.which, "Swap the right and the wrong side of the cloth")

    @classmethod
    def poll(cls, context):
        obj = _meant(context)
        return context.mode == "OBJECT" and obj is not None and not _objects(obj) & set(drape.running)

    def execute(self, context):
        obj = _meant(context)
        there = set(sides.patterns_of(obj.data).tolist())
        if self.which == "WRONG":
            source = sides.family(obj)[0]
            turned = set(sides.check(source))
        elif self.which == "MD":
            turned = set(sides.turned_by_import(obj))
        elif self.which == "ALL":
            turned = there
        else:
            turned = picked(obj)
            if not turned:
                self.report({"WARNING"}, "Click a pattern first, in the 3D view or the 2D window")
                return {"CANCELLED"}
            if self.which == "SEWN":
                group = sewn_together(context.scene, obj, sides.patterns_of(obj.data))
                wanted = {group[p] for p in turned}
                turned = {p for p in there if group[p] in wanted}
        turned &= there
        if not turned:
            drawing.redraw()
            self.report({"INFO"}, "Every pattern lies the right way out")
            return {"CANCELLED"}
        redraw(sides.flip(obj, sorted(turned)))
        left = sides.known(obj)
        text = f"{len(turned)} pattern{'s' * (len(turned) > 1)} turned over"
        if left:
            text += f". {len(left)} now show{'s' * (len(left) == 1)} the wrong side of the cloth"
        self.report({"WARNING"} if left else {"INFO"}, text)
        return {"FINISHED"}


class STITCHER_OT_check_sides(bpy.types.Operator):
    """Look for patterns that show the wrong side of their cloth. A game engine may not draw them at all"""

    bl_idname = "stitcher.check_sides"
    bl_label = "Check Sides"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _meant(context) is not None

    def execute(self, context):
        found = sides.check(sides.family(_meant(context))[0])
        drawing.redraw()
        if found:
            self.report({"WARNING"}, f"{len(found)} patterns show the wrong side of their cloth")
        else:
            self.report({"INFO"}, "Every pattern lies the right way out")
        return {"FINISHED"}


def names_of(obj, patterns):
    source = sides.family(obj)[0]
    names = list(source.get("md_pattern_names", []))
    return [names[p] if p < len(names) else f"Pattern {p + 1}" for p in patterns]


def draw_warning(layout, context):
    """Say so if a pattern shows its wrong side, with a button that puts it right."""
    obj = _meant(context)
    wrong = sides.known(obj)
    if not wrong:
        return
    box = layout.box()
    col = box.column(align=True)
    col.alert = True
    count = len(wrong)
    col.label(text=f"{count} wrong side out", icon="ERROR")
    col = box.column(align=True)
    names = names_of(obj, wrong)
    for name in names[:4]:
        col.label(text=name, icon="DOT")
    if count > 4:
        col.label(text=f"and {count - 4} more")
    source = sides.family(obj)[0]
    if "stitcher_sides" not in source and "md_flipped_patterns" in source:
        box.operator("stitcher.flip_patterns", text="Use the Sides from MD", icon="LOOP_BACK").which = "MD"
    box.operator("stitcher.flip_patterns", text="Turn Over", icon="ARROW_LEFTRIGHT").which = "WRONG"


def draw_buttons(layout, context):
    draw_warning(layout, context)
    row = layout.row(align=True)
    row.operator("stitcher.flip_patterns", text="Flip Fabric Side", icon="ARROW_LEFTRIGHT").which = "PICKED"
    row.operator("stitcher.check_sides", text="", icon="VIEWZOOM")
    row.prop(context.scene.stitcher, "show_sides", text="", icon="NORMALS_FACE")


def draw_menu(layout, context):
    """What one can do with the picked patterns."""
    obj = _meant(context)
    if obj is not None and picked(obj):
        layout.operator("stitcher.flip_patterns", icon="ARROW_LEFTRIGHT").which = "PICKED"
        layout.operator("stitcher.flip_patterns", text="Flip with All Sewn to It").which = "SEWN"
    if sides.known(obj):
        layout.operator("stitcher.flip_patterns", text="Turn Over All That Show Their Wrong Side").which = "WRONG"
    layout.prop(context.scene.stitcher, "show_sides")


class STITCHER_MT_pattern(bpy.types.Menu):
    """The right mouse button in the 2D window"""

    bl_idname = "STITCHER_MT_pattern"
    bl_label = "Pattern"

    def draw(self, context):
        from . import draw_pattern, mirror_patterns

        layout = self.layout
        if flat.selected:
            layout.operator_context = "EXEC_DEFAULT"
            mirror_patterns.draw_menu(layout, context)
            layout.separator()
        draw_pattern.draw_menu(layout, context)
        layout.separator()
        draw_menu(layout, context)
        layout.separator()
        layout.operator_context = "INVOKE_DEFAULT"
        for text, mode in (("Edit Pattern", "POINTS"), ("Edit Curve", "CURVE"), ("Add Point", "ADD")):
            layout.operator("stitcher.edit_pattern", text=text).mode = mode
        layout.separator()
        layout.operator("stitcher.pattern_reset")
        layout.operator("stitcher.pattern_frame")


def _in_3d(self, context):
    obj = context.active_object
    if context.mode == "OBJECT" and obj is not None and obj.type == "MESH" and _meant(context) is obj:
        draw_menu(self.layout, context)
        self.layout.separator()


classes = (STITCHER_OT_flip_patterns, STITCHER_OT_check_sides, STITCHER_MT_pattern)


def register():
    safe_register_classes(classes)
    bpy.types.VIEW3D_MT_object_context_menu.prepend(_in_3d)


def unregister():
    try:
        bpy.types.VIEW3D_MT_object_context_menu.remove(_in_3d)
    except (AttributeError, ValueError):
        pass
    safe_unregister_classes(classes)
