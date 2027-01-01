"""The 2D pattern window: open it, and pick, move and turn patterns on it."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty

from .. import drawing, flat
from ..picking import view_under_mouse
from ..reg import safe_register_classes, safe_unregister_classes
from . import flip_sides, mirror_patterns
from .modal_tool import TOOL_KEYS, ViewportTool


def _on_sheet(context):
    return flat.is_window(context.area) and context.mode == "OBJECT"


def pattern_tool():
    """Edit Pattern is running: clicks are its own."""
    from ..drawing import pattern_window as sheet

    return bool(sheet.tool)


def _under(view):
    """(garment, pattern) under the mouse on the sheet, or None."""
    x, y = view.region.view2d.region_to_view(*view.mouse)
    for g in reversed(list(flat.sheet().values())):
        p = g.at((x, y))
        if p is not None:
            return g, p
    return None


def _choose(context, name, pattern, extend):
    key = (name, pattern)
    if extend:
        flat.selected.symmetric_difference_update({key})
    elif key not in flat.selected:
        flat.selected.clear()
        flat.selected.add(key)
    obj = context.scene.objects.get(name)
    if obj is not None and context.view_layer.objects.active is not obj and context.mode == "OBJECT":
        if not extend:
            for o in context.selected_objects:
                o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
    flat.touch()


class STITCHER_OT_pattern_window(bpy.types.Operator):
    """Show the flat patterns beside the 3D view, as Marvelous Designer does. Press again to close"""

    bl_idname = "stitcher.pattern_window"
    bl_label = "2D Pattern Window"

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type in {"VIEW_3D", "IMAGE_EDITOR"}

    def execute(self, context):
        screen = context.window.screen
        for area in screen.areas:
            if flat.is_window(area):
                with context.temp_override(area=area, region=area.regions[-1]):
                    bpy.ops.screen.area_close()
                return {"FINISHED"}
        context.scene.stitcher.show_patterns = True
        view = context.area
        before = {a.as_pointer() for a in screen.areas}
        region = next(r for r in view.regions if r.type == "WINDOW")
        with context.temp_override(area=view, region=region):
            # Past the middle, the new area is the one on the right. The 3D view then stays
            # the area it was, and its sidebar keeps the tab that was open
            bpy.ops.screen.area_split(direction="VERTICAL", factor=0.501)
        new = next((a for a in screen.areas if a.as_pointer() not in before), None)
        if new is None:
            self.report({"WARNING"}, "There is no room to split this view")
            return {"CANCELLED"}
        sheet = new  # 3D on the left and 2D on the right, as in MD
        sheet.ui_type = "UV"
        sheet.spaces.active.show_region_ui = False
        window = context.window

        def fit():
            for area in window.screen.areas:
                if flat.is_window(area):
                    _frame(window, area)
            return None

        bpy.app.timers.register(fit, first_interval=0.15)
        return {"FINISHED"}


def _frame(window, area):
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.image.view_all(fit_view=True)
    area.tag_redraw()


class STITCHER_OT_pattern_frame(bpy.types.Operator):
    """Show the whole pattern sheet"""

    bl_idname = "stitcher.pattern_frame"
    bl_label = "Show All Patterns"

    @classmethod
    def poll(cls, context):
        return _on_sheet(context)

    def execute(self, context):
        _frame(context.window, context.area)
        return {"FINISHED"}


class STITCHER_OT_pattern_pick(bpy.types.Operator):
    """Pick a pattern by clicking the garment. Shift picks several"""

    bl_idname = "stitcher.pattern_pick"
    bl_label = "Pick Pattern"
    bl_options = {"INTERNAL"}

    extend: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and context.region_data is not None
                and ViewportTool.running is None and not pattern_tool() and any(
                    "md_layout_scale" in o for o in context.visible_objects if o.type == "MESH"))

    def invoke(self, context, event):
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

        spot = event.mouse_region_x, event.mouse_region_y
        start = region_2d_to_origin_3d(context.region, context.region_data, spot)
        aim = region_2d_to_vector_3d(context.region, context.region_data, spot)
        hit, _at, _normal, face, obj, _matrix = context.scene.ray_cast(
            context.evaluated_depsgraph_get(), start, aim)
        if hit and "stitcher_source" in obj:
            return self.on_retopo(context, obj, face)
        garment = flat.sheet().get(obj.name) if hit else None
        if garment is not None and any(m.show_viewport for m in obj.modifiers):
            pattern = self.beneath(context, obj, face)
            if pattern is not None:
                _choose(context, obj.name, pattern, self.extend)
            return {"FINISHED"} if self.extend else {"PASS_THROUGH"}
        if garment is None or face >= len(obj.data.polygons):
            if flat.selected and not self.extend:
                flat.selected.clear()
                flat.touch()
            return {"PASS_THROUGH"}
        obj = context.scene.objects[obj.name]
        corner = obj.data.polygons[face].loop_start
        at = np.nonzero((garment.tri_corner == corner).any(1))[0]
        if len(at):
            _choose(context, obj.name, int(garment.tri_owner[at[0]]), self.extend)
        if self.extend:  # Blender would now deselect the garment
            obj.select_set(True)
            return {"FINISHED"}
        return {"PASS_THROUGH"}  # Blender's own selection still happens


    @staticmethod
    def beneath(context, obj, face):
        """The pattern of a face as one sees it: a finish has faces of its own."""
        me = obj.evaluated_get(context.evaluated_depsgraph_get()).data
        return int(me.attributes["md_pattern"].data[face].value) \
            if "md_pattern" in me.attributes and face < len(me.polygons) else None

    def on_retopo(self, context, obj, face):
        pattern = self.beneath(context, obj, face)
        if pattern is not None:
            key = obj.name, pattern
            if self.extend:
                flat.selected.symmetric_difference_update({key})
            else:
                flat.selected.clear()
                flat.selected.add(key)
            flat.touch()
            if self.extend:
                return {"FINISHED"}
        return {"PASS_THROUGH"}


class STITCHER_OT_pattern_menu(bpy.types.Operator):
    """What one can do with the pattern under the mouse"""

    bl_idname = "stitcher.pattern_menu"
    bl_label = "Pattern Menu"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _on_sheet(context) and ViewportTool.running is None and not pattern_tool()

    def invoke(self, context, event):
        view = view_under_mouse(context, event)
        found = _under(view) if view is not None and view.flat else None
        mirror_patterns.pointed.clear()
        if found is not None:
            _choose(context, found[0].name, found[1], False)
            mirror_patterns.point_at(*found, view.region.view2d.region_to_view(*view.mouse))
        bpy.ops.wm.call_menu(name="STITCHER_MT_pattern")
        return {"FINISHED"}


class PatternMover:
    """Shared by moving and turning the picked patterns."""

    bl_options = {"REGISTER", "UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return _on_sheet(context)

    def begin(self, context, event):
        self.garments = {n: g for n, g in flat.sheet().items() if any(n == name for name, _p in flat.selected)}
        self.before = {n: g.places.copy() for n, g in self.garments.items()}
        self.start = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        self.mouse = (event.mouse_region_x, event.mouse_region_y)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def chosen(self, name):
        return [p for n, p in flat.selected if n == name]

    def restore(self):
        for n, g in self.garments.items():
            g.places = self.before[n].copy()
        flat.touch()

    def keep(self, context):
        for n, g in self.garments.items():
            obj = context.scene.objects.get(n)
            if obj is not None:
                g.write_places(obj)
        flat.touch()


class STITCHER_OT_pattern_move(PatternMover, bpy.types.Operator):
    """Click a pattern to pick it, drag to move it. Shift picks several"""

    bl_idname = "stitcher.pattern_move"
    bl_label = "Select and Move Pattern"

    grab: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        self.moved = self.grab
        if not self.grab:
            view = view_under_mouse(context, event)
            found = _under(view) if view is not None and view.flat else None
            if found is None:
                if flat.selected and not event.shift:
                    flat.selected.clear()
                    flat.touch()
                return {"FINISHED"}
            _choose(context, found[0].name, found[1], event.shift)
        if not flat.selected:
            return {"CANCELLED"}
        return self.begin(context, event)

    def modal(self, context, event):
        if event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}  # a simulation may be running
        if event.type == "MOUSEMOVE":
            far = max(abs(event.mouse_region_x - self.mouse[0]), abs(event.mouse_region_y - self.mouse[1]))
            if self.moved or far > 4:  # a shaky click is still a click
                self.moved = True
                x, y = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
                step = np.array([x - self.start[0], y - self.start[1]])
                for n, g in self.garments.items():
                    g.places[self.chosen(n), :2] = self.before[n][self.chosen(n), :2] + step * g.unit
                flat.touch()
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.restore()
            return {"CANCELLED"}
        elif (event.type == "LEFTMOUSE" and event.value == ("PRESS" if self.grab else "RELEASE")) \
                or event.type in {"RET", "NUMPAD_ENTER"}:
            if self.moved:
                self.keep(context)
            return {"FINISHED"} if self.moved else {"CANCELLED"}
        return {"RUNNING_MODAL"}


class STITCHER_OT_pattern_turn(PatternMover, bpy.types.Operator):
    """Turn the picked patterns. Hold Ctrl for steps of 15 degrees"""

    bl_idname = "stitcher.pattern_turn"
    bl_label = "Turn Pattern"

    def invoke(self, context, event):
        if not flat.selected:
            return {"CANCELLED"}
        spots = np.array([g.matrices()[1][p] for n, g in flat.sheet().items() for p in range(g.count)
                          if (n, p) in flat.selected])
        self.pivot = spots.mean(0)
        self.angle, self.last = 0.0, None
        return self.begin(context, event)

    def modal(self, context, event):
        if event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}  # a simulation may be running
        if event.type == "MOUSEMOVE":
            x, y = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
            now = math.atan2(y - self.pivot[1], x - self.pivot[0])
            if self.last is not None:
                self.angle += (now - self.last + math.pi) % (2 * math.pi) - math.pi
            self.last = now
            step = math.radians(15)
            angle = round(self.angle / step) * step if event.ctrl else self.angle
            c, s = math.cos(angle), math.sin(angle)
            for n, g in self.garments.items():
                mine = self.chosen(n)
                g.places = self.before[n].copy()
                spots = g.matrices()[1][mine] - self.pivot
                turned = spots @ np.array([[c, s], [-s, c]]) - spots
                g.places[mine, :2] += turned * g.unit
                g.places[mine, 2] += angle
            flat.touch()
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.restore()
            return {"CANCELLED"}
        elif event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            self.keep(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class STITCHER_OT_pattern_reset(bpy.types.Operator):
    """Put the picked patterns, or all if none are picked, back where MD had them"""

    bl_idname = "stitcher.pattern_reset"
    bl_label = "Reset 2D Arrangement"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _on_sheet(context)

    def execute(self, context):
        for name, g in flat.sheet().items():
            mine = [p for n, p in flat.selected if n == name]
            if flat.selected and not mine:
                continue
            g.places[mine if flat.selected else slice(None)] = 0
            g.write_places(context.scene.objects[name])
        flat.touch()
        return {"FINISHED"}


class STITCHER_PT_sheet(bpy.types.Panel):
    """Sewing tools and pattern details, in the 2D window"""

    bl_label = "Stitcher"
    bl_idname = "STITCHER_PT_sheet"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.space_data.mode == "UV"

    def draw(self, context):
        layout = self.layout
        from . import draw_pattern

        layout.prop(context.scene.stitcher, "show_patterns")
        draw_pattern.draw_buttons(layout, context)
        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("stitcher.edit_pattern", text="Edit Pattern (Z)").mode = "POINTS"
        col.operator("stitcher.edit_pattern", text="Edit Curve (C)").mode = "CURVE"
        col.operator("stitcher.edit_pattern", text="Add Point (X)").mode = "ADD"
        layout.prop(context.scene.stitcher, "match_pieces")
        mirror_patterns.draw_buttons(layout, context)
        layout.prop(context.scene.stitcher_sim, "follow")
        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("stitcher.edit_sewing", text="Edit Sewing (B)")
        col.operator("stitcher.sew_segments", text="Segment Sewing (N)")
        col.operator("stitcher.free_sewing", text="Free Sewing (M)")
        row = layout.row(align=True)
        row.operator("stitcher.pattern_frame", text="Show All")
        row.operator("stitcher.pattern_reset", text="Reset")
        flip_sides.draw_buttons(layout, context)
        garments = flat.sheet()
        for name, p in sorted(flat.selected)[:6]:
            g = garments.get(name)
            if g is None:
                continue
            width, height = (g.high[p] - g.low[p]) * 100
            box = layout.box()
            box.label(text=g.names[p], icon="MOD_CLOTH")
            box.label(text=f"{width:.1f} x {height:.1f} cm")
            obj = context.scene.objects.get(name)
            at = np.nonzero(g.tri_owner == p)[0]
            if obj is not None and len(at) and len(obj.data.materials):
                face = obj.data.loop_triangles[int(at[0])].polygon_index if len(obj.data.loop_triangles) else 0
                slot = obj.data.polygons[face].material_index
                if slot < len(obj.data.materials) and obj.data.materials[slot]:
                    box.label(text=obj.data.materials[slot].name, icon="MATERIAL")


def _header(self, context):
    if context.mode == "OBJECT" and flat.is_window(context.area):
        row = self.layout.row(align=True)
        for text, mode in (("Pen", "PEN"), ("Rectangle", "RECTANGLE"), ("Ellipse", "ELLIPSE"), ("Dart", "DART"), ("Cut", "CUT")):
            row.operator("stitcher.draw_pattern", text=text).mode = mode
        row.operator("stitcher.place_pattern", text="Place")
        row = self.layout.row(align=True)
        row.operator("stitcher.edit_pattern", text="Pattern").mode = "POINTS"
        row.operator("stitcher.edit_pattern", text="Curve").mode = "CURVE"
        row.operator("stitcher.edit_pattern", text="Add Point").mode = "ADD"
        row = self.layout.row(align=True)
        row.operator("stitcher.edit_sewing", text="Sewing")
        row.operator("stitcher.sew_segments", text="Segment")
        row.operator("stitcher.free_sewing", text="Free")


classes = (
    STITCHER_OT_pattern_window, STITCHER_OT_pattern_frame, STITCHER_OT_pattern_pick,
    STITCHER_OT_pattern_move, STITCHER_OT_pattern_turn, STITCHER_OT_pattern_reset, STITCHER_OT_pattern_menu,
    STITCHER_PT_sheet,
)
_keys = []


def register():
    safe_register_classes(classes)
    bpy.types.IMAGE_HT_header.prepend(_header)
    config = bpy.context.window_manager.keyconfigs.addon
    if config is None:
        return
    # Only in Object Mode over the pattern sheet: each operator's poll says so,
    # and Blender passes the key on when it does not apply.
    keymap = config.keymaps.new(name="Image", space_type="IMAGE_EDITOR")

    def add(name, key, **options):
        properties = options.pop("properties", {})
        item = keymap.keymap_items.new(name, key, "PRESS", **options)
        for k, v in properties.items():
            setattr(item.properties, k, v)
        _keys.append((keymap, item))

    # In the 3D View a click picks a pattern with any of Blender's own tools. It is
    # passed on, so selecting objects and dragging work as ever
    in_3d = config.keymaps.new(name="3D View", space_type="VIEW_3D")
    for shift in (False, True):
        item = in_3d.keymap_items.new("stitcher.pattern_pick", "LEFTMOUSE", "PRESS", shift=shift)
        item.properties.extend = shift
        _keys.append((in_3d, item))

    add("stitcher.pattern_move", "LEFTMOUSE")
    add("stitcher.pattern_move", "LEFTMOUSE", shift=True)
    add("stitcher.pattern_menu", "RIGHTMOUSE")
    add("stitcher.pattern_move", "G", properties={"grab": True})
    add("stitcher.pattern_turn", "R")
    add("stitcher.pattern_frame", "HOME")
    add("stitcher.edit_pattern", "Z", properties={"mode": "POINTS"})
    add("stitcher.edit_pattern", "C", properties={"mode": "CURVE"})
    add("stitcher.edit_pattern", "X", properties={"mode": "ADD"})
    from .draw_pattern import MODES

    for key, mode in MODES.items():
        add("stitcher.draw_pattern", key, properties={"mode": mode})
    add("stitcher.place_pattern", "A")
    add("stitcher.delete_pattern", "DEL")
    add("stitcher.pattern_settings", "F2")
    add("stitcher.duplicate_pattern", "D", ctrl=True)
    for key, name in TOOL_KEYS.items():
        add(f"stitcher.{name}", key)


def unregister():
    while _keys:
        keymap, item = _keys.pop()
        try:
            keymap.keymap_items.remove(item)
        except (RuntimeError, ReferenceError):
            pass
    try:
        bpy.types.IMAGE_HT_header.remove(_header)
    except (AttributeError, ValueError):
        pass
    safe_unregister_classes(classes)
