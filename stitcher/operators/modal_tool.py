"""Shared behaviour of the click-in-the-viewport tools."""

import bpy

from .. import detection, drawing, flat, properties
from ..drawing import sew_indicators
from ..picking import Picker, segment_points, view_under_mouse

# MD's own keys. They work while one of our tools is running, and while the
# Stitcher tool is picked in the toolbar.
TOOL_KEYS = {"B": "edit_sewing", "N": "sew_segments", "M": "free_sewing"}

NUMBER_KEYS = {
    **{name: str(i) for i, name in enumerate(
        ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"))},
    **{f"NUMPAD_{i}": str(i) for i in range(10)},
    "PERIOD": ".", "NUMPAD_PERIOD": ".", "COMMA": ".",
}


def has_target(context):
    if len(context.scene.stitcher.object_boundaries):
        return True
    return any(o.type == "MESH" for o in context.selected_objects)


def seams_now(scene):
    """What a tool may be holding on to: every segment and every sewing."""
    return (
        tuple(s.segment_id for s in scene.stitcher.seam_segments),
        tuple((p.is_sewn, *(tuple(r.segment_id for r in g) for g in (p.group_a, p.group_b)))
              for p in scene.sew_pairs),
    )


class ViewportTool:
    """Mix-in: subclasses fill in the ``on_`` methods they need.

    ``on_click`` and ``on_key`` return "FINISH" to end the tool; ``on_key``
    returns None for keys it does not use. Navigation, menus and panels keep
    working while a tool runs, so seams can be cleared, made or undone from
    outside at any time: the tool then starts afresh, or ends.
    """

    running = None  # the tool started last; an older one gives way to it

    def hint(self, context):
        return ""

    def on_start(self, context):
        pass

    def has_work(self, context):
        """Is there still something for this tool to work on?"""
        return len(context.scene.stitcher.object_boundaries) > 0

    def on_move(self, context, view, event):
        pass

    def on_click(self, context, view, event):
        pass

    def on_release(self, context, view, event):
        return None

    def on_key(self, context, event):
        return None

    def on_shift_released(self, context):
        pass

    def on_escape(self, context):
        """Return True if there was something to cancel."""
        return False

    @classmethod
    def poll(cls, context):
        if has_target(context):
            return True
        cls.poll_message_set("Select a garment first")
        return False

    def invoke(self, context, event):
        if context.area is None or (context.area.type != "VIEW_3D" and not flat.is_window(context.area)):
            self.report({"WARNING"}, "Start this tool from the 3D View or the 2D pattern window")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        self.changed = False
        # Pieces selected for the first time join in; the rest keep their seams.
        properties.follow_renames(context.scene)
        known = properties.tracked_names(context.scene.stitcher)
        new = [o for o in context.selected_objects if o.type == "MESH" and o.name not in known]
        if new and detection.detect_boundaries(context, new):
            self.changed = True
        if not len(context.scene.stitcher.object_boundaries):
            self.report({"WARNING"}, "No open edges to sew on the selected objects")
            return {"CANCELLED"}
        self.picker = Picker(context.scene)
        self.view = None
        sew_indicators.clear_live()
        self.on_start(context)
        self.seams = seams_now(context.scene)
        self.token = ViewportTool.running = object()
        context.window_manager.modal_handler_add(self)
        self._show_hint(context)
        return {"RUNNING_MODAL"}

    def _show_hint(self, context):
        drawing.set_status(
            context,
            f"{self.bl_label}:  {self.hint(context)}   |   B / N / M: Edit / Segment / Free Sewing   |   Esc: Exit"
        )
        drawing.redraw()

    def _stop(self, context):
        if ViewportTool.running is self.token:
            ViewportTool.running = None
        sew_indicators.clear_live()
        drawing.set_status(context, None)
        drawing.redraw()
        return {"FINISHED"} if self.changed else {"CANCELLED"}

    def cancel(self, context):
        self._stop(context)

    def show_label(self, view, text, warn=False):
        sew_indicators.live["label"][:] = [(text, warn, *view[2], view[0].as_pointer())]

    def _switch(self, context, name):
        operator = getattr(bpy.ops.stitcher, name)
        if not operator.poll():
            self.report({"INFO"}, "There is no sewing to edit yet")
            return {"RUNNING_MODAL"}
        result = self._stop(context)
        operator("INVOKE_DEFAULT")
        return result

    def modal(self, context, event):
        if ViewportTool.running is not self.token:  # another tool has taken over
            return {"FINISHED", "PASS_THROUGH"} if self.changed else {"CANCELLED", "PASS_THROUGH"}
        if context.window is None:
            return self._stop(context)
        if seams_now(context.scene) != self.seams:  # changed by a button, a script or undo
            if not self.has_work(context):
                return self._stop(context) | {"PASS_THROUGH"}
            self.picker = Picker(context.scene)
            sew_indicators.clear_live()
            self.on_start(context)
            self.seams = seams_now(context.scene)
        result = self._handle(context, event)
        self.seams = seams_now(context.scene)
        return result

    def _handle(self, context, event):
        if event.type in {"LEFT_SHIFT", "RIGHT_SHIFT"} and event.value == "RELEASE":
            self.on_shift_released(context)
            self._show_hint(context)
            return {"RUNNING_MODAL"}
        if event.type == "ESC" and event.value == "PRESS":
            if self.on_escape(context):
                self._show_hint(context)
                return {"RUNNING_MODAL"}
            return self._stop(context)
        view = view_under_mouse(context, event)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.on_release(context, view, event) is None:
                return {"PASS_THROUGH"}
            self._show_hint(context)
            return {"RUNNING_MODAL"}
        if view is None:
            sew_indicators.live["label"].clear()
            return {"PASS_THROUGH"}
        self.view = view
        if event.type == "MOUSEMOVE":
            self.on_move(context, view, event)
            self._show_hint(context)
            return {"PASS_THROUGH"}
        if event.value != "PRESS":
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE":
            if event.alt:
                return {"PASS_THROUGH"}
            outcome = self.on_click(context, view, event)
        elif event.type == "Z" and event.ctrl:
            # Blender's own undo would pull the mesh out from under the tool.
            self.undo_last(context)
            outcome = "KEEP"
        elif event.type in TOOL_KEYS and not (event.ctrl or event.alt or event.shift):
            return self._switch(context, TOOL_KEYS[event.type])
        else:
            outcome = self.on_key(context, event)
            if outcome is None:
                return {"PASS_THROUGH"}
        if outcome == "FINISH":
            return self._stop(context)
        self._show_hint(context)
        return {"RUNNING_MODAL"}

    def undo_last(self, context):
        self.report({"INFO"}, "Press Esc to leave the tool, then undo")


class PairMaker(ViewportTool):
    """Shared by Segment and Free Sewing: one side, then the other.

    ``many`` tools take several pieces per side and move on with Enter.
    The others take one piece for the first side; holding Shift adds more to
    the second, and letting go finishes.
    """

    many = False

    def on_start(self, context):
        self.sides = [[], []]
        self.side = 0
        self.made = 0

    def busy(self):
        """Half way through placing a piece."""
        return False

    def drop_current(self):
        pass

    def make_pair(self, context):
        """Create the sewing from ``self.sides``. Returns it, or None."""
        raise NotImplementedError

    def show_sides(self, context):
        pass

    def piece_added(self, context, shift):
        if self.many:
            pass
        elif self.side == 0:
            self.side = 1
        elif not shift:
            self.finish_pair(context)
        self.show_sides(context)

    def finish_pair(self, context):
        if self.sides[0] and self.sides[1]:
            if self.make_pair(context) is not None:
                self.made += 1
                self.changed = True
                detection.rebuild_segments(context.scene)
        self.sides, self.side = [[], []], 0
        self.show_sides(context)

    def on_shift_released(self, context):
        if not self.many and self.side == 1 and self.sides[1] and not self.busy():
            self.finish_pair(context)

    def on_escape(self, context):
        if not (self.busy() or self.sides[0]):
            return False
        self.drop_current()
        self.sides, self.side = [[], []], 0
        self.show_sides(context)
        return True

    def step_back(self, context):
        if self.busy():
            self.drop_current()
        elif self.sides[self.side]:
            self.sides[self.side].pop()
        elif self.side == 1:
            self.side = 0
            self.sides[0].pop()
        self.show_sides(context)

    def undo_last(self, context):
        from .. import stitching

        if self.busy() or self.sides[0]:
            self.step_back(context)
        elif self.made:
            stitching.remove_pair(context.scene, len(context.scene.sew_pairs) - 1)
            self.made -= 1

    def reverse_last(self, context):
        if self.made:
            pair = context.scene.sew_pairs[-1]
            pair.is_reversed = not pair.is_reversed
            drawing.tag_dirty()

    def on_key(self, context, event):
        if event.type in {"RET", "NUMPAD_ENTER"}:
            if self.busy():
                return "KEEP"
            if not self.sides[0]:
                return "FINISH"
            if self.many and self.side == 0:
                self.side = 1
            elif self.sides[1]:
                self.finish_pair(context)
            self.show_sides(context)
            return "KEEP"
        if event.type in {"BACK_SPACE", "DEL"}:
            self.step_back(context)
            return "KEEP"
        return None

    def on_ctrl_b(self, context, event):
        if event.type == "B" and event.ctrl:
            self.reverse_last(context)
            return "KEEP"
        return None

    def side_name(self):
        return "first" if self.side == 0 else "second"

    def tail_hint(self):
        if self.many:
            text = "Enter: Next side" if self.side == 0 else "Enter: Finish"
        else:
            text = "Hold Shift: Sew to several" if self.side == 1 else ""
        extra = "Backspace: Step back" if self.sides[0] or self.busy() else ""
        if self.made and not self.sides[0]:
            extra = "Ctrl+B: Reverse last   |   Ctrl+Z: Undo last"
        return "".join(f"   |   {t}" for t in (text, extra) if t)


def segment_line(context, segment_id, flipped=False):
    points = segment_points(context.scene.stitcher, segment_id)
    return points.back() if flipped else points


def over_an_inch(gap):
    """MD turns the length red past one inch of difference."""
    return abs(gap) > 0.0254
