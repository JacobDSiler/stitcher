"""Shared behaviour of the click-in-the-viewport tools."""

from .. import drawing
from ..drawing import sew_indicators
from ..picking import Picker, segment_points, view_under_mouse


class ViewportTool:
    """Mix-in: subclasses fill in ``hint``, ``on_move``, ``on_click``, ``on_key``.

    ``on_click`` and ``on_key`` return "FINISH" to end the tool.
    Navigation, menus and panels keep working while a tool runs.
    """

    def hint(self, context):
        return ""

    def on_start(self, context):
        pass

    def on_move(self, context, view):
        pass

    def on_click(self, context, view):
        pass

    def on_key(self, context, event):
        return None

    @classmethod
    def poll(cls, context):
        return len(context.scene.stitcher.object_boundaries) > 0

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Start this tool from the 3D View")
            return {"CANCELLED"}
        self.picker = Picker(context.scene)
        self.changed = False
        sew_indicators.clear_live()
        self.on_start(context)
        context.window_manager.modal_handler_add(self)
        self._show_hint(context)
        return {"RUNNING_MODAL"}

    def _show_hint(self, context):
        context.workspace.status_text_set(self.hint(context))
        if context.area:
            context.area.tag_redraw()

    def _stop(self, context):
        sew_indicators.clear_live()
        context.workspace.status_text_set(None)
        drawing.redraw()
        return {"FINISHED"} if self.changed else {"CANCELLED"}

    def cancel(self, context):
        self._stop(context)

    def modal(self, context, event):
        if context.area is None:
            return self._stop(context)
        if event.type == "ESC" and event.value == "PRESS":
            return self._stop(context)
        view = view_under_mouse(context, event)
        if view is None:
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.on_move(context, view)
            context.area.tag_redraw()
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not event.alt:
            outcome = self.on_click(context, view)
        elif event.value == "PRESS" and not (event.ctrl or event.alt or event.oskey):
            outcome = self.on_key(context, event)
            if outcome is None:
                return {"PASS_THROUGH"}
        else:
            return {"PASS_THROUGH"}
        if outcome == "FINISH":
            return self._stop(context)
        self._show_hint(context)
        return {"RUNNING_MODAL"}

    def highlight_segment(self, context, view):
        self.hover = self.picker.segment(view)
        points = segment_points(context.scene.stitcher, self.hover) if self.hover is not None else []
        sew_indicators.live["hover"][:] = [points] if points else []
