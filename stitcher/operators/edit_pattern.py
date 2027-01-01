"""Edit Pattern: change the shape of the patterns in the 2D window."""

import math
import time

import bpy
import numpy as np

from .. import cut, drape, drawing, flat, reshape
from ..drawing import pattern_window as sheet
from ..picking import view_under_mouse
from ..reg import safe_register_classes, safe_unregister_classes
from . import mirror_patterns
from .modal_tool import NUMBER_KEYS, TOOL_KEYS
from .pattern_window import _choose, _under

REACH = 11.0  # pixels


def follow(context, name):
    """Let the 3D garment take on its new shape."""
    from .simulate import STITCHER_OT_simulate as simulate

    if simulate.active is not None:
        if simulate.active.session.name == name:
            simulate.active.recut(context)
        return True
    if not context.scene.stitcher_sim.follow or bpy.app.background:
        return False
    obj = context.scene.objects.get(name)
    if obj is None or "stitcher_drawn" in obj and "stitcher_simulated" not in obj:
        return False  # still being put together: its pieces would fall
    context.view_layer.objects.active = obj
    try:
        return bpy.ops.stitcher.simulate("INVOKE_DEFAULT", settle=True) == {"RUNNING_MODAL"}
    except RuntimeError:  # it has told the user why
        return False


class STITCHER_OT_edit_pattern(bpy.types.Operator):
    """Change the shape of a pattern: drag its points and edges, or bend its edges.
Click an edge with X to add a point, press Delete to take one away.
The garment follows. Shift picks several points, digits set an exact distance"""

    bl_idname = "stitcher.edit_pattern"
    bl_label = "Edit Pattern"

    mode: bpy.props.EnumProperty(
        name="Mode", options={"SKIP_SAVE"},
        items=[("POINTS", "Points and Edges", "Drag points and edges"), ("CURVE", "Curve", "Bend edges"),
               ("ADD", "Add Point", "Click an edge to put a point there")])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and flat.is_window(context.area)

    def invoke(self, context, _event):
        self.outlines, self.chosen = {}, None  # chosen: (garment name, pattern, border, {points})
        self.hover = self.drag = self.edit = None
        self.typed, self.last, self.several = None, None, False
        self.clicked = 0.0, (0, 0)  # when and where, to notice a double click
        for obj in [context.scene.objects[n] for n in flat.sheet()]:
            try:
                reshape.prepare(obj)
            except ValueError as error:
                self.report({"WARNING"}, str(error))
        sheet.owner[0] = self
        context.window_manager.modal_handler_add(self)
        self._hint(context)
        self._show()
        return {"RUNNING_MODAL"}

    # -- what is where ---------------------------------------------------

    def _outline(self, garment, pattern):
        key = garment.name, pattern
        kept = self.outlines.get(key)
        stamp = id(garment), int(garment.shape[pattern])
        if kept is None or kept[0] != stamp:
            points = kept[1] if kept is not None and kept[1].garment is garment else None
            outline = points or reshape.Outline(garment, pattern, bpy.context.scene.stitcher)
            self.outlines[key] = kept = (stamp, outline)
        return kept[1]

    def _find(self, view):
        """What the mouse is over: (garment, outline, border, "point" or "edge",
        index, share along the edge), or None."""
        x0, y0 = view.region.view2d.region_to_view(0, 0)
        x1, _y = view.region.view2d.region_to_view(100, 0)
        scale = 100 / max(x1 - x0, 1e-12)
        mouse = np.array(view.region.view2d.region_to_view(*view.mouse))
        inside = _under(view)
        first = [(inside[0], inside[1])] if inside else []
        near = []
        for g in flat.sheet().values():
            half = np.linalg.norm(g.high - g.low, axis=1) / 2 / g.unit
            gap = (np.linalg.norm(g.matrices()[1] - mouse, axis=1) - half) * scale
            near += [(g, p) for p in np.nonzero(g.used & (gap < REACH))[0].tolist() if p not in g.hidden]
        picked = [(g, p) for g, p in near if (g.name, p) in flat.selected]
        best = None
        for rank, (g, p) in enumerate(picked + first + near):
            outline = self._outline(g, p)
            for i, run in enumerate(outline.runs):
                pts = (g.on_sheet(run) - mouse) * scale
                far = np.linalg.norm(pts[outline.points[i]], axis=1)
                k = int(far.argmin())
                if self.mode != "CURVE" and far[k] < REACH:
                    found = far[k] * 0.5, rank, g, outline, i, "point", k, 0.0
                else:
                    a, d = pts, np.roll(pts, -1, 0) - pts
                    t = np.clip(-(a * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
                    off = np.linalg.norm(a + d * t[:, None], axis=1)
                    j = int(off.argmin())
                    if off[j] > REACH * 0.7:
                        continue
                    points = outline.points[i]
                    k = int(np.searchsorted(points, j, "right") - 1) % len(points)
                    at, share = outline._along(i, k)
                    here = np.nonzero(at[:-1] == j)[0]
                    if len(here):
                        m = int(here[0])
                        share = float(share[m] + (share[m + 1] - share[m]) * t[j])
                    else:
                        share = 0.5
                    found = off[j] + REACH * 0.5, rank, g, outline, i, "edge", k, share
                if best is None or found[0] + (0 if rank < len(picked) + len(first) else 3) < best[0]:
                    best = (found[0] + (0 if rank < len(picked) + len(first) else 3), *found[1:])
        return best[2:] if best else None

    # -- showing ---------------------------------------------------------

    def _hint(self, context):
        if self.typed is not None:
            text = f"Distance: {self.typed or '_'} cm   |   Enter: Accept   |   Esc: Cancel"
        elif self.edit is not None:
            text = "Release: Keep   |   Shift: Straight   |   Digits: Exact distance in cm   |   Esc: Cancel"
        elif self.mode == "CURVE":
            text = "Drag an edge to bend it   |   Z: Points and Edges   |   X: Add Point"
        elif self.mode == "ADD":
            text = "Click an edge to add a point, drag to move it   |   Delete: Take the point away   |   Z: Points and Edges"
        else:
            text = "Drag a point or an edge   |   Shift-click: Pick several   |   X or double-click: Add a point   |   Delete: Take away   |   C: Curve   |   Right-click: Unfold, Symmetrize"
        drawing.set_status(context, f"Edit Pattern:  {text}" + (
            "" if self.edit else "   |   Ctrl Z: Undo   |   Esc: Exit"))

    def _show(self):
        """Hand the sheet what to draw: lines and points, in places."""
        tool = sheet.tool
        tool.clear()
        tool["mode"] = self.mode
        shown = set()
        for name, p in flat.selected:
            g = flat.sheet().get(name)
            if g is not None:
                shown.add((g.name, p))
        if self.hover:
            shown.add((self.hover[0].name, self.hover[1].pattern))
        if self.edit:
            shown = {(self.edit.garment.name, p) for p in self.edit.patterns}
        tool["points"] = []
        for name, p in shown:
            g = flat.sheet().get(name)
            if g is not None:
                outline = self._outline(g, p)
                tool["points"] += [(g, r[k]) for r, k in zip(outline.runs, outline.points)]
        tool["bright"], tool["edges"] = [], []
        if self.chosen:
            g = flat.sheet().get(self.chosen[0])
            if g is not None:
                outline = self._outline(g, self.chosen[1])
                run, pts = outline.runs[self.chosen[2]], outline.points[self.chosen[2]]
                tool["bright"].append((g, run[pts[sorted(self.chosen[3])]]))
                for k in self.chosen[3]:
                    if (k + 1) % len(pts) in self.chosen[3] and len(pts) > 1:
                        tool["edges"].append((g, outline.edge(self.chosen[2], k)))
        if self.hover and not self.edit:
            g, outline, i, kind, k, _share = self.hover
            if self.mode == "ADD" and kind == "edge":
                tool["new"] = g, outline.spot(i, k, self._middle(self.hover))
            elif kind == "point":
                tool["bright"].append((g, outline.runs[i][outline.points[i][[k]]]))
            else:
                tool["edges"].append((g, outline.edge(i, k)))
        tool["bad"] = bool(self.edit and not self.edit.fits)
        drawing.redraw()

    def _label(self, view):
        from ..drawing import sew_indicators

        live = sew_indicators.live["label"]
        live.clear()
        if view is None:
            return
        parts = []
        if self.edit is not None:
            g, outline, i, chosen, _axis = self.drag
            pts = outline.points[i]
            edges = {k for c in chosen for k in (c, (c - 1) % len(pts))} if self.mode != "CURVE" else set(chosen)
            if len(edges) <= 3:
                parts = [f"{outline.length(i, k) * 100:.1f}" for k in sorted(edges)]
            text = ("  |  ".join(parts) + " cm   " if parts else "") + f"moved {np.linalg.norm(self.edit.good) * 100:.1f} cm"
            if len(self.edit.patterns) > 1:
                text += f"   {len(self.edit.patterns)} pieces"
            if not self.edit.fits:
                text = "The pattern would fold over"
        elif self.hover and self.hover[3] == "edge" and self.mode == "ADD":
            long, share = self.hover[1].length(self.hover[2], self.hover[4]) * 100, self._middle(self.hover)
            text = f"{long * share:.1f}  |  {long * (1 - share):.1f} cm" + ("   middle" if share == 0.5 else "")
        elif self.hover and self.hover[3] == "edge":
            text = f"{self.hover[1].length(self.hover[2], self.hover[4]) * 100:.1f} cm"
        else:
            return
        live.append((text, bool(self.edit and not self.edit.fits), *view.mouse, view.region.as_pointer()))

    # -- events ----------------------------------------------------------

    def modal(self, context, event):
        if sheet.owner[0] is not self:  # another tool took over
            if self.edit is not None:
                self.edit.undo()
            return {"FINISHED", "PASS_THROUGH"}
        if context.window is None or context.mode != "OBJECT" or not flat.windows():
            return self._stop(context)
        if event.type == "TIMER" or event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        if self.edit is not None or self.drag is not None:
            return self._dragging(context, event)
        view = view_under_mouse(context, event)
        if view is None or not view.flat:
            if self.hover:
                self.hover = None
                self._label(None)
                self._show()
            if event.type == "ESC" and event.value == "PRESS" and not self._simulating():
                return self._stop(context)
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.hover = self._find(view)
            self._label(view)
            self._show()
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value in {"PRESS", "DOUBLE_CLICK"}:
            self._press(context, view, event)
            return {"RUNNING_MODAL"}
        if event.type == "RIGHTMOUSE" and event.value == "PRESS":
            return self._menu(context, view)
        if event.value == "PRESS" and not (event.ctrl or event.alt or event.oskey):
            if event.type in {"ESC", "RET"}:
                return self._stop(context)
            if event.type in {"DEL", "BACK_SPACE"}:
                self._remove(context, view)
                return {"RUNNING_MODAL"}
            if event.type in {"Z", "C", "X"}:
                self.mode = {"Z": "POINTS", "C": "CURVE", "X": "ADD"}[event.type]
                self.hover = self._find(view)
                self._hint(context)
                self._show()
                return {"RUNNING_MODAL"}
            if event.type in TOOL_KEYS:
                self._stop(context)
                operator = getattr(bpy.ops.stitcher, TOOL_KEYS[event.type])
                if operator.poll():
                    operator("INVOKE_DEFAULT")
                return {"FINISHED"}
            if event.type in {"H", "S", "E", "D", "K", "A"} and not event.shift:  # drawing, placing on the body
                self._stop(context)
                return {"FINISHED", "PASS_THROUGH"}
            if event.type in {"G", "R"}:  # arranging is another tool
                self._stop(context)
                return {"FINISHED", "PASS_THROUGH"}
        return {"PASS_THROUGH"}

    def _menu(self, context, view):
        """The right mouse button: what can be done with this edge or pattern."""
        self.hover = self._find(view)
        mirror_patterns.pointed.clear()
        self.chosen = None
        point = view.region.view2d.region_to_view(*view.mouse)
        if self.hover is not None:
            g, outline, i, kind, k, _share = self.hover
            mirror_patterns.point_at(g, outline.pattern, point, outline, i, k if kind == "edge" else None)
            _choose(context, g.name, outline.pattern, False)
        elif (under := _under(view)) is not None:
            mirror_patterns.point_at(*under, point)
            _choose(context, under[0].name, under[1], False)
        self._show()
        bpy.ops.wm.call_menu(name="STITCHER_MT_edge")
        return {"RUNNING_MODAL"}

    @staticmethod
    def _simulating():
        from .simulate import STITCHER_OT_simulate as simulate

        return simulate.active is not None and not simulate.active.settling

    def _press(self, context, view, event):
        self.hover = self._find(view)
        if self.hover is None:
            under = _under(view)
            self.chosen = None
            if under:
                _choose(context, under[0].name, under[1], False)
            else:
                flat.selected.clear()
                flat.touch()
            self._show()
            return
        # Blender tells a running tool of two presses, not of a double click
        now, (then, at) = time.monotonic(), self.clicked
        twice = (now - then < context.preferences.inputs.mouse_double_click_time / 1000
                 and max(abs(view.mouse[0] - at[0]), abs(view.mouse[1] - at[1])) <= 4)
        self.clicked = (0.0 if twice else now), view.mouse
        if self.hover[3] == "edge" and (self.mode == "ADD" or self.mode == "POINTS" and twice):
            self._add(context, view)
        g, outline, i, kind, k, share = self.hover
        n = len(outline.points[i])
        picked = {k} if kind == "point" else {k, (k + 1) % n}
        here = (g.name, outline.pattern, i)
        if self.mode == "CURVE":
            chosen = {k}
        elif self.chosen and self.chosen[:3] == here and event.shift:
            chosen, self.several = self.chosen[3] ^ picked if kind == "point" else self.chosen[3] | picked, True
        elif self.chosen and self.chosen[:3] == here and self.several and picked <= self.chosen[3]:
            chosen = self.chosen[3]  # a group picked with Shift moves together
        else:
            chosen, self.several = picked, False
        if (g.name, outline.pattern) not in flat.selected:
            _choose(context, g.name, outline.pattern, False)
        self.chosen = (*here, set(chosen)) if self.mode != "CURVE" else None
        self.start = np.array(view.region.view2d.region_to_view(*view.mouse))
        self.mouse, self.region, self.share = view.mouse, view.region, share
        self.drag = (g, outline, i, set(chosen), None) if chosen else None
        self.last = np.zeros(2)
        self._show()

    @staticmethod
    def _middle(hover):
        """Share along the edge under the mouse. Close to the middle means the middle."""
        return 0.5 if abs(hover[5] - 0.5) < 0.02 else hover[5]

    def _add(self, context, view):
        """A new point under the mouse, which can be dragged on at once."""
        g, outline, i, _kind, k, _share = self.hover
        obj = context.scene.objects[g.name]
        g, place = reshape.add_point(
            context.scene, obj, g, outline, outline.spot(i, k, self._middle(self.hover)),
            context.scene.stitcher.match_pieces)
        bpy.ops.ed.undo_push(message="Add Point")
        self.outlines.clear()
        outline = self._outline(g, outline.pattern)
        found = outline.find(place)
        self.hover = (g, outline, found[0], "point", found[1], 0.0) if found else self._find(view) or self.hover

    def _remove(self, context, view):
        """Take away the picked points, or the one under the mouse."""
        self.hover = self._find(view)
        if self.chosen:
            name, pattern, i, chosen = self.chosen
            g = flat.sheet().get(name)
            outline = self._outline(g, pattern) if g else None
        elif self.hover and self.hover[3] == "point":
            g, outline, i, _kind, k, _share = self.hover
            chosen = {k}
        else:
            self.report({"INFO"}, "Click a point first, then press Delete to take it away")
            return
        if g is None or i >= len(outline.runs):
            self.chosen = None
            return
        obj, pattern = context.scene.objects[g.name], outline.pattern
        places = [int(outline.runs[i][outline.points[i][k]]) for k in sorted(chosen) if k < len(outline.points[i])]
        answers, refused = set(), ""
        for place in places:
            g = flat.sheet()[obj.name]
            outline = reshape.Outline(g, pattern, context.scene.stitcher)
            found = outline.find(place)
            if found:
                match = context.scene.stitcher.match_pieces
                answer = reshape.remove_point(context.scene, obj, g, outline, *found, match)
                if answer == "FOLD" and obj.name not in drape.running:  # too much for this mesh: a new one
                    g = flat.sheet()[obj.name]
                    outline = reshape.Outline(g, pattern, context.scene.stitcher)
                    found = outline.find(place) or found
                    try:
                        answer = cut.straighten(context, obj, g, outline, *found, match)
                    except ValueError as error:
                        refused = str(error)
                answers.add(answer)
        self.outlines.clear()
        self.chosen = self.hover = None
        if "SEWN" in answers:
            self.report({"INFO"}, "The edge is straight now, but the point stays: a sewing starts or ends there")
        elif "FEW" in answers:
            self.report({"WARNING"}, "A pattern needs at least three points")
        elif "FOLD" in answers:
            self.report({"WARNING"}, refused or "Without that point the pattern would fold over itself" + (
                "" if obj.name not in drape.running else ". It may work once the simulation has come to rest"))
        if answers & {"GONE", "SEWN"}:
            bpy.ops.ed.undo_push(message="Delete Point")
            follow(context, g.name)
        self.hover = self._find(view)
        self._label(view)
        self._show()

    def _begin(self, context):
        g, outline, i, chosen, _axis = self.drag
        if self.mode == "CURVE":
            value = outline.follow_curve(i, next(iter(chosen)), self.share)
        else:
            # Points that look like one on screen move as one. Zoom in to part them
            x0, _y = self.region.view2d.region_to_view(0, 0)
            x1, _y = self.region.view2d.region_to_view(REACH * 1.3, 0)
            chosen = outline.together(i, chosen, (x1 - x0) * g.unit)
            self.drag = (g, outline, i, chosen, _axis)
            if self.chosen:
                self.chosen = (*self.chosen[:3], chosen)
            value = outline.follow_points(i, chosen)
        self.edit = reshape.Edit(
            context.scene.objects[g.name], g, outline, i, value, context.scene.stitcher.match_pieces)
        self._hint(context)

    def _view(self, event):
        from ..picking import View

        return View(self.region, flat.FlatView(self.region), (event.mouse_x - self.region.x, event.mouse_y - self.region.y))

    def _dragging(self, context, event):
        view = self._view(event)
        if event.type == "MOUSEMOVE":
            if self.edit is None:
                if max(abs(view.mouse[0] - self.mouse[0]), abs(view.mouse[1] - self.mouse[1])) <= 4:
                    return {"RUNNING_MODAL"}
                self._begin(context)
            g = self.drag[0]
            step = (np.array(self.region.view2d.region_to_view(*view.mouse)) - self.start) * g.unit
            if event.shift and np.any(step):
                turn = round(math.atan2(step[1], step[0]) / (math.pi / 4)) * math.pi / 4
                way = np.array([math.cos(turn), math.sin(turn)])
                step = way * (step @ way)
            self.last = step
            self._go(context, view)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.typed is not None:
                return {"RUNNING_MODAL"}  # still typing: Enter keeps it
            self._keep(context)
        elif event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            self._keep(context)
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            if self.edit is not None:
                self.edit.undo()
                self._live(context)
            self.edit = self.drag = self.typed = None
            self._hint(context)
            self._label(None)
            self._show()
        elif event.value == "PRESS" and self.edit is not None:
            if event.type in NUMBER_KEYS:
                self.typed = (self.typed or "") + NUMBER_KEYS[event.type]
            elif event.type == "BACK_SPACE" and self.typed is not None:
                self.typed = self.typed[:-1]
            elif event.type in {"MINUS", "NUMPAD_MINUS"}:
                self.last = -self.last
            self._hint(context)
            self._go(context, view)
        return {"RUNNING_MODAL"}

    def _go(self, context, view):
        step = self.last
        if self.typed is not None:
            try:
                far = float(self.typed or 0) / 100
            except ValueError:
                far = 0.0
            long = np.linalg.norm(step)
            step = step / long * far if long > 1e-9 else np.zeros(2)
        # A turned pattern moves in its own directions
        g, outline, *_rest = self.drag
        angle = g.places[outline.pattern, 2]
        c, s = math.cos(angle), math.sin(angle)
        self.edit.move((c * step[0] + s * step[1], -s * step[0] + c * step[1]))
        self._live(context)
        self._label(view)
        self._show()

    def _live(self, context):
        from .simulate import STITCHER_OT_simulate as simulate

        if simulate.active is not None and simulate.active.session.name == self.drag[0].name:
            simulate.active.session.recut(reshape.layout(self.drag[0]))

    def _keep(self, context):
        edit, name = self.edit, self.drag[0].name
        self.edit = self.drag = self.typed = None
        self._label(None)
        if edit is not None and np.any(edit.good):
            edit.keep(context.scene.objects[name])
            bpy.ops.ed.undo_push(message="Edit Pattern")
            follow(context, name)
        elif edit is not None:
            edit.undo()
        self._hint(context)
        self._show()

    def _stop(self, context):
        if self.edit is not None:
            self.edit.undo()
        self._label(None)
        sheet.tool.clear()
        drawing.set_status(context, None)
        drawing.redraw()
        return {"FINISHED"}

    def cancel(self, context):
        self._stop(context)


class STITCHER_MT_edge(bpy.types.Menu):
    """The right mouse button in Edit Pattern"""

    bl_idname = "STITCHER_MT_edge"
    bl_label = "Edge and Pattern"

    def draw(self, context):
        self.layout.operator_context = "EXEC_DEFAULT"
        mirror_patterns.draw_menu(self.layout, context)


classes = (STITCHER_OT_edit_pattern, STITCHER_MT_edge)


def register():
    safe_register_classes(classes)


def unregister():
    sheet.tool.clear()
    safe_unregister_classes(classes)
