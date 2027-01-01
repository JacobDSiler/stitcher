"""Draw patterns in the 2D window, and put them on the body."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty

from .. import arrange, cut, draft, drape, drawing, flat, mirror, reshape
from ..drawing import draft_view
from ..drawing import pattern_window as sheet
from ..picking import view_under_mouse
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import NUMBER_KEYS, TOOL_KEYS, ViewportTool
from .pattern_window import STITCHER_OT_pattern_window, _choose, _under

NEAR = 10.0  # pixels
MODES = {"H": "PEN", "S": "RECTANGLE", "E": "ELLIPSE", "D": "DART", "K": "CUT"}
ANGLES = 15  # degrees, with Shift
LINES = {"PEN", "CUT"}  # drawn point by point


def _garment_for(context):
    """The garment a new pattern joins: the one at hand, or the one drawn last."""
    if context.scene.stitcher.draw_apart:
        return None
    obj = context.active_object
    garments = flat.sheet(context.scene)
    if obj is not None and obj.name in garments:
        return obj
    drawn = [o for n in garments if "stitcher_drawn" in (o := context.scene.objects[n])]
    return drawn[-1] if drawn else None


class Ghost:
    """The piece in hand, shown on the body under the mouse. Used by both tools."""

    def __init__(self):
        self.placing = None
        self.angle = self.away = 0.0
        self.whole = None
        self.note = ""

    def hover(self, context, view, picked, free):
        """Show ``picked`` (garment name, pattern) where the mouse is on the body."""
        self.note = ""
        g = flat.sheet(context.scene).get(picked[0]) if picked else None
        if g is None or picked[1] >= g.count or not g.used[picked[1]]:
            return self.clear()
        now = self.placing
        if now is None or now.garment is not g or now.pattern != picked[1]:
            try:
                self.placing = now = arrange.Placing(context.scene, context.scene.objects[picked[0]], g, picked[1])
            except mirror.Refused as error:
                self.note = str(error)
                return self.clear()
        now.angle, now.away, now.whole = self.angle, self.away, self.whole
        start, way = arrange.ray(view)
        hit, normal, _face, _far = now.body.tree.ray_cast(start, way)
        if hit is None:
            draft_view.ghost.clear()
            return False
        try:
            points = now.at(hit, normal if normal.dot(way) < 0 else -normal, free)
        except mirror.Refused:
            draft_view.ghost.clear()
            return False
        draft_view.ghost.update(points=points, tris=now.tris, label=now.wrap.place)
        return True

    def drop(self, context):
        """Leave the piece where it is shown. Returns the patterns placed, if any."""
        if self.placing is None or not draft_view.ghost:
            return [], ""
        placed, name = self.placing.keep(context), self.placing.wrap.place
        self.clear()
        self.angle, self.away, self.whole = 0.0, 0.0, None
        return placed, name

    def clear(self):
        self.placing = None
        draft_view.ghost.clear()
        return False

    def key(self, event):
        """Turning and lifting. Is it one of our keys?"""
        if event.value != "PRESS":
            return False
        if event.type == "R":
            self.angle += -math.pi / 2 if event.shift else math.pi / 2
        elif event.type == "TAB" and self.placing is not None and self.placing.kept is not None:
            self.whole = not self.placing.kept[0].trunk  # the whole body, or the leg or arm
        elif event.type in {"NUMPAD_PLUS", "EQUAL"}:
            self.away += 0.005
        elif event.type in {"NUMPAD_MINUS", "MINUS"}:
            self.away = max(self.away - 0.005, -arrange.GAP + 0.004)
        else:
            return False
        return True


class STITCHER_OT_draw_pattern(bpy.types.Operator):
    """Draw a new pattern. Click for corners, drag for curves, and click the first point to close it.
Type numbers for exact sizes in cm. Start inside a pattern to cut a hole. Then point at the body to put the piece there"""

    bl_idname = "stitcher.draw_pattern"
    bl_label = "Draw Pattern"

    mode: EnumProperty(
        name="Mode", options={"SKIP_SAVE"},
        items=[("PEN", "Pen", "Corners and curves"), ("RECTANGLE", "Rectangle", "Two corners"),
               ("ELLIPSE", "Ellipse", "Two corners of the box around it"),
               ("DART", "Dart", "Take a wedge out of an edge, and sew it shut"),
               ("CUT", "Cut", "Draw a line across pieces to cut them in two")])

    @classmethod
    def poll(cls, context):
        if drape.running:
            cls.poll_message_set("Finish the simulation first")
            return False
        return context.mode == "OBJECT" and bool(flat.windows())

    def invoke(self, context, _event):
        self.fold = False  # is a half being drawn?
        self.ghost, self.last = Ghost(), None  # the piece made last: garment name, pattern
        self.outlines = {}
        self._reset()
        for name in flat.sheet():
            try:
                reshape.prepare(context.scene.objects[name])
            except ValueError:
                pass
        sheet.owner[0], ViewportTool.running = self, None
        context.window_manager.modal_handler_add(self)
        self._show(context)
        return {"RUNNING_MODAL"}

    def _reset(self):
        self.nodes, self.typed, self.field = [], ["", ""], 0
        self.at = self.host = self.edge = None
        self.guides, self.note, self.press, self.closing = [], "", None, False

    # -- places ----------------------------------------------------------

    def _metres(self, view):
        return np.array(view.region.view2d.region_to_view(*view.mouse)) * flat.frame()

    def _pixel(self, view):
        """Metres that one pixel is wide."""
        x0, _y = view.region.view2d.region_to_view(0, 0)
        x1, _y = view.region.view2d.region_to_view(100, 0)
        return (x1 - x0) / 100 * flat.frame()

    def _corners(self, mouse, reach):
        """Points of patterns nearby, on the sheet."""
        out = []
        for g in flat.sheet().values():
            half = np.linalg.norm(g.high - g.low, axis=1) / 2
            gap = np.linalg.norm(g.matrices()[1] * g.unit - mouse, axis=1) - half
            for p in np.nonzero(g.used & (gap < reach))[0].tolist():
                if p in g.hidden:
                    continue
                key = g.name, p
                kept = self.outlines.get(key)
                if kept is None or kept[0] is not g:
                    self.outlines[key] = kept = g, reshape.Outline(g, p)
                out += [g.on_sheet(r[k]) * g.unit for r, k in zip(kept[1].runs, kept[1].points)]
        return np.concatenate(out) if out else np.zeros((0, 2))

    def _on_edge(self, mouse, near):
        """The nearest spot on the edge of a pattern, or the middle of that edge."""
        best = None
        for (name, p), (g, line) in self.outlines.items():
            if flat.sheet().get(name) is not g:
                continue
            into, out = _ways(g, p)
            (a, b, t), far = line.nearest(into(mouse[None])[0] - g.centre[p])
            if far < near and (best is None or far < best[0]):
                spot = g.local[a] + (g.local[b] - g.local[a]) * t
                for i in range(len(line.runs)):
                    for k in range(len(line.points[i])):
                        edge = line.edge(i, k)
                        if a in edge and b in edge:
                            u, v, s = line.spot(i, k, 0.5)
                            middle = g.local[u] + (g.local[v] - g.local[u]) * s
                            if np.linalg.norm(middle - spot) < near:
                                spot = middle
                best = far, out((spot + g.centre[p])[None])[0]
        return best[1] if best else None

    # -- cutting ---------------------------------------------------------

    def _across(self, nodes):
        """What a line cuts: {(garment, pattern): (path, stretches on the sheet)}, the
        images on linked halves and pieces, and whether it has come out again."""
        out, images, through = {}, [], True
        if len(nodes) < 2:
            return out, images, False
        path = cut.Path.of(nodes)
        low, high = path.points.min(0), path.points.max(0)
        for g in flat.sheet().values():
            half = np.linalg.norm(g.high - g.low, axis=1) / 2
            at = g.matrices()[1] * g.unit
            near = ((at + half[:, None] > low) & (at - half[:, None] < high)).all(1)
            for p in np.nonzero(g.used & near)[0].tolist():
                if p in g.hidden:
                    continue
                kept = self.outlines.get((g.name, p))
                if kept is None or kept[0] is not g:
                    self.outlines[(g.name, p)] = kept = g, reshape.Outline(g, p)
                into, back = _ways(g, p)
                mine = path.moved(into)
                found = cut.preview(g, p, mine, kept[1])
                end = mine.points[-1]
                _spot, far = kept[1].nearest(end - g.centre[p])
                if not found:
                    continue
                if far > cut.NEAR and draft.inside(end[None], [mirror.layout(g)[r] for r in kept[1].runs])[0]:
                    through = False
                out[(g.name, p)] = mine, [back(line) for line in found]
                for link in mirror.group(bpy.context.scene.objects[g.name], p):
                    _in, there = _ways(g, link.b)
                    images += [there(link(line)) for line in found]
        return out, images, bool(out) and through

    def _cut(self, context):
        scene, done, said = context.scene, [], []
        lines = {}
        for (name, p), (path, _shown) in self._across(self.nodes)[0].items():
            lines.setdefault(name, {})[p] = path
        for name, mine in lines.items():
            try:
                done += [(name, p) for p in cut.cut(context, scene.objects[name], mine, scene.stitcher.cut_sew,
                                                    scene.stitcher.match_pieces)]
            except ValueError as error:
                said.append(str(error))
        self.outlines.clear()
        self._reset()
        if done:
            flat.selected.clear()
            flat.selected.update(done)
            flat.touch()
            drawing.tag_dirty()
            bpy.ops.ed.undo_push(message="Cut Pattern")
            self.report({"INFO"}, f"Cut into {len(done)} pieces" + (
                ", sewn together along the cut" if scene.stitcher.cut_sew else ""))
        self.note = said[0] if said else "" if done else "Draw the line right across a piece, from edge to edge"

    def _snap(self, view, event):
        """Where a click would go: near points, level with others, or at set angles."""
        mouse, pixel = self._metres(view), self._pixel(view)
        near = NEAR * pixel
        self.guides, self.closing = [], False
        if len(self.nodes) > 1:
            if self.fold:
                x = self.nodes[0].at[0]
                if abs(mouse[0] - x) < near * 1.2 and abs(mouse[1] - self.nodes[0].at[1]) > near:
                    self.closing = True
                    return np.array([x, round(mouse[1], 3)])
            elif np.linalg.norm(mouse - self.nodes[0].at) < near * 1.2 and (
                    len(self.nodes) > 2 or any(n.round for n in self.nodes)):
                self.closing = True
                return self.nodes[0].at.copy()
        corners = self._corners(mouse, near)
        if len(corners) and not event.alt:
            far = np.linalg.norm(corners - mouse, axis=1)
            if far.min() < near:
                return corners[int(far.argmin())].copy()
        if self.mode == "CUT" and not event.alt and not (self.nodes and event.shift):
            found = self._on_edge(mouse, near)
            if found is not None:
                return found
        if self.nodes and event.shift and self.mode in LINES:
            d = mouse - self.nodes[-1].at
            step = math.radians(ANGLES)
            turn = round(math.atan2(d[1], d[0]) / step) * step
            way = np.array([math.cos(turn), math.sin(turn)])
            return self.nodes[-1].at + way * round(float(d @ way), 3)
        out = np.round(mouse / 0.01) * 0.01 if event.ctrl else np.round(mouse, 3)
        if event.shift and self.nodes:  # a square, a circle
            d = out - self.nodes[0].at
            return self.nodes[0].at + np.sign(np.where(d == 0, 1, d)) * np.abs(d).max()
        if not (event.ctrl or event.alt):  # level with what is drawn already
            for axis in (0, 1):
                others = [n.at for n in self.nodes]
                far = [abs(mouse[axis] - o[axis]) for o in others]
                if far and min(far) < near * 0.7:
                    o = others[int(np.argmin(far))]
                    out[axis] = o[axis]
                    self.guides.append((o.copy(), axis))
        return out

    def _exact(self, at):
        """The place typed numbers ask for, from the mouse for what was not typed."""
        values = []
        for text in self.typed:
            try:
                values.append(float(text))
            except ValueError:
                values.append(None)
        one, two = values
        if one is None and two is None or not self.nodes:
            return at
        start = self.nodes[-1 if self.mode in LINES else 0].at
        d = at - start
        if self.mode in LINES:
            long = one / 100 if one is not None else float(np.linalg.norm(d))
            turn = math.radians(two) if two is not None else math.atan2(d[1], d[0])
            self.closing = False
            return start + np.array([math.cos(turn), math.sin(turn)]) * long
        size = np.abs(d)
        for k, v in enumerate(values):
            if v is not None:
                size[k] = v / 100
        return start + np.where(d < 0, -1, 1) * size

    # -- darts -----------------------------------------------------------

    def _numbers(self, first, second):
        out = []
        for text, value in zip(self.typed, (first, second)):
            try:
                out.append(float(text) / 100)
            except ValueError:
                out.append(value)
        return out

    def _find_edge(self, view):
        mouse, near = self._metres(view), NEAR * 1.5 * self._pixel(view)
        self._corners(mouse, near)
        best = None
        for (name, p), (g, line) in self.outlines.items():
            if flat.sheet().get(name) is not g:
                continue
            turn, shift = g.matrices()
            place = linalg_solve(turn[p], mouse / g.unit - shift[p])
            spot, far = line.nearest(place)
            if far < near and (best is None or far < best[0]):
                best = far, g, p, line, spot
        return best[1:] if best else None

    def _dart(self, view):
        """Work out the dart in hand: sets ``edge`` and what to draw."""
        width, depth = self._numbers(0.03, None)
        if self.press is None:
            self.edge = self._find_edge(view)
        if self.edge is None:
            self.note = ""
            return None
        g, p, line, spot = self.edge
        try:
            _run, _arc, low, high, middle, into = draft.dart_at(g, line, spot, width)
        except mirror.Refused as error:
            self.note = str(error)
            return None
        self.note = ""
        turn, shift = g.matrices()
        if self.press is None:
            tip = middle + into * (depth or 0.10)
        else:
            tip = linalg_solve(turn[p], self._metres(view) / g.unit - shift[p]) + g.centre[p]
            d = tip - middle
            deep = max(float(d @ into), 0.005)
            side = float(d @ np.array([-into[1], into[0]]))
            if abs(side) < 0.15 * deep:  # nearly square to the edge is square to it
                side = 0.0
            tip = middle + into * deep + np.array([-into[1], into[0]]) * side
            if depth:
                tip = middle + (tip - middle) / max(np.linalg.norm(tip - middle), 1e-9) * depth
        run = _run
        flats = mirror.layout(g)[run]
        a, b = draft._on_arc(flats, _arc, low), draft._on_arc(flats, _arc, high)
        self.dart = g, p, spot, width, tip
        shape = (np.stack([a, tip, b]) - g.centre[p]) @ turn[p].T * g.unit + shift[p] * g.unit
        return shape, width, float(np.linalg.norm(tip - middle))

    # -- showing ---------------------------------------------------------

    def _shape(self, at=None):
        """The outline as it would be now: its nodes, whole."""
        nodes = list(self.nodes)
        if self.mode in {"RECTANGLE", "ELLIPSE"}:
            if not nodes or at is None or np.abs(at - nodes[0].at).min() < 0.002:
                return []
            return (draft.rectangle if self.mode == "RECTANGLE" else draft.ellipse)(nodes[0].at, at)
        if at is not None and not (self.closing and not self.fold) and self.press is None and (
                not nodes or np.linalg.norm(nodes[-1].at - at) > 1e-6):
            nodes.append(draft.Node(at))
        return nodes

    def _show(self, context, view=None):
        tool = sheet.tool
        tool.clear()
        tool["mode"] = "DRAW"
        show = {"lines": [], "faint": [], "nodes": [], "handles": [], "guides": [], "texts": [], "bad": False}
        label = ""
        if self.mode == "DART":
            found = self._dart(view) if view is not None else None
            if found:
                shape, width, depth = found
                show["lines"].append(shape)
                label = f"{width * 100:.1f} cm wide  |  {depth * 100:.1f} cm deep"
        else:
            nodes = self._shape(self.at)
            if self.mode == "CUT":
                parts, images, _through = self._across(nodes)
                show["faint"] = [draft.stretch(a, b) for a, b in zip(nodes, nodes[1:])]
                show["images"] = images
                show["lines"] = [line for _path, found in parts.values() for line in found]
                show["nodes"] = [n.at for n in self.nodes]
                show["handles"] = [np.stack([n.at + n.before, n.at + n.after]) for n in self.nodes if n.round]
                if self.at is not None and self.nodes and self.press is None:
                    d = self.at - self.nodes[-1].at
                    label = f"{np.linalg.norm(d) * 100:.1f} cm   {math.degrees(math.atan2(d[1], d[0])) % 360:.0f}°"
                    if parts:
                        label += f"   cuts {len(parts)}" if len(parts) > 1 else "   cuts " + next(
                            flat.sheet()[name].names[p] for name, p in parts)
            elif self.mode == "PEN":
                pairs = list(zip(nodes, nodes[1:]))
                show["lines"] = [draft.stretch(a, b) for a, b in pairs]
                if self.closing and not self.fold and len(self.nodes) > 1:
                    show["lines"].append(draft.stretch(self.nodes[-1], self.nodes[0]))
                if self.fold and nodes:
                    x = nodes[0].at[0]
                    show["faint"] = [line * (-1, 1) + (2 * x, 0) for line in show["lines"]]
                    show["fold"] = x
                elif len(nodes) > 2 and not self.closing:
                    show["faint"] = [draft.stretch(nodes[-1], nodes[0])]
                if self.at is not None and self.nodes and self.press is None:
                    d = self.at - self.nodes[-1].at
                    label = f"{np.linalg.norm(d) * 100:.1f} cm   {math.degrees(math.atan2(d[1], d[0])) % 360:.0f}°"
                    if self.closing:
                        label += "   close"
                show["nodes"] = [n.at for n in self.nodes]
                for n in self.nodes:
                    if n.round:
                        show["handles"].append(np.stack([n.at + n.before, n.at + n.after]))
                try:
                    whole = self._finished() if len(nodes) > 2 and self.closing else None
                    show["bad"] = whole is not None and draft.crosses(draft.outline(whole)[0][::2])
                except ValueError:
                    pass
            elif nodes:
                line = np.concatenate([draft.stretch(a, b) for a, b in zip(nodes, nodes[1:] + nodes[:1])])
                show["lines"] = [line]
                w, h = np.abs(self.at - self.nodes[0].at) * 100
                label = f"{w:.1f} x {h:.1f} cm"
            if self.host and self.nodes and label:
                label += "   hole"
            show["guides"] = [(o, axis, self.at) for o, axis in self.guides if self.at is not None]
            if self.at is not None:
                show["cursor"] = self.at
        if any(self.typed):
            names = {"PEN": ("Length", "Angle"), "CUT": ("Length", "Angle"), "DART": ("Width", "Depth")}.get(self.mode, ("Width", "Height"))
            unit = "°" if self.mode in LINES else "cm"
            label = "   ".join(
                f"{name}: {text or '_'}{'|' if k == self.field else ''} {'cm' if k == 0 else unit}"
                for k, (name, text) in enumerate(zip(names, self.typed)) if text or k == self.field)
        tool["draft"] = show
        self._label(view, self.note or label, bool(self.note) or show["bad"])
        self._hint(context)
        drawing.redraw()

    def _label(self, view, text, warn=False):
        from ..drawing import sew_indicators

        live = sew_indicators.live["label"]
        live.clear()
        if view is not None and text:
            live.append((text, warn, *view.mouse, view.region.as_pointer()))

    def _hint(self, context):
        if self.mode == "DART":
            text = "Click an edge, then where the dart ends   |   Digits: Width, Tab: Depth, in cm"
        elif self.mode == "CUT":
            text = "Click on one side of a piece" if not self.nodes else \
                "Click beyond the other side to cut   |   Inside: a corner, drag: a curve   |   Shift: Straight"
        elif self.mode == "PEN":
            if not self.nodes:
                text = "Click for a corner, drag for a curve   |   F: " + (
                    "Whole piece" if self.fold else "Half of a symmetrical piece")
            else:
                close = "Click the fold line to finish" if self.fold else "Click the first point or Enter to close"
                text = f"{close}   |   Digits: Length, Tab: Angle   |   Shift: Straight   |   Backspace: Back one"
        else:
            text = "Click two corners, or drag   |   Digits: Width, Tab: Height, in cm   |   Shift: Equal sides"
        others = "   |   ".join(f"{key}: {name.title()}" for key, name in MODES.items() if name != self.mode)
        tail = "Esc: Start over" if self.nodes else "Point at the body to place it   |   Esc: Exit" if self.last \
            else "Esc: Exit"
        drawing.set_status(context, f"Draw {self.mode.title()}:  {text}   |   {others}   |   {tail}")

    # -- events ----------------------------------------------------------

    def modal(self, context, event):
        if sheet.owner[0] is not self:  # another tool took over
            self.ghost.clear()
            return {"FINISHED", "PASS_THROUGH"}
        if context.window is None or context.mode != "OBJECT" or not flat.windows() or drape.running:
            return self._stop(context)
        if event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        view = view_under_mouse(context, event)
        if view is not None and not view.flat and not self.nodes and self.press is None:
            return self._in_3d(context, event, view)
        self.ghost.clear()
        if view is None or not view.flat:
            if event.type == "ESC" and event.value == "PRESS":
                return self._escape(context, None)
            if self.press is not None and event.type == "LEFTMOUSE" and event.value == "RELEASE":
                self.press = None
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self._move(event, view)
            self._show(context, view)
            return {"PASS_THROUGH"} if self.press is None else {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value in {"PRESS", "DOUBLE_CLICK"}:
                self._down(context, event, view)
            elif event.value == "RELEASE":
                self._up(context, event, view)
            self._show(context, view)
            return {"RUNNING_MODAL"}
        if event.value != "PRESS":
            return {"PASS_THROUGH"}
        if event.type == "ESC" or event.type == "RIGHTMOUSE" and self.nodes:
            return self._escape(context, view)
        return self._key(context, event, view)

    def _in_3d(self, context, event, view):
        """The piece that was just drawn follows the mouse over the body."""
        if self.last is None:
            return self._escape(context, None) if event.type == "ESC" and event.value == "PRESS" else {"PASS_THROUGH"}
        if self.ghost.key(event) or event.type == "MOUSEMOVE":
            self.ghost.hover(context, view, self.last, event.alt)
            drawing.redraw()
            self._label(view, self.ghost.note or draft_view.ghost.get("label", ""), bool(self.ghost.note))
            drawing.set_status(context, "Click: Put the piece here   |   R: Turn it   |   Tab: Body or limb   |   + and -: Further off or closer   "
                                        "|   Alt: Do not snap to the middle   |   Esc: Exit")
            return {"RUNNING_MODAL"} if event.type != "MOUSEMOVE" else {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and draft_view.ghost:
            placed, where = self.ghost.drop(context)
            bpy.ops.ed.undo_push(message="Place on Body")
            self.report({"INFO"}, f"Placed: {where}" + (" and the other side" if len(placed) > 1 else ""))
            self.last = None
            self._label(None, "")
            self._show(context)
            return {"RUNNING_MODAL"}
        if event.type == "ESC" and event.value == "PRESS":
            return self._escape(context, None)
        return {"PASS_THROUGH"}

    def _move(self, event, view):
        if self.mode == "DART":
            return
        if self.press is not None and self.mode in LINES:
            pull = self._metres(view) - self.press[1]
            node = self.nodes[self.press[0]]
            if np.linalg.norm(pull) > 5 * self._pixel(view):
                if event.shift:
                    turn = round(math.atan2(pull[1], pull[0]) / (math.pi / 4)) * math.pi / 4
                    way = np.array([math.cos(turn), math.sin(turn)])
                    pull = way * (pull @ way)
                node.after, node.before = pull, -pull
            else:
                node.after, node.before = np.zeros(2), np.zeros(2)
            return
        self.at = self._exact(self._snap(view, event))

    def _down(self, context, event, view):
        self.note = ""
        if self.mode == "DART":
            if self.press is None:
                self._dart(view)
                if self.edge is not None and not self.note:
                    self.press = True
            else:
                self._cut_dart(context, view)
            return
        self._move(event, view)
        if not self.nodes:
            under = _under(view)
            self.host = under if under and not self.fold and self.mode != "CUT" else None
        if self.mode in LINES:
            if self.closing and not self.fold:
                self.press = 0, self.nodes[0].at.copy(), True  # dragging bends the first point
                return
            if self.nodes and np.linalg.norm(self.nodes[-1].at - self.at) < 1e-6:
                return
            self.nodes.append(draft.Node(self.at.copy()))
            self.press = len(self.nodes) - 1, self.at.copy(), self.closing
            self.typed, self.field = ["", ""], 0
        elif not self.nodes:
            self.nodes.append(draft.Node(self.at.copy()))
            self.press = 0, np.array(view.mouse, float), False
        else:
            self._make(context, self._shape(self.at))

    def _up(self, context, _event, view):
        if self.press is None or self.mode == "DART":
            return
        _k, start, last = self.press
        self.press = None
        if self.mode == "CUT":
            if len(self.nodes) > 1 and self._across(self.nodes)[2]:
                self._cut(context)
        elif self.mode == "PEN":
            if last:
                self._make(context, self._finished())
        elif np.abs(np.array(view.mouse) - start).max() > 6:  # dragged from corner to corner
            self._make(context, self._shape(self.at))

    def _finished(self):
        nodes = list(self.nodes)
        if not self.fold:
            return nodes
        if self.press is None and self.closing and self.at is not None and np.linalg.norm(nodes[-1].at - self.at) > 1e-6:
            nodes.append(draft.Node(self.at.copy()))
        if len(nodes) < 2:
            raise mirror.Refused("Draw half of the piece first, from the fold line and back to it")
        return draft.whole(nodes, nodes[0].at[0])

    def _make(self, context, nodes):
        """The outline is closed: cloth."""
        if len(nodes) < 3 and not any(n.round for n in nodes):
            self.note = "A pattern needs at least three points"
            return
        scene, fold = context.scene, None
        if self.fold and self.mode == "PEN":
            fold = nodes[0].at[0]
        made = None
        try:
            if self.host is not None:
                g, p = self.host
                obj = scene.objects[g.name]
                turn, shift = g.matrices()
                to = lambda v: linalg_solve(turn[p], v / g.unit)  # noqa: E731
                local = [draft.Node(to(n.at) - linalg_solve(turn[p], shift[p]) + g.centre[p], to(n.before), to(n.after))
                         for n in nodes]
                draft.cut_hole(context, obj, g, p, local)
                self.report({"INFO"}, f"Hole cut in {g.names[p]}")
                bpy.ops.ed.undo_push(message="Cut Hole")
            else:
                obj = _garment_for(context)
                if obj is None:
                    obj = made = draft.new_garment(context)
                g = flat.sheet().get(obj.name)
                off = g.offset if g is not None else np.zeros(2)
                moved = [draft.Node(n.at - off, n.before, n.after) for n in nodes]
                p = draft.add_pattern(context, obj, moved, scene.stitcher.draw_mesh / 1000,
                                      fold=None if fold is None else fold - off[0])
                made = None
                scene.stitcher.draw_apart = False
                self.last = obj.name, p
                flat.selected.clear()
                _choose(context, obj.name, p, False)
                g = flat.sheet()[obj.name]
                w, h = (g.high[p] - g.low[p]) * 100
                self.report({"INFO"}, f"{g.names[p]}: {w:.1f} x {h:.1f} cm. Point at the body to put it there"
                            if scene.stitcher_body is not None else f"{g.names[p]}: {w:.1f} x {h:.1f} cm")
                bpy.ops.ed.undo_push(message="Draw Pattern")
        except ValueError as error:
            if made is not None:
                bpy.data.objects.remove(made)
            if self.fold and self.mode == "PEN" and self.nodes and len(self.nodes) > 2 \
                    and abs(self.nodes[-1].at[0] - self.nodes[0].at[0]) < 1e-9:
                self.nodes.pop()
            elif self.mode != "PEN":
                self.nodes = []
            self.note = str(error)
            self.press = None
            return
        self._reset()
        self.outlines.clear()

    def _cut_dart(self, context, view):
        if self._dart(view) is None:
            return
        g, p, spot, width, tip = self.dart
        try:
            draft.cut_dart(context, context.scene.objects[g.name], g, p, spot, width, tip)
        except ValueError as error:
            self.note, self.press = str(error), None
            return
        bpy.ops.ed.undo_push(message="Dart")
        self.report({"INFO"}, "Dart cut, and its sides are sewn together")
        self._reset()
        self.outlines.clear()

    def _key(self, context, event, view):
        kind = event.type
        if event.ctrl or event.oskey:
            if kind == "Z" and self.nodes:  # one step back, not out of the drawing
                self._back()
                self._show(context, view)
                return {"RUNNING_MODAL"}
            if kind == "Z":
                self.last = None
                self.outlines.clear()
            return {"PASS_THROUGH"}
        if kind in NUMBER_KEYS and (self.nodes or self.mode == "DART"):
            self.typed[self.field] += NUMBER_KEYS[kind]
        elif kind in {"MINUS", "NUMPAD_MINUS"} and self.nodes and self.mode in LINES and self.field == 1:
            self.typed[1] = self.typed[1][1:] if self.typed[1].startswith("-") else "-" + self.typed[1]
        elif kind == "TAB" and (self.nodes or self.mode == "DART"):
            self.field = 1 - self.field
        elif kind == "BACK_SPACE" and any(self.typed):
            self.typed[self.field] = self.typed[self.field][:-1]
        elif kind == "BACK_SPACE" and self.nodes:
            self._back()
        elif kind in {"RET", "NUMPAD_ENTER"}:
            if self.nodes and any(self.typed) and self.at is not None:
                self.at = self._exact(self.at)
                if self.mode == "CUT":
                    self.nodes.append(draft.Node(self.at.copy()))
                    self.typed, self.field = ["", ""], 0
                    if self._across(self.nodes)[2]:
                        self._cut(context)
                elif self.mode == "PEN":
                    self.nodes.append(draft.Node(self.at.copy()))
                    self.typed, self.field = ["", ""], 0
                    if self.fold and abs(self.at[0] - self.nodes[0].at[0]) < 1e-6:
                        self._make(context, self._finished())
                else:
                    self._make(context, self._shape(self.at))
            elif self.mode == "DART" and self.press is not None:
                self._cut_dart(context, view)
            elif self.mode == "CUT" and self.nodes:
                self._cut(context)
            elif self.nodes and self.mode == "PEN":
                if self.fold and abs(self.nodes[-1].at[0] - self.nodes[0].at[0]) > 1e-9:  # straight to the fold
                    self.nodes.append(draft.Node(np.array([self.nodes[0].at[0], self.nodes[-1].at[1]])))
                self._make(context, self._finished())
            elif not self.nodes:
                return self._stop(context)
        elif kind == "F" and self.mode == "PEN" and not self.nodes:
            self.fold = not self.fold
        elif kind in MODES and not self.nodes:
            self.mode = MODES[kind]
            self._reset()
        elif kind in TOOL_KEYS and not self.nodes:
            self._stop(context)
            operator = getattr(bpy.ops.stitcher, TOOL_KEYS[kind])
            if operator.poll():
                operator("INVOKE_DEFAULT")
            return {"FINISHED"}
        elif kind in {"Z", "C", "X"} and not self.nodes:
            self._stop(context)
            bpy.ops.stitcher.edit_pattern(
                "INVOKE_DEFAULT", mode={"Z": "POINTS", "C": "CURVE", "X": "ADD"}[kind])
            return {"FINISHED"}
        else:
            return {"PASS_THROUGH"}
        if self.nodes and self.mode != "DART":
            self.at = self._exact(self._metres(view)) if any(self.typed) else self.at
        self._show(context, view)
        return {"RUNNING_MODAL"}

    def _back(self):
        self.nodes.pop()
        self.typed, self.field, self.note = ["", ""], 0, ""
        if not self.nodes:
            self.host = None

    def _escape(self, context, view):
        if self.nodes or self.press is not None or any(self.typed):
            self._reset()
            self._show(context, view)
            return {"RUNNING_MODAL"}
        return self._stop(context)

    def _stop(self, context):
        self.ghost.clear()
        self._label(None, "")
        sheet.tool.clear()
        drawing.set_status(context, None)
        drawing.redraw()
        return {"FINISHED"}

    def cancel(self, context):
        self._stop(context)


def _ways(g, p):
    """From metres on the sheet to those of a pattern, and back."""
    turn, shift = g.matrices()
    turn, shift, centre, unit = turn[p], shift[p], g.centre[p], g.unit
    return (lambda v: (np.asarray(v) / unit - shift) @ turn * unit ** 2 + centre,
            lambda v: ((np.asarray(v) - centre) @ turn.T + shift) * unit)


def linalg_solve(a, b):
    from .. import linalg

    return linalg.solve(a, b)


class STITCHER_OT_start_drawing(bpy.types.Operator):
    """Draw a garment from nothing: opens the 2D window beside this view, with the pen in hand"""

    bl_idname = "stitcher.start_drawing"
    bl_label = "Draw Patterns"

    @classmethod
    def poll(cls, context):
        return STITCHER_OT_pattern_window.poll(context) and context.mode == "OBJECT" and not drape.running

    def execute(self, context):
        wait = 0.0
        if not any(flat.is_window(a) for a in context.window.screen.areas):
            if bpy.ops.stitcher.pattern_window() != {"FINISHED"}:
                return {"CANCELLED"}
            wait = 0.3  # until the window has found its size
        window = context.window

        def start():
            area = next((a for a in window.screen.areas if flat.is_window(a)), None)
            if area is not None:
                region = next(r for r in area.regions if r.type == "WINDOW")
                with bpy.context.temp_override(window=window, area=area, region=region):
                    if bpy.ops.stitcher.draw_pattern.poll():
                        bpy.ops.stitcher.draw_pattern("INVOKE_DEFAULT")

        bpy.app.timers.register(start, first_interval=wait)
        return {"FINISHED"}


class STITCHER_OT_place_pattern(bpy.types.Operator):
    """Put pieces on the body: click a piece in the 2D window, then the spot on the body it belongs to.
It wraps around there without stretching. A mirrored piece goes to the other side by itself"""

    bl_idname = "stitcher.place_pattern"
    bl_label = "Place on Body"

    @classmethod
    def poll(cls, context):
        if drape.running:
            cls.poll_message_set("Finish the simulation first")
            return False
        return context.mode == "OBJECT" and bool(flat.sheet(context.scene))

    def invoke(self, context, _event):
        if arrange.body_of(context.scene) is None:
            self.report({"WARNING"}, "There is no body yet. Add a mannequin: Woman or Man, under Simulation")
            return {"CANCELLED"}
        self.ghost = Ghost()
        sheet.owner[0], ViewportTool.running = self, None
        sheet.tool.clear()
        sheet.tool["mode"] = "PLACE"
        context.window_manager.modal_handler_add(self)
        self._hint(context)
        return {"RUNNING_MODAL"}

    def _hint(self, context):
        picked = len(flat.selected) == 1
        drawing.set_status(context, "Place on Body:  " + (
            "Click the spot it belongs to   |   R: Turn it   |   Tab: Body or limb   |   + and -: Further off or closer   |   "
            "Alt: Do not snap to the middle   |   " if picked else "") + "Click a piece in the 2D window to take it   |   Esc: Exit")

    def modal(self, context, event):
        if sheet.owner[0] is not self:  # another tool took over
            self.ghost.clear()
            return {"FINISHED", "PASS_THROUGH"}
        if context.window is None or context.mode != "OBJECT" or drape.running:
            return self._stop(context)
        if event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RET"} and event.value == "PRESS":
            return self._stop(context)
        view = view_under_mouse(context, event)
        if view is None:
            self.ghost.clear()
            return {"PASS_THROUGH"}
        press = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if view.flat:
            self.ghost.clear()
            if press:
                under = _under(view)
                if under:
                    flat.selected.clear()
                    _choose(context, under[0].name, under[1], False)
                    self._hint(context)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        picked = next(iter(flat.selected)) if len(flat.selected) == 1 else None
        if self.ghost.key(event) or event.type == "MOUSEMOVE":
            self.ghost.hover(context, view, picked, event.alt)
            STITCHER_OT_draw_pattern._label(self, view, self.ghost.note or draft_view.ghost.get("label", ""),
                                            bool(self.ghost.note))
            drawing.redraw()
            return {"PASS_THROUGH"} if event.type == "MOUSEMOVE" else {"RUNNING_MODAL"}
        if press:
            if draft_view.ghost:
                placed, where = self.ghost.drop(context)
                bpy.ops.ed.undo_push(message="Place on Body")
                self.report({"INFO"}, f"Placed: {where}" + (" and the other side" if len(placed) > 1 else ""))
                flat.selected.clear()
                flat.touch()
                self._hint(context)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def _stop(self, context):
        self.ghost.clear()
        STITCHER_OT_draw_pattern._label(self, None, "")
        sheet.tool.clear()
        drawing.set_status(context, None)
        drawing.redraw()
        return {"FINISHED"}

    def cancel(self, context):
        self._stop(context)


class STITCHER_OT_duplicate_pattern(bpy.types.Operator):
    """The picked pieces again, beside the others: a back from a front, without drawing it twice"""

    bl_idname = "stitcher.duplicate_pattern"
    bl_label = "Duplicate"
    bl_options = {"REGISTER", "UNDO"}

    linked: BoolProperty(name="Linked", default=False,
                         description="Reshaping one reshapes the other as well")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(flat.selected) and not drape.running

    def execute(self, context):
        made = []
        for name, p in sorted(flat.selected):
            g = flat.sheet(context.scene).get(name)
            if g is None or p >= g.count or not g.used[p]:
                continue
            made.append((name, draft.duplicate(context, context.scene.objects[name], g, p, self.linked)))
        if not made:
            return {"CANCELLED"}
        flat.selected.clear()
        flat.selected.update(made)
        flat.touch()
        drawing.tag_dirty()
        return {"FINISHED"}


class STITCHER_OT_delete_pattern(bpy.types.Operator):
    """Delete the picked patterns, with their sewing"""

    bl_idname = "stitcher.delete_pattern"
    bl_label = "Delete Pattern"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(flat.selected) and not drape.running

    def execute(self, context):
        gone = 0
        for name in {n for n, _p in flat.selected}:
            obj = context.scene.objects.get(name)
            if obj is None or name not in flat.sheet(context.scene):
                continue
            mine = [p for n, p in flat.selected if n == name]
            draft.delete_patterns(context, obj, mine)
            gone += len(mine)
        if not gone:
            return {"CANCELLED"}
        drawing.tag_dirty()
        self.report({"INFO"}, f"{gone} pattern{'s' * (gone != 1)} deleted")
        return {"FINISHED"}


class STITCHER_OT_pattern_settings(bpy.types.Operator):
    """Name of the picked pattern, and how fine its cloth is"""

    bl_idname = "stitcher.pattern_settings"
    bl_label = "Name and Mesh Size"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Name", options={"SKIP_SAVE"})
    size: FloatProperty(name="Mesh Size (mm)", default=8, min=2, max=50, precision=1, options={"SKIP_SAVE"},
                        description="Length of the edges inside the pattern. Smaller folds finer, and simulates slower")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and len(flat.selected) == 1 and not drape.running

    def _picked(self, context):
        name, p = next(iter(flat.selected))
        g = flat.sheet(context.scene).get(name)
        return (context.scene.objects[name], g, p) if g is not None else (None, None, None)

    def invoke(self, context, _event):
        obj, g, p = self._picked(context)
        if obj is None:
            return {"CANCELLED"}
        self.name, self.size = g.names[p], round(draft.spacing_of(g, p) * 1000, 1)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj, g, p = self._picked(context)
        if obj is None:
            return {"CANCELLED"}
        if self.name.strip():
            obj["md_pattern_names"] = [*g.names[:p], self.name.strip(), *g.names[p + 1:]]
        try:
            if self.properties.is_property_set("size") and abs(self.size - draft.spacing_of(g, p) * 1000) > 0.15:
                draft.set_fineness(context, obj, g, p, self.size / 1000)
            else:
                flat.reread_in_place(obj)
        except ValueError as error:
            flat.reread_in_place(obj)
            self.report({"WARNING"}, str(error))
        return {"FINISHED"}


classes = (STITCHER_OT_draw_pattern, STITCHER_OT_start_drawing, STITCHER_OT_place_pattern, STITCHER_OT_duplicate_pattern,
           STITCHER_OT_delete_pattern, STITCHER_OT_pattern_settings)


def draw_buttons(layout, context):
    """The 2D window's panel."""
    props = context.scene.stitcher
    col = layout.column(align=True)
    col.scale_y = 1.3
    row = col.row(align=True)
    row.operator("stitcher.draw_pattern", text="Pen (H)", icon="GREASEPENCIL").mode = "PEN"
    row.operator("stitcher.draw_pattern", text="Dart (D)").mode = "DART"
    row = col.row(align=True)
    row.operator("stitcher.draw_pattern", text="Rectangle (S)", icon="MESH_PLANE").mode = "RECTANGLE"
    row.operator("stitcher.draw_pattern", text="Ellipse (E)", icon="MESH_CIRCLE").mode = "ELLIPSE"
    row = col.row(align=True)
    row.operator("stitcher.draw_pattern", text="Cut (K)", icon="MOD_EDGESPLIT").mode = "CUT"
    row.prop(props, "cut_sew", toggle=True)
    col.operator("stitcher.place_pattern", text="Place on Body (A)", icon="OUTLINER_OB_ARMATURE")
    row = layout.row(align=True)
    row.prop(props, "draw_mesh")
    row.prop(props, "draw_apart", toggle=True)


def draw_menu(layout, context):
    """The right mouse button on a pattern."""
    layout.operator_context = "INVOKE_DEFAULT"
    if flat.selected:
        layout.operator("stitcher.place_pattern", icon="OUTLINER_OB_ARMATURE")
        layout.operator("stitcher.draw_pattern", text="Cut", icon="MOD_EDGESPLIT").mode = "CUT"
        layout.operator("stitcher.duplicate_pattern", icon="DUPLICATE")
        layout.operator("stitcher.pattern_settings", icon="GREASEPENCIL")
        layout.operator("stitcher.delete_pattern", icon="X")
    else:
        for text, mode in (("Draw Pattern", "PEN"), ("Draw Rectangle", "RECTANGLE"), ("Draw Ellipse", "ELLIPSE")):
            layout.operator("stitcher.draw_pattern", text=text).mode = mode


def register():
    safe_register_classes(classes)


def unregister():
    sheet.tool.clear()
    draft_view.ghost.clear()
    safe_unregister_classes(classes)
