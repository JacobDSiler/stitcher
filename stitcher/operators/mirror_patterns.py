"""Unfold and Symmetrize in the 2D window, and the links that keep mirrored cloth alike."""

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatVectorProperty, IntProperty, StringProperty

from .. import drape, drawing, flat, identity, linalg, mirror, reshape
from ..reg import safe_register_classes, safe_unregister_classes

pointed = {}  # where the mouse was when a menu opened: garment, pattern, place, border, edge


def point_at(garment, pattern, sheet_point, outline=None, border=None, edge=None):
    """Remember what the mouse is on. ``sheet_point`` is a place in the 2D window."""
    turn, shift = garment.matrices()
    place = linalg.solve(turn[pattern], np.asarray(sheet_point) - shift[pattern])
    if outline is None:
        outline = reshape.Outline(garment, pattern)
        found = None
        for i in range(len(outline.runs)):
            for k in range(len(outline.points[i])):
                line = garment.local[outline.edge(i, k)]
                a, d = line[:-1], np.diff(line, axis=0)
                t = np.clip(((place - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-15), 0, 1)
                far = float(np.linalg.norm(a + d * t[:, None] - place, axis=1).min())
                if found is None or far < found[0]:
                    found = far, i, k
        if found:
            _far, border, edge = found
    pointed.clear()
    pointed.update(name=garment.name, pattern=pattern, place=place + garment.centre[pattern], border=border, edge=edge)


def _ready(context):
    return context.mode == "OBJECT" and not drape.running


def _garment(context, name):
    """A garment by name, or the one that is picked: (object, how it lies on the sheet)."""
    if not name:
        names = sorted({n for n, _p in flat.selected})
        name = names[0] if names else ""
    obj, g = context.scene.objects.get(name), flat.sheet(context.scene).get(name)
    return (obj, g) if obj is not None and g is not None else (None, None)


def _sewn(result):
    text = ""
    if result.sewn:
        text += f". {result.sewn} sewing{'s' * (result.sewn != 1)} mirrored too"
    if result.open:
        text += (f". {result.open} sewing{'s' * (result.open != 1)} found nothing to go to on the other side yet. "
                 "Unfold or symmetrize the piece it is sewn to, or sew by hand")
    return text


def _after(context, name, patterns):
    from .edit_pattern import follow

    flat.selected.clear()
    flat.selected.update((name, p) for p in patterns)
    flat.touch()
    drawing.tag_dirty()
    follow(context, name)


class _Mirror:
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    pattern: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})
    link: BoolProperty(
        name="Keep Linked", default=True,
        description="From now on, whatever you change on one side changes on the other")
    sew: BoolProperty(
        name="With Sewing", default=True,
        description="New cloth is sewn like the cloth it mirrors")

    @classmethod
    def poll(cls, context):
        if drape.running:
            cls.poll_message_set("Finish the simulation first")
            return False
        return _ready(context)


class STITCHER_OT_unfold(_Mirror, bpy.types.Operator):
    """Mirror the pattern over this straight edge, so that a half becomes a whole. Its sewing is mirrored too,
and the two halves stay linked: change one, and the other follows"""

    bl_idname = "stitcher.unfold"
    bl_label = "Unfold at This Edge"

    border: IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    edge: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        obj, g = _garment(context, self.name)
        if obj is None or self.edge < 0 or not 0 <= self.pattern < g.count or not g.used[self.pattern]:
            self.report({"WARNING"}, "Right-click the edge to unfold at, in the 2D window")
            return {"CANCELLED"}
        try:
            reshape.prepare(obj)
            g = flat.sheet(context.scene)[obj.name]
            identity.ensure_uids(context.scene, [obj])
            outline = reshape.Outline(g, self.pattern)
            if self.border >= len(outline.runs) or self.edge >= len(outline.points[self.border]):
                raise mirror.Refused("That edge has changed. Right-click it again")
            result = mirror.unfold(context, obj, g, outline, self.border, self.edge, self.link, self.sew)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        g = flat.sheet(context.scene)[obj.name]
        wide, high = (g.high[self.pattern] - g.low[self.pattern]) * 100
        self.report({"WARNING"} if result.open else {"INFO"},
                    f"Unfolded to {wide:.1f} x {high:.1f} cm" + _sewn(result))
        _after(context, obj.name, [self.pattern])
        return {"FINISHED"}


class STITCHER_OT_symmetrize(_Mirror, bpy.types.Operator):
    """Make cloth symmetrical, and keep it so. A piece worn across the middle gets two equal halves: the half you click
stays. For a piece on one side of the body, the one on the other side is made like it, or made anew if there is none"""

    bl_idname = "stitcher.symmetrize"
    bl_label = "Symmetrize"

    place: FloatVectorProperty(size=2, options={"HIDDEN", "SKIP_SAVE"})
    other: BoolProperty(
        name="Keep the Other Half", default=False, options={"SKIP_SAVE"},
        description="For a piece worn across the middle: mirror the other way round")

    def draw(self, _context):
        col = self.layout.column()
        for name in ("other", "link", "sew"):
            col.prop(self, name)

    def execute(self, context):
        obj, g = _garment(context, self.name)
        if obj is None:
            self.report({"WARNING"}, "Click a pattern first, in the 3D view or the 2D window")
            return {"CANCELLED"}
        exact = self.pattern >= 0
        todo = [self.pattern] if exact else sorted(
            (p for n, p in flat.selected if n == obj.name), key=lambda p: float(g.matrices()[1][p][0]))
        done, results, wrong = set(), [], []
        try:
            reshape.prepare(obj)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        identity.ensure_uids(context.scene, [obj])
        for p in todo:
            g = flat.sheet(context.scene)[obj.name]
            if p in done or p >= g.count or not g.used[p]:
                continue
            side = np.array(self.place) if exact and any(self.place) else None
            try:
                if self.other:
                    side = self._across(obj, g, p, side)
                result = mirror.symmetrize(context, obj, g, p, side, self.link, self.sew)
            except ValueError as error:
                wrong.append(str(error))
                continue
            results.append(result)
            done |= {p, result.pattern}
        if not results:
            self.report({"WARNING"}, wrong[0] if wrong else "There is no such pattern any more")
            return {"CANCELLED"}
        g = flat.sheet(context.scene)[obj.name]
        parts = []
        for r in results[:3]:
            name = g.names[r.pattern]
            if r.new:
                parts.append(f"{name} made" + _sewn(r) + (
                    f". {r.there} is worn there already, cut differently: remove the one you don't need" if r.there else ""))
            elif r.moved < 5e-5:
                parts.append(f"{name} was symmetrical already" + (", and is linked now" if self.link else ""))
            else:
                parts.append(f"{name} {'has equal halves' if r.half else 'matches'} now: "
                             f"it changed by up to {r.moved * 1000:.1f} mm")
        if len(results) > 3:
            parts.append(f"{len(results) - 3} more done")
        bad = wrong or any(r.open or r.there for r in results)
        self.report({"WARNING"} if bad else {"INFO"}, ". ".join([*parts, *wrong[:1]]))
        _after(context, obj.name, done)
        return {"FINISHED"}

    @staticmethod
    def _across(obj, garment, pattern, side):
        """A place in the other half than ``side``."""
        worn = mirror.world(obj, garment)
        link = next((k for k in mirror.links_of(obj) if k.a == k.b == pattern), None)
        if link is None:
            link = mirror.over(pattern, *mirror.middle_line(garment, pattern, worn, mirror.middle_of(worn))[:2])
        return link(garment.centre[pattern] - (0.01, 0) if side is None else side)


class STITCHER_OT_unlink_patterns(bpy.types.Operator):
    """Let the picked patterns be changed on their own again. Their shape stays as it is"""

    bl_idname = "stitcher.unlink_patterns"
    bl_label = "Remove Mirror Link"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(_picked_links(context))

    def execute(self, context):
        gone = 0
        for name in {n for n, _p in flat.selected}:
            obj = context.scene.objects.get(name)
            if obj is not None:
                gone += mirror.unlink(obj, [p for n, p in flat.selected if n == name])
        flat.touch()
        self.report({"INFO"}, f"{gone} mirror link{'s' * (gone != 1)} removed")
        return {"FINISHED"}


def _picked_links(context):
    out = []
    for name in {n for n, _p in flat.selected}:
        obj = context.scene.objects.get(name)
        if obj is not None and mirror.LINKS in obj:
            mine = {p for n, p in flat.selected if n == name}
            out += [(name, k) for k in mirror.links_of(obj) if mine & {k.a, k.b}]
    return out


def draw_menu(layout, context, edge=True):
    """For the right mouse button: what the mouse was on is in ``pointed``."""
    if edge and pointed.get("edge") is not None:
        op = layout.operator("stitcher.unfold", icon="MOD_MIRROR")
        op.name, op.pattern = pointed["name"], pointed["pattern"]
        op.border, op.edge = pointed["border"], pointed["edge"]
    op = layout.operator("stitcher.symmetrize", icon="ARROW_LEFTRIGHT")
    if pointed:
        op.name, op.pattern, op.place = pointed["name"], pointed["pattern"], pointed["place"]
    if _picked_links(context):
        layout.operator("stitcher.unlink_patterns", icon="UNLINKED")


def draw_buttons(layout, context):
    """For the panel: works on what is picked."""
    row = layout.row(align=True)
    row.scale_y = 1.3
    row.operator("stitcher.symmetrize", icon="MOD_MIRROR")
    links = _picked_links(context)
    if links:
        row.operator("stitcher.unlink_patterns", text="", icon="UNLINKED")
        garments = flat.sheet()
        for name, k in links[:3]:
            g = garments.get(name)
            if g is not None and max(k.a, k.b) < len(g.names):
                text = f"{g.names[k.a]}: halves linked" if k.a == k.b else f"{g.names[k.a]} and {g.names[k.b]} linked"
                layout.label(text=text, icon="LINKED")
    else:
        layout.label(text="Unfold: right-click a straight edge", icon="INFO")


classes = (STITCHER_OT_unfold, STITCHER_OT_symmetrize, STITCHER_OT_unlink_patterns)


def register():
    safe_register_classes(classes)


def unregister():
    pointed.clear()
    safe_unregister_classes(classes)
