"""Free Sewing: seams of any length, drawn along the outlines.

Click where a side starts, move along the outline, click where it ends, then
do the same on the other piece. Ends can fall anywhere on an edge; the edge
is split when the sewing is made, not before.
"""

import bpy

from .. import outline, stitching
from ..drawing import sew_indicators
from ..outline import Stretch
from ..picking import pixels_from
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import NUMBER_KEYS, PairMaker, over_an_inch

GUIDE_SNAP = 14.0  # pixels


class FreeTool(PairMaker):
    """Pieces are Stretch objects, in the direction they were drawn."""

    def on_start(self, context):
        super().on_start(context)
        self.current = None
        self.typed = None  # digits while a length is being typed, in cm

    # -- state -----------------------------------------------------------

    def busy(self):
        return self.current is not None

    def drop_current(self):
        self.current = self.typed = None

    def target_length(self):
        """How much of the first side is still unmatched, or None."""
        if self.side == 0 or self.many:
            return None
        left = self.sides[0][0].length - sum(s.length for s in self.sides[1])
        return left if left > 1e-6 else None

    def guides(self):
        """Travels that would match the first side exactly, one each way."""
        target = self.target_length()
        if target is None or self.current is None:
            return []
        o, start = self.current.outline, self.current.start
        return [t for t in (target, -target) if abs(o.clamp_travel(start, t) - t) < 1e-6]

    def typed_length(self):
        try:
            return float(self.typed) / 100 if self.typed else None
        except ValueError:
            return None

    # -- display ---------------------------------------------------------

    def hint(self, context):
        if self.typed is not None:
            return f"Length: {self.typed or '_'} cm   |   Enter or click: Accept   |   Esc: Cancel"
        if self.current is None:
            text = f"Click where the {self.side_name()} side starts"
        else:
            text = (
                f"Click where the {self.side_name()} side ends   |   Type or right-click: Exact length"
                "   |   D: Other way round   |   Ctrl: No snapping"
            )
        return text + self.tail_hint()

    def show_sides(self, context):
        live = sew_indicators.live
        lines = [[s.polyline() for s in side] for side in self.sides]
        if self.current is not None and self.current.length > 0:
            lines[self.side].append(self.current.polyline())
        live["side_a"][:], live["side_b"][:] = lines
        live["guide"].clear()
        live["points"].clear()
        if self.current is None:
            live["label"].clear()
            return
        o = self.current.outline
        base = o.distance(self.current.start)
        live["guide"][:] = [
            tuple(o.point(o.position(base + t))) for t in self.guides() if t * self.current.travel >= 0
        ]
        live["points"][:] = [tuple(o.point(self.current.start)), tuple(o.point(self.current.end))]
        text, warn = f"{self.current.length * 100:.1f} cm", False
        if self.side == 1:
            gap = sum(s.length for s in self.sides[1]) + self.current.length
            gap -= sum(s.length for s in self.sides[0])
            text += f"  ({gap * 100:+.1f})"
            warn = over_an_inch(gap)
        if self.view is not None:
            self.show_label(self.view, text, warn)

    # -- input -----------------------------------------------------------

    def on_move(self, context, view, event):
        snap = not event.ctrl
        if self.current is None:
            hit = self.picker.place(view, snap=snap)
            sew_indicators.live["points"][:] = [tuple(hit[0].point(hit[1]))] if hit else []
            return
        c = self.current
        hit = self.picker.place(view, key=c.outline.key, radius=float("inf"), snap=snap)
        if hit is not None:
            c.travel = c.outline.follow(c.start, c.travel, hit[1])
            if snap:
                base = c.outline.distance(c.start)
                for t in self.guides():
                    point = c.outline.point(c.outline.position(base + t))
                    if t * c.travel > 0 and pixels_from(view, point) < GUIDE_SNAP:
                        c.travel = t
            self._apply_typed()
        self.show_sides(context)

    def _apply_typed(self):
        length = self.typed_length()
        if length and self.current is not None:
            c = self.current
            c.travel = c.outline.clamp_travel(c.start, length if c.travel >= 0 else -length)

    def on_click(self, context, view, event):
        self.view = view
        if self.current is None:
            hit = self.picker.place(view, snap=not event.ctrl)
            if hit is not None:
                self.current = Stretch(hit[0], hit[1], 0.0)
                self.show_sides(context)
            return "KEEP"
        self.on_move(context, view, event)
        self._accept(context, event.shift)
        return "KEEP"

    def _accept(self, context, shift):
        # Shorter than this and both ends would land on the same spot.
        if self.current.length < 1e-3 * self.current.outline.total:
            return
        piece, self.current, self.typed = self.current, None, None
        self.sides[self.side].append(piece)
        self.piece_added(context, shift)

    def make_pair(self, context):
        pieces = self.sides[0] + self.sides[1]
        ids = outline.add_segments(context, pieces)
        n = len(self.sides[0])
        return stitching.create_pair(
            context.scene, ids[:n], ids[n:],
            flips=([False] * n, [False] * (len(ids) - n)),
        )

    def on_escape(self, context):
        if self.typed is not None:
            self.typed = None
            self.show_sides(context)
            return True
        return super().on_escape(context)

    def on_key(self, context, event):
        if self.busy():
            if event.type == "RIGHTMOUSE":
                self.typed = ""
                return "KEEP"
            if event.type in NUMBER_KEYS and not (event.ctrl or event.alt):
                self.typed = (self.typed or "") + NUMBER_KEYS[event.type]
                self._apply_typed()
                self.show_sides(context)
                return "KEEP"
            if self.typed is not None:
                if event.type == "BACK_SPACE":
                    self.typed = self.typed[:-1]
                    self._apply_typed()
                    self.show_sides(context)
                    return "KEEP"
                if event.type in {"RET", "NUMPAD_ENTER"}:
                    if self.typed_length():
                        self._accept(context, event.shift)
                    else:
                        self.typed = None
                    return "KEEP"
            if event.type == "D" and self.current.outline.closed and self.current.travel:
                c = self.current
                c.travel -= c.outline.total if c.travel > 0 else -c.outline.total
                self._apply_typed()
                self.show_sides(context)
                return "KEEP"
        return self.on_ctrl_b(context, event) or super().on_key(context, event)


class STITCHER_OT_free_sewing(FreeTool, bpy.types.Operator):
    """Sew any stretch of an outline to any other. Hold Shift to sew it to several (N)"""

    bl_idname = "stitcher.free_sewing"
    bl_label = "Free Sewing"
    bl_options = {"REGISTER", "UNDO"}


class STITCHER_OT_free_sewing_many(FreeTool, bpy.types.Operator):
    """Draw several stretches, press Enter, then draw the ones they are sewn to"""

    bl_idname = "stitcher.free_sewing_many"
    bl_label = "M:N Free Sewing"
    bl_options = {"REGISTER", "UNDO"}

    many = True


classes = (STITCHER_OT_free_sewing, STITCHER_OT_free_sewing_many)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
