"""
Pattern Export — print the garment's MD pattern pieces as a PDF.

Pieces are taken from the true flat pattern layout stored on the imported
garment (or, for meshes without it, from UV islands scaled by their real 3D
area), so they print at real size: cut them out for sewing or paper craft.
A scale percentage makes smaller or larger copies, and every page carries a
10 cm check bar so the print scale can be verified.

Only the Python standard library + Blender are used; the PDF is written by hand.
"""

import math
import os

import bpy
from ..reg import safe_register_classes, safe_unregister_classes
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

PT_PER_MM = 72.0 / 25.4


# ---------------------------------------------------------------------------
# PDF writer (minimal, no dependencies)
# ---------------------------------------------------------------------------

class SimplePDF:
    """Minimal PDF writer for vector line art. Units are PDF points (1/72 in)."""

    def __init__(self, page_w, page_h):
        self.page_w = page_w
        self.page_h = page_h
        self.pages = []
        self._current = []
        self._open = False

    def new_page(self):
        if self._open:
            self.pages.append("\n".join(self._current))
        self._current = []
        self._open = True

    def finish(self):
        if self._open:
            self.pages.append("\n".join(self._current))
        self._current, self._open = [], False

    def clip_rect(self, x, y, w, h):
        self._current.append(f"q {x:.2f} {y:.2f} {w:.2f} {h:.2f} re W n")

    def end_clip(self):
        self._current.append("Q")

    def line_width(self, w):
        self._current.append(f"{w:.2f} w")

    def stroke_color(self, r, g, b):
        self._current.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def dash(self, on=None, off=None):
        self._current.append(f"[{on:.1f} {off:.1f}] 0 d" if on else "[] 0 d")

    def polyline(self, pts, close=False):
        if len(pts) < 2:
            return
        c = self._current
        c.append(f"{pts[0][0]:.2f} {pts[0][1]:.2f} m")
        for x, y in pts[1:]:
            c.append(f"{x:.2f} {y:.2f} l")
        c.append("s" if close else "S")

    def line(self, x1, y1, x2, y2):
        self.polyline([(x1, y1), (x2, y2)])

    def text(self, x, y, s, size=8, gray=0.0):
        safe = s.encode("latin-1", "replace").decode("latin-1")
        safe = safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self._current += ["BT", f"{gray:.2f} g", f"/F1 {size:.1f} Tf", f"{x:.2f} {y:.2f} Td",
                          f"({safe}) Tj", "ET"]

    def save(self, filepath):
        self.finish()
        objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
                "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
        kids = []
        for content in self.pages:
            data = content.encode("latin-1")
            objs.append(f"<< /Length {len(data)} >>\nstream\n{content}\nendstream")
            cid = len(objs)
            objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.page_w:.2f} {self.page_h:.2f}] "
                        f"/Contents {cid} 0 R /Resources << /Font << /F1 3 0 R >> >> >>")
            kids.append(f"{len(objs)} 0 R")
        objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
        with open(filepath, "wb") as f:
            f.write(b"%PDF-1.4\n")
            offs = []
            for i, o in enumerate(objs):
                offs.append(f.tell())
                f.write(f"{i + 1} 0 obj\n{o}\nendobj\n".encode("latin-1"))
            xs = f.tell()
            f.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
            for off in offs:
                f.write(f"{off:010d} 00000 n \n".encode())
            f.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xs}\n%%EOF\n".encode())


# ---------------------------------------------------------------------------
# Piece extraction (all lengths in millimetres, y up)
# ---------------------------------------------------------------------------

def _unit_mm(context):
    return 1000.0 * context.scene.unit_settings.scale_length


def _pieces_from_layout(obj, mm):
    """Pieces from the stored flat pattern layout. Returns list of dicts."""
    import numpy as np
    from . import retopo_prep as rp
    from .retopo_native import _outer_loop
    n, L, _P3, F = rp._mesh_arrays(obj)
    pid = rp._face_int(obj, "md_pattern")
    if pid is None:
        raise RuntimeError("No pattern data on this mesh.")
    gar = rp._face_int(obj, "md_garment")
    wa = obj.data.attributes.get("md_weld")
    weld = np.arange(n)
    if wa is not None:
        buf = np.empty(n, np.int32)
        wa.data.foreach_get("value", buf)
        weld = buf
    names = list(obj.get("md_pattern_names", []))
    out = []
    fp = pid[:len(F)]
    for p in np.unique(fp):
        Fp = F[fp == p]
        res = _outer_loop(Fp, L, want_all=True)
        if res is None:
            continue
        outer, holes = res
        out.append(dict(
            name=names[p] if p < len(names) else f"Pattern {p}",
            garment=int(gar[np.nonzero(fp == p)[0][0]]) if gar is not None else 0,
            outer=(L[outer] * mm), holes=[L[h] * mm for h in holes],
            weld=weld[outer], obj=obj.name, pattern=int(p)))
    return out


def _seam_runs(pieces):
    """Shared-edge runs between patterns: [(piece idx, mid point, tangent, label)]."""
    edge_users = {}
    for pi, pc in enumerate(pieces):
        w = pc["weld"]
        if w is None:
            continue
        m = len(w)
        for i in range(m):
            a, b = int(w[i]), int(w[(i + 1) % m])
            edge_users.setdefault((min(a, b), max(a, b)), set()).add(pi)
    marks = {}
    runs = []
    for pi, pc in enumerate(pieces):
        w = pc["weld"]
        if w is None:
            continue
        m = len(w)
        shared = []
        for i in range(m):
            a, b = int(w[i]), int(w[(i + 1) % m])
            shared.append(len(edge_users[(min(a, b), max(a, b))]) > 1)
        if not any(shared) or all(shared):
            continue
        start = next(i for i in range(m) if shared[i] and not shared[i - 1])
        i, seen = start, 0
        while seen < m:
            if shared[i % m]:
                run = []
                while shared[i % m] and seen < m:
                    run.append(i % m)
                    i += 1
                    seen += 1
                key = min(min(int(w[j]), int(w[(j + 1) % m])) for j in run) * 100003 + len(run)
                runs.append((pi, run, key))
            else:
                i += 1
                seen += 1
    # number seams by key so both sides share a label
    labels = {}
    for _pi, _run, key in sorted(runs, key=lambda r: r[2]):
        labels.setdefault(key, len(labels) + 1)
    res = []
    for pi, run, key in runs:
        pc = pieces[pi]
        pts = pc["outer"]
        mid = run[len(run) // 2]
        p0, p1 = pts[mid], pts[(mid + 1) % len(pts)]
        res.append((pi, (p0 + p1) * 0.5, p1 - p0, labels[key]))
    return res


def _offset_polygon(pts, d):
    """Offset a closed polygon outward by d (miter, clamped). pts is (n,2)."""
    import numpy as np
    n = len(pts)
    area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    sgn = 1.0 if area > 0 else -1.0
    e = np.roll(pts, -1, 0) - pts
    ln = np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    nrm = np.stack([e[:, 1], -e[:, 0]], 1) / ln * sgn          # outward normals
    nin = np.roll(nrm, 1, 0)
    bis = nrm + nin
    bl = np.maximum(np.linalg.norm(bis, axis=1, keepdims=True), 1e-9)
    bis = bis / bl
    cosh = np.clip((bis * nrm).sum(1, keepdims=True), 0.35, 1.0)
    return pts + bis * d / cosh


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _draw_piece(pdf, pc, T, o, show_labels, show_grain, sa_mm, scale, rot):
    """Draw one piece. T maps piece-local mm -> page points (callable)."""
    import numpy as np
    pdf.dash()
    pdf.stroke_color(0, 0, 0)
    pdf.line_width(0.9)
    pdf.polyline([T(p) for p in pc["outer"]], close=True)
    for h in pc["holes"]:
        pdf.polyline([T(p) for p in h], close=True)
    if sa_mm > 0:
        pdf.stroke_color(0.45, 0.45, 0.45)
        pdf.line_width(0.5)
        pdf.dash(4, 3)
        pdf.polyline([T(p) for p in _offset_polygon(pc["outer"], sa_mm / scale)], close=True)
        pdf.dash()
    mn, mx = pc["outer"].min(0), pc["outer"].max(0)
    c = (mn + mx) * 0.5
    if show_grain:
        h = (mx[1] - mn[1]) * 0.5
        a = (c[0], c[1] - h * 0.55)
        b = (c[0], c[1] + h * 0.55)
        pdf.stroke_color(0.25, 0.25, 0.25)
        pdf.line_width(0.6)
        ta, tb = T(a), T(b)
        pdf.line(ta[0], ta[1], tb[0], tb[1])
        for sgn, tip in ((1, tb), (-1, ta)):
            dx, dy = (tb[0] - ta[0]), (tb[1] - ta[1])
            ln = math.hypot(dx, dy) or 1.0
            ux, uy = dx / ln * sgn, dy / ln * sgn
            px, py = -uy, ux
            k = 5.0
            pdf.polyline([(tip[0] - ux * k + px * k * 0.45, tip[1] - uy * k + py * k * 0.45),
                          tip,
                          (tip[0] - ux * k - px * k * 0.45, tip[1] - uy * k - py * k * 0.45)])
    if show_labels:
        w_cm = (mx[0] - mn[0]) / 10.0          # real piece size, whatever the print scale
        h_cm = (mx[1] - mn[1]) / 10.0
        tc = T(c)
        wpt = (mx[0] - mn[0]) * scale * PT_PER_MM
        fs = max(4.5, min(9.0, wpt / (len(pc["name"]) * 0.58 + 1)))
        pdf.text(tc[0] + 6, tc[1], pc["name"], fs, 0.1)
        pdf.text(tc[0] + 6, tc[1] - fs - 1, f"{w_cm:.1f} x {h_cm:.1f} cm", max(4.0, fs - 2), 0.4)


def _draw_seam_marks(pdf, marks, pieces, T_of, scale):
    import numpy as np
    pdf.dash()
    for pi, mid, tang, label in marks:
        T = T_of.get(pi)
        if T is None:
            continue
        t = tang / (np.linalg.norm(tang) + 1e-12)
        nrm = np.array([-t[1], t[0]])
        k = 4.0 / (scale * PT_PER_MM)
        ta, tb = T(mid - nrm * k), T(mid + nrm * k)
        pdf.stroke_color(0.85, 0.2, 0.1)
        pdf.line_width(0.7)
        pdf.line(ta[0], ta[1], tb[0], tb[1])
        tt = T(mid + nrm * k * 1.8)
        pdf.text(tt[0], tt[1], f"S{label}", 6.5, 0.0)


def _draw_footer(pdf, pw, margin_pt, text):
    """Scale check bar (10 cm) + info line."""
    y = margin_pt * 0.5
    x0 = margin_pt
    pdf.dash()
    pdf.stroke_color(0, 0, 0)
    pdf.line_width(0.6)
    pdf.line(x0, y + 4, x0 + 100 * PT_PER_MM, y + 4)
    for i in range(11):
        h = 5 if i % 5 == 0 else 3
        pdf.line(x0 + i * 10 * PT_PER_MM, y + 4, x0 + i * 10 * PT_PER_MM, y + 4 + h)
    pdf.text(x0 + 105 * PT_PER_MM, y + 2, "<- calibration bar: must measure exactly 10 cm. Print at Actual Size / 100%, not Fit to Page", 5.5, 0.35)
    pdf.text(x0, y - 6, text, 6.5, 0.3)


def _page_bins(rects, uw, uh, rotate):
    from .uv_pack import _MaxRects
    pages = []
    todo = sorted(rects, key=lambda r: -max(r[1], r[2]))
    while todo:
        bin_ = _MaxRects(int(uw), int(uh))
        placed, left = {}, []
        for key, w, h in todo:
            hit = bin_.insert(int(math.ceil(w)), int(math.ceil(h)), rotate, 0)
            if hit is None:
                left.append((key, w, h))
            else:
                placed[key] = hit
        if not placed:
            break
        pages.append(placed)
        todo = left
    return pages, todo


class STITCHER_OT_export_uv_patterns(bpy.types.Operator, ExportHelper):
    """Export the garment's pattern pieces as a printable PDF (real size or scaled)"""

    bl_idname = "stitcher.export_uv_patterns"
    bl_label = "Export Patterns to PDF"
    bl_options = {"REGISTER"}

    filename_ext = ".pdf"
    filter_glob: StringProperty(default="*.pdf", options={"HIDDEN"})

    scale_mode: EnumProperty(
        name="Scale", default="REAL",
        items=[("REAL", "Scale %", "100% = real size; pieces larger than a page are tiled"),
               ("FIT", "Fit All on One Page", "Shrink everything to fit a single page")])
    scale_percent: FloatProperty(
        name="Scale %", default=100.0, min=1.0, soft_max=400.0, max=2000.0,
        description="100 = real size (cut-out sewing pattern); 50 = half size; 200 = double")
    page_size: EnumProperty(
        name="Page", default="A4",
        items=[("A4", "A4", ""), ("LETTER", "US Letter", ""), ("A3", "A3", ""),
               ("A2", "A2", ""), ("A1", "A1", ""), ("A0", "A0", "")])
    margin_mm: FloatProperty(name="Margin (mm)", default=10.0, min=3.0, max=50.0)
    seam_allowance_mm: FloatProperty(
        name="Seam Allowance (mm)", default=0.0, min=0.0, max=50.0,
        description="Draw a dashed cutting line this far outside each piece (0 = off)")
    rotate: BoolProperty(
        name="Allow Rotation", default=False,
        description="Rotate pieces 90° to save paper (grain arrows are still drawn on each piece)")
    show_labels: BoolProperty(name="Piece Names & Sizes", default=True)
    show_grain: BoolProperty(name="Grain Lines", default=True)
    show_seam_ids: BoolProperty(
        name="Seam Matching Marks", default=True,
        description="Number the seams shared by two pieces (S1, S2, ...) so they can be matched")
    garment_pages: BoolProperty(
        name="Separate Pages per Garment", default=True)
    overlap_mm: FloatProperty(name="Tile Overlap (mm)", default=10.0, min=0.0, max=40.0)

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" for o in context.selected_objects)

    def execute(self, context):
        mm = _unit_mm(context)
        sizes = {"A4": (210, 297), "LETTER": (215.9, 279.4), "A3": (297, 420),
                 "A2": (420, 594), "A1": (594, 841), "A0": (841, 1189)}
        pw_mm, ph_mm = sizes[self.page_size]
        pw, ph = pw_mm * PT_PER_MM, ph_mm * PT_PER_MM
        mg = self.margin_mm * PT_PER_MM
        uw, uh = pw - 2 * mg, ph - 2 * mg - 14

        pieces, seen = [], set()
        for ob in context.selected_objects:
            if ob.type != "MESH":
                continue
            src = bpy.data.objects.get(ob.get("stitcher_source", "")) or ob
            if src.name in seen:
                continue
            seen.add(src.name)
            try:
                if "md_layout" in src.data.attributes and "md_pattern" in src.data.attributes:
                    pieces += _pieces_from_layout(src, mm)
                else:
                    self.report({"WARNING"}, f"{ob.name}: no pattern layout stored - "
                                             "import it with Stitcher's Import MD Garment")
            except Exception as ex:
                self.report({"ERROR"}, str(ex))
                return {"CANCELLED"}
        if not pieces:
            self.report({"WARNING"}, "No pattern pieces found on the selection")
            return {"CANCELLED"}

        pdf = SimplePDF(pw, ph)
        # --- groups of pieces that share pages --------------------------------
        groups = {}
        for i, pc in enumerate(pieces):
            groups.setdefault((pc["obj"], pc["garment"]) if self.garment_pages else 0, []).append(i)
        marks_all = _seam_runs(pieces) if self.show_seam_ids else []
        npages = 0
        for gk, idxs in groups.items():
            scale = self.scale_percent / 100.0
            gname = pieces[idxs[0]]["obj"] + (f" / garment {pieces[idxs[0]]['garment'] + 1}"
                                              if self.garment_pages else "")
            # piece bbox (mm), shifted to origin
            info = {}
            for i in idxs:
                o = pieces[i]["outer"]
                mn, mx = o.min(0), o.max(0)
                info[i] = (mn, mx - mn)
            if self.scale_mode == "FIT":
                lo, hi = 0.005, 1.0
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    rr = [(i, info[i][1][0] * mid * PT_PER_MM + 14, info[i][1][1] * mid * PT_PER_MM + 14)
                          for i in idxs]
                    pg, left = _page_bins(rr, uw, uh, self.rotate)
                    if len(pg) == 1 and not left:
                        lo = mid
                    else:
                        hi = mid
                scale = lo
            rects, big = [], []
            for i in idxs:
                w = info[i][1][0] * scale * PT_PER_MM + 14
                h = info[i][1][1] * scale * PT_PER_MM + 14
                (big if (w > uw or h > uh) and not (self.rotate and h <= uw and w <= uh) else rects
                 ).append((i, w, h))
            pages, left = _page_bins(rects, uw, uh, self.rotate)
            big += left
            footer = f"Stitcher pattern | {gname} | scale {scale * 100:.0f}%"
            for pg in pages:
                pdf.new_page()
                npages += 1
                T_of = {}
                for i, (x, y, rw, rh, rot) in pg.items():
                    mn, size = info[i]
                    ox, oy = mg + x + 7, mg + 14 + y + 7

                    def T(p, mn=mn, size=size, ox=ox, oy=oy, rot=rot, s=scale):
                        px = (p[0] - mn[0]) * s * PT_PER_MM
                        py = (p[1] - mn[1]) * s * PT_PER_MM
                        if rot:
                            px, py = size[1] * s * PT_PER_MM - py, px
                        return (ox + px, oy + py)
                    T_of[i] = T
                    _draw_piece(pdf, pieces[i], T, None, self.show_labels, self.show_grain,
                                self.seam_allowance_mm, scale, rot)
                _draw_seam_marks(pdf, [m for m in marks_all if m[0] in T_of], pieces, T_of, scale)
                _draw_footer(pdf, pw, mg, f"{footer} | page {npages}")
            for i, _w, _h in big:      # oversize pieces: tile across pages
                npages = self._tile(pdf, pieces[i], info[i], scale, uw, uh, mg, pw, ph, npages,
                                    footer, [m for m in marks_all if m[0] == i], i)
        pdf.save(self.filepath)
        self.report({"INFO"}, f"Exported {len(pieces)} piece(s) on {npages} page(s) to "
                              f"{os.path.basename(self.filepath)}")
        return {"FINISHED"}

    def _tile(self, pdf, pc, inf, scale, uw, uh, mg, pw, ph, npages, footer, marks, idx):
        mn, size = inf
        tw = size[0] * scale * PT_PER_MM
        th = size[1] * scale * PT_PER_MM
        ov = self.overlap_mm * PT_PER_MM
        stepx, stepy = max(uw - ov, 10), max(uh - ov, 10)
        cols = max(1, math.ceil((tw - ov) / stepx))
        rows = max(1, math.ceil((th - ov) / stepy))
        for r in range(rows):
            for c in range(cols):
                pdf.new_page()
                npages += 1
                vx, vy = c * stepx, (rows - 1 - r) * stepy   # top row first

                def T(p, mn=mn, vx=vx, vy=vy, s=scale):
                    return (mg + (p[0] - mn[0]) * s * PT_PER_MM - vx,
                            mg + 14 + (p[1] - mn[1]) * s * PT_PER_MM - vy)
                pdf.clip_rect(mg, mg + 14, uw, uh)
                _draw_piece(pdf, pc, T, None, self.show_labels, self.show_grain,
                            self.seam_allowance_mm, scale, False)
                _draw_seam_marks(pdf, marks, [pc], {idx: T}, scale)
                pdf.end_clip()
                pdf.stroke_color(0.6, 0.6, 0.6)
                pdf.line_width(0.4)
                pdf.dash(2, 2)
                pdf.polyline([(mg, mg + 14), (mg + uw, mg + 14), (mg + uw, mg + 14 + uh), (mg, mg + 14 + uh)],
                             close=True)
                pdf.dash()
                pdf.text(mg, ph - mg + 2, f"{pc['name']} - tile row {r + 1}/{rows}, column {c + 1}/{cols} "
                                          f"(overlap {self.overlap_mm:.0f} mm; join along the dashed frame)", 7.5, 0.3)
                _draw_footer(pdf, pw, mg, f"{footer} | page {npages}")
        return npages


# Panel integration
class STITCHER_PT_export(bpy.types.Panel):
    """Export tools."""

    bl_label = "Export"
    bl_idname = "STITCHER_PT_export"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        self.layout.operator("stitcher.export_uv_patterns", text="Export Patterns to PDF", icon="FILE")


classes = (STITCHER_OT_export_uv_patterns, STITCHER_PT_export)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
