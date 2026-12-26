"""
Prepare an imported MD garment for pattern-based retopology.

Builds the *flat pattern mesh* that "RetopoPlanes"-style geometry-nodes
tools (3DtoPatterns output contract) expect, directly from what the MD
project already tells us — true-size 2D layout, draped 3D positions and
the exact sewing — instead of reverse-engineering them from UVs:

point attrs : 3DPosition, PatternID, PatternCenter, SRCVertexID,
              SRCOpenSeams, PointGuideBool, SRCPartID, SRCClothParts,
              SimplifyOn
edge attrs  : SRCEdgesID, SRCPartsBorders
corner attr : UVMap (== flat xy)
"""

import math
import os

import bpy
from bpy.props import BoolProperty, FloatProperty

from ..reg import safe_register_classes, safe_unregister_classes


def _project_for(context):
    from .. import md_link
    props = context.scene.stitcher
    path = bpy.path.abspath(props.md_project_path) if props.md_project_path else ""
    if path and os.path.isfile(path):
        return path
    return md_link.find_md_project(bpy.data.filepath)


def _layout_of(obj, n):
    import numpy as np
    me = obj.data
    a = me.attributes.get("md_layout")
    if a is not None:
        buf = np.empty(n * 3, np.float32)
        a.data.foreach_get("vector", buf)
        return buf.reshape(-1, 3)[:, :2].astype(np.float64)
    # Older imports: only normalised UVs exist — no true scale available.
    return None


def _shelf_pack(bmin, bmax, gap):
    """Place bboxes on shelves; returns per-pattern (dx, dy) translation."""
    import numpy as np
    k = len(bmin)
    size = bmax - bmin
    total = float((size[:, 0] + gap) @ (size[:, 1] + gap)) if False else float(
        np.sum((size[:, 0] + gap) * (size[:, 1] + gap)))
    width = max(math.sqrt(total) * 1.15, float(size[:, 0].max()) + gap)
    order = np.argsort(-size[:, 1])
    off = np.zeros((k, 2))
    x = y = rowh = 0.0
    for i in order:
        if x > 0 and x + size[i, 0] > width:
            x = 0.0
            y += rowh + gap
            rowh = 0.0
        off[i] = (x, y) - bmin[i]
        x += size[i, 0] + gap
        rowh = max(rowh, size[i, 1])
    return off


def _mesh_arrays(obj):
    import numpy as np
    me = obj.data
    n = len(me.vertices)
    L = _layout_of(obj, n)
    if L is None:
        raise RuntimeError("Re-import the garment with this version of Stitcher "
                           "(no flat layout stored on the mesh).")
    P3 = np.empty(n * 3, np.float64)
    me.vertices.foreach_get("co", P3)
    P3 = P3.reshape(-1, 3)
    nf = len(me.polygons)
    F = np.empty(nf * 3, np.int64)
    me.polygons.foreach_get("vertices", F)
    return n, L, P3, F.reshape(-1, 3)


def _face_int(obj, name, default=0):
    import numpy as np
    me = obj.data
    a = me.attributes.get(name)
    if a is None or a.domain != "FACE":
        return None
    v = np.empty(len(me.polygons), np.int32)
    a.data.foreach_get("value", v)
    return v


def _pattern_ids(obj, n, F):
    """Per-vertex pattern id. Prefers the md_pattern FACE attribute (survives
    splitting the mesh); falls back to the stored vertex-block origins."""
    import numpy as np
    fpat = _face_int(obj, "md_pattern")
    if fpat is not None:
        pid = np.full(n, -1, np.int64)
        pid[F.reshape(-1)] = np.repeat(fpat, 3)
        pid[pid < 0] = 0
        return pid, int(fpat.max()) + 1 if len(fpat) else 1
    origins = np.array(list(obj.get("md_pattern_origins", [0])), np.int64)
    return np.searchsorted(origins, np.arange(n), side="right") - 1, len(origins)


def read_seam_pairs(obj, project, P3):
    """Exact MD seams as oriented, 3D-coincident vertex pairs [(v0, v1), ...]."""
    import numpy as np
    from .. import md_link
    tol = 0.005 * float(np.linalg.norm(P3.max(0) - P3.min(0)))
    seams = md_link.parse_seam_pairs(project)
    mapped, total = md_link.map_seams_to_mesh(obj, seams)
    pairs = []
    for v0, v1, _score in mapped:
        v0 = np.asarray(v0, np.int64)
        v1 = np.asarray(v1, np.int64)
        if len(v0) != len(v1) or len(v0) == 0:
            continue
        d_fwd = np.linalg.norm(P3[v0] - P3[v1], axis=1).sum()
        d_rev = np.linalg.norm(P3[v0] - P3[v1[::-1]], axis=1).sum()
        if d_rev < d_fwd:
            v1 = v1[::-1]
        # never weld vertices that are not actually coincident in 3D
        close = np.linalg.norm(P3[v0] - P3[v1], axis=1) <= tol
        pairs.append((v0[close], v1[close]))
    return pairs, len(mapped), total


def weld_from_pairs(n, pairs, vgarment=None):
    """Union-find weld ids. With vgarment, only pairs inside one garment join."""
    import numpy as np
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for v0, v1 in pairs:
        if vgarment is not None:
            ok = vgarment[v0] == vgarment[v1]
            v0, v1 = v0[ok], v1[ok]
        for a, b in zip(v0, v1):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    root = np.array([find(i) for i in range(n)])
    return np.unique(root, return_inverse=True)[1]


def pattern_links(pid, weld, npat):
    """{(pa, pb): number of welded vertices shared} between patterns."""
    import numpy as np
    mem = {}
    for w, p in zip(weld.tolist(), pid.tolist()):
        mem.setdefault(w, set()).add(p)
    links = {}
    for ps in mem.values():
        if len(ps) > 1:
            ps = sorted(ps)
            for a in range(len(ps)):
                for b in range(a + 1, len(ps)):
                    links[(ps[a], ps[b])] = links.get((ps[a], ps[b]), 0) + 1
    return links


def detect_garments(links, npat, present=None, ratio=0.15):
    """Group patterns into garments from seam-link strength.

    Clusters merge when the weld count between them is a meaningful share of
    their internal strength — so a few stray links between two copies or two
    garments do not fuse them, while small real pieces (plackets) still join.
    Returns (garment id per pattern, ignored weak links [(pa, pb, count)])."""
    parent = list(range(npat))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    active = set(range(npat)) if present is None else set(present)
    changed = True
    while changed:
        changed = False
        inter, intra = {}, {}
        for (a, b), w in links.items():
            if a not in active or b not in active:
                continue
            ra, rb = find(a), find(b)
            if ra == rb:
                intra[ra] = intra.get(ra, 0) + w
            else:
                k = (min(ra, rb), max(ra, rb))
                inter[k] = inter.get(k, 0) + w
        for (ra, rb), w in sorted(inter.items(), key=lambda kv: -kv[1]):
            if find(ra) == find(rb):
                continue
            sa, sb = intra.get(ra, 0), intra.get(rb, 0)
            if w >= max(2, ratio * min(sa, sb)):
                parent[rb] = ra
                changed = True
                break
    roots = sorted({find(p) for p in active})
    gid = {r: i for i, r in enumerate(roots)}
    out = [0] * npat
    for p in active:
        out[p] = gid[find(p)]
    weak = [(a, b, w) for (a, b), w in links.items()
            if a in active and b in active and out[a] != out[b]]
    return out, weak


def merge_fragments(garment, links, pid, P3, min_strength=40):
    """Attach tiny, barely-sewn clusters (unmapped seams leave pieces
    isolated) to the nearest substantial garment instead of splitting them."""
    import numpy as np
    garment = list(garment)
    ng = max(garment) + 1
    present = sorted(set(pid.tolist()))
    strength = [0] * ng
    for (a, b), w in links.items():
        if garment[a] == garment[b]:
            strength[garment[a]] += w
    big = [g for g in range(ng) if strength[g] >= min_strength]
    small = [g for g in range(ng) if strength[g] < min_strength
             and any(garment[p] == g for p in present)]
    if not big:
        return [0 if p in present else garment[p] for p in range(len(garment))]
    rng = np.random.default_rng(0)

    def sample(g):
        idx = np.nonzero(np.isin(pid, [p for p in present if garment[p] == g]))[0]
        if len(idx) > 300:
            idx = rng.choice(idx, 300, replace=False)
        return P3[idx]

    samples = {g: sample(g) for g in big}
    for g in small:
        pts = sample(g)
        best, bd = big[0], 1e18
        for b in big:
            d = np.linalg.norm(pts[:, None, :] - samples[b][None, :, :], axis=2).min()
            if d < bd:
                best, bd = b, d
        for p in present:
            if garment[p] == g:
                garment[p] = best
    remap = {g: i for i, g in enumerate(sorted({garment[p] for p in present}))}
    return [remap.get(garment[p], 0) if p in present else 0 for p in range(len(garment))]


def tag_garment(obj, project):
    """Compute and store seam welds + garment groups on an imported garment.

    md_weld (point int), md_garment (face int). Both survive splitting the
    mesh in edit mode, and the garment ids can be edited by the user."""
    import numpy as np
    n, L, P3, F = _mesh_arrays(obj)
    pid, npat = _pattern_ids(obj, n, F)
    pairs, nmap, total = read_seam_pairs(obj, project, P3)
    weld0 = weld_from_pairs(n, pairs)
    present = sorted(set(pid.tolist()))
    links = pattern_links(pid, weld0, npat)
    garment, weak = detect_garments(links, npat, present)
    garment = np.array(merge_fragments(garment, links, pid, P3))
    weak = [(a, b, w) for a, b, w in weak if garment[a] != garment[b]]
    weld = weld_from_pairs(n, pairs, garment[pid])
    me = obj.data
    for name in ("md_weld",):
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
    wa = me.attributes.new("md_weld", "INT", "POINT")
    wa.data.foreach_set("value", weld.astype(np.int32))
    if "md_garment" in me.attributes:
        me.attributes.remove(me.attributes["md_garment"])
    ga = me.attributes.new("md_garment", "INT", "FACE")
    ga.data.foreach_set("value", garment[pid[F[:, 0]]].astype(np.int32))
    return dict(garments=int(garment.max()) + 1 if len(garment) else 1,
                weak=weak, mapped=nmap, total=total)


def analyze_garment(obj, project=None):
    """Flat layout, draped 3D, tris, pattern ids, garment groups and
    seam-weld ids of a garment (weld ids never cross garments)."""
    import numpy as np
    n, L, P3, F = _mesh_arrays(obj)
    pid, npat = _pattern_ids(obj, n, F)
    fgar = _face_int(obj, "md_garment")
    garment = np.zeros(npat, np.int64)
    if fgar is not None:
        garment[pid[F[:, 0]]] = fgar
    me = obj.data
    wa = me.attributes.get("md_weld")
    if wa is not None and wa.domain == "POINT":
        w = np.empty(n, np.int32)
        wa.data.foreach_get("value", w)
        key = w.astype(np.int64) * (int(garment.max()) + 1) + garment[pid]
        weld = np.unique(key, return_inverse=True)[1]
        mapped, total = [], 0
    else:
        if not project:
            raise RuntimeError("No MD project linked and no stored seam data.")
        pairs, nmap, total = read_seam_pairs(obj, project, P3)
        present = sorted(set(pid.tolist()))
        if fgar is None:
            lk = pattern_links(pid, weld_from_pairs(n, pairs), npat)
            garment_l, _weak = detect_garments(lk, npat, present)
            garment = np.array(merge_fragments(garment_l, lk, pid, P3))
        weld = weld_from_pairs(n, pairs, garment[pid])
        mapped = [(a, b, 0) for a, b in pairs]
    return dict(n=n, L=L, P3=P3, F=F, pid=pid, npat=npat, weld=weld,
                mapped=mapped, total=total, garment=garment)


def build_pattern_mesh(context, obj, project, repack="AUTO", gap=0.02):
    """Return (new_object, report) — the flat contract mesh for ``obj``."""
    """Return (new_object, report) — the flat contract mesh for ``obj``."""
    import numpy as np

    A = analyze_garment(obj, project)
    n, L, P3, F, pid, npat, weld = (A[k] for k in ("n", "L", "P3", "F", "pid", "npat", "weld"))
    mapped, total = A["mapped"], A["total"]
    nf = len(F)


    # --- layout: keep MD's arrangement unless patterns overlap ----------
    bmin = np.array([L[pid == k].min(0) for k in range(npat)])
    bmax = np.array([L[pid == k].max(0) for k in range(npat)])
    overlap = False
    for i in range(npat):
        for j in range(i + 1, npat):
            if (bmin[i] < bmax[j]).all() and (bmin[j] < bmax[i]).all():
                overlap = True
                break
        if overlap:
            break
    if repack == "ALWAYS" or (repack == "AUTO" and overlap):
        off = _shelf_pack(bmin, bmax, gap)
        L = L + off[pid]
        bmin = bmin + off
        bmax = bmax + off
    center = (bmin + bmax) * 0.5

    # --- edges -----------------------------------------------------------
    e_a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    e_b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    lo, hi = np.minimum(e_a, e_b), np.maximum(e_a, e_b)
    key = lo * n + hi
    ukey, cnt = np.unique(key, return_counts=True)
    boundary_keys = set(ukey[cnt == 1].tolist())
    # welded identity of each boundary edge
    wa, wb = weld[ukey // n], weld[ukey % n]
    wk = np.minimum(wa, wb) * (weld.max() + 1) + np.maximum(wa, wb)
    uw, wid = np.unique(wk, return_inverse=True)
    edge_id = dict(zip(ukey.tolist(), wid.tolist()))
    is_bnd = cnt == 1
    wcount = np.bincount(wid[is_bnd], minlength=len(uw))
    seam_edge = {k: wcount[edge_id[k]] > 1 for k in boundary_keys}

    # per-vertex boundary neighbours
    nbrs = {}
    for k in boundary_keys:
        a, b = divmod(k, n)
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)

    open_seam = np.zeros(n, bool)
    guide = np.zeros(n, bool)
    for v, nb in nbrs.items():
        st = []
        for u in nb:
            k = min(u, v) * n + max(u, v)
            st.append(("seam", int(wid[np.searchsorted(ukey, k)])) if seam_edge[k] else ("free", 0))
        if any(s[0] == "free" for s in st):
            open_seam[v] = True
        if len(st) == 2:
            if st[0][0] != st[1][0]:
                guide[v] = True
            else:
                a, b = L[nb[0]] - L[v], L[nb[1]] - L[v]
                na, nb_ = np.linalg.norm(a), np.linalg.norm(b)
                if na > 1e-9 and nb_ > 1e-9:
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb_)))))
                    if ang < 130.0:  # sharp corner
                        guide[v] = True
        else:
            guide[v] = True

    # --- cloth parts: connected groups of welded patterns ---------------
    pparent = list(range(npat))

    def pfind(a):
        while pparent[a] != a:
            pparent[a] = pparent[pparent[a]]
            a = pparent[a]
        return a

    members = {}
    for i in range(n):
        members.setdefault(int(weld[i]), set()).add(int(pid[i]))
    for ps in members.values():
        ps = sorted(ps)
        for q in ps[1:]:
            ra, rb = pfind(ps[0]), pfind(q)
            if ra != rb:
                pparent[rb] = ra
    part_of_pat = np.array([pfind(k) for k in range(npat)])
    _, part_of_pat = np.unique(part_of_pat, return_inverse=True)
    part = part_of_pat[pid]

    # Flat faces all face +Z (3D outward-fixing may have flipped some).
    a, b, c = L[F[:, 0]], L[F[:, 1]], L[F[:, 2]]
    neg = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) < 0
    F = F.copy()
    F[neg] = F[neg][:, [0, 2, 1]]

    # --- build the object ------------------------------------------------
    flat = np.column_stack([L, np.zeros(n)])
    nm = bpy.data.meshes.new(obj.name + "_Patterns")
    nm.from_pydata(flat.tolist(), [], F.tolist())
    nm.update()
    assert len(nm.polygons) == nf

    def pset(name, typ, data, dom="POINT"):
        a = nm.attributes.new(name, typ, dom)
        data = np.asarray(data)
        if typ == "FLOAT_VECTOR":
            a.data.foreach_set("vector", data.reshape(-1).astype(np.float32))
        elif typ == "BOOLEAN":
            a.data.foreach_set("value", data.astype(bool))
        else:
            a.data.foreach_set("value", data.astype(np.int32))

    pset("3DPosition", "FLOAT_VECTOR", P3)
    pset("PatternID", "INT", pid)
    pset("PatternCenter", "FLOAT_VECTOR", np.column_stack([center[pid], np.zeros(n)]))
    pset("SRCVertexID", "INT", weld)
    pset("SRCOpenSeams", "BOOLEAN", open_seam)
    pset("PointGuideBool", "BOOLEAN", guide)
    pset("SRCPartID", "INT", part)
    pset("SRCClothParts", "INT", np.zeros(n))
    pset("SimplifyOn", "BOOLEAN", np.zeros(n, bool))

    ne = len(nm.edges)
    E = np.empty(ne * 2, np.int32)
    nm.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2).astype(np.int64)
    ek = np.minimum(E[:, 0], E[:, 1]) * n + np.maximum(E[:, 0], E[:, 1])
    idx = np.searchsorted(ukey, ek)
    pset("SRCEdgesID", "INT", wid[idx], "EDGE")
    pset("SRCPartsBorders", "BOOLEAN", is_bnd[idx] & (wcount[wid[idx]] == 1), "EDGE")

    uv = nm.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", L[F.reshape(-1)].reshape(-1).astype(np.float32))

    new = bpy.data.objects.new(obj.name + "_Patterns", nm)
    context.scene.collection.objects.link(new)
    new["stitcher_source"] = obj.name
    report = {
        "patterns": npat,
        "welded": int(len(np.unique(weld))),
        "verts": n,
        "seams_mapped": f"{len(mapped)}/{total}",
        "guides": int(guide.sum()),
        "repacked": bool(repack == "ALWAYS" or (repack == "AUTO" and overlap)),
        "parts": int(part.max()) + 1,
    }
    return new, report


def find_retopoplanes_modifier(context):
    """First scene object carrying a RetopoPlanes (not Inspector/Example) GN modifier."""
    for ob in context.scene.objects:
        for m in ob.modifiers:
            if m.type == "NODES" and m.node_group:
                nm = m.node_group.name
                if "RetopoPlanes" in nm and "Inspector" not in nm and "Example" not in nm:
                    return ob, m
    return None, None


def link_cloth_pattern(mod, pattern_obj):
    """Set the 'Cloth Pattern' object socket of a RetopoPlanes modifier."""
    ng = mod.node_group
    for item in ng.interface.items_tree:
        if getattr(item, "in_out", "") == "INPUT" and item.name.strip().lower() == "cloth pattern":
            mod[item.identifier] = pattern_obj
            return True
    return False


class STITCHER_OT_prepare_retopo(bpy.types.Operator):
    """Build a flat, seam-aware pattern mesh from the imported garment, ready for RetopoPlanes"""

    bl_idname = "stitcher.prepare_retopo"
    bl_label = "Prepare for Pattern Retopo"
    bl_options = {"REGISTER", "UNDO"}

    repack: bpy.props.EnumProperty(
        name="Layout",
        items=[("AUTO", "Auto", "Keep MD's arrangement unless patterns overlap"),
               ("ALWAYS", "Repack", "Always shelf-pack the patterns"),
               ("KEEP", "Keep", "Never move patterns")],
        default="AUTO",
    )
    gap: FloatProperty(name="Gap", default=0.02, min=0.0, unit="LENGTH")
    link_modifier: BoolProperty(
        name="Link RetopoPlanes", default=True,
        description="Set 'Cloth Pattern' on a RetopoPlanes modifier found in the scene")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and (
            "md_layout" in ob.data.attributes or "md_pattern_origins" in ob)

    def execute(self, context):
        obj = context.active_object
        project = _project_for(context)
        if not project and "md_weld" not in obj.data.attributes:
            self.report({"ERROR"}, "No MD project linked (set it in the Stitcher panel).")
            return {"CANCELLED"}
        try:
            new, rep = build_pattern_mesh(context, obj, project, self.repack, self.gap)
        except Exception as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        new.location = (obj.location.x - 3.0, obj.location.y, obj.location.z)
        for o in context.selected_objects:
            o.select_set(False)
        new.select_set(True)
        context.view_layer.objects.active = new
        msg = (f"{rep['patterns']} patterns, {rep['welded']} welded verts, "
               f"seams {rep['seams_mapped']}")
        if self.link_modifier:
            host, mod = find_retopoplanes_modifier(context)
            if mod and link_cloth_pattern(mod, new):
                msg += f" — linked to {host.name}"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


classes = (STITCHER_OT_prepare_retopo,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
