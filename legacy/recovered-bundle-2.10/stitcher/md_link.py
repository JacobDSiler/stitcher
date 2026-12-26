"""
MD Link — read TRUE sewing intent from Marvelous Designer project files.

MD's .zprj is a zip containing a .zpac (also a zip) containing a .pac —
CLO's tagged binary serialization. Sewing is stored as SeamLinePair
records; each side carries an ``arrMeshPointIndex`` array: the exact,
ordered mesh point indices of that seam line. No geometric inference
needed — this is what the artist actually sewed.

The only unknown is the index offset: seam indices are pattern-local,
while the exported OBJ concatenates patterns into one vertex stream. The
bridge below brute-forces each seam line's offset against the imported
mesh and SELF-VALIDATES geometrically: a correct offset produces a
connected boundary polyline whose partner line lies within a few edge
lengths. If validation fails (different export than the project, edited
mesh, wrong file), the caller falls back to geometric discovery.
"""

import io
import os
import re
import struct
import zipfile

from mathutils import Vector


# ---------------------------------------------------------------------------
# Locating the project file
# ---------------------------------------------------------------------------


def find_md_project(blend_filepath, extra_dirs=()):
    """Find a .zprj/.zpac next to the .blend (and any extra directories).

    Returns the newest matching path, or None.
    """
    candidates = []
    dirs = []
    if blend_filepath:
        dirs.append(os.path.dirname(blend_filepath))
    dirs.extend(d for d in extra_dirs if d)

    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            for name in os.listdir(d):
                if name.lower().endswith((".zprj", ".zpac")):
                    p = os.path.join(d, name)
                    candidates.append((os.path.getmtime(p), p))
        except OSError:
            continue

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


# ---------------------------------------------------------------------------
# Parsing the pac serialization (targeted, not a full parser)
# ---------------------------------------------------------------------------


def _read_pac_bytes(path):
    """Extract the .pac payload from a .zprj or .zpac (or raw .pac)."""
    low = path.lower()
    data = open(path, "rb").read()

    def _inner_pac(zip_bytes):
        # CLO/MD .zpac files from some versions (e.g. MD Personal 9) have a
        # proprietary header before the ZIP data begins.  Scan forward to the
        # first PK local-file signature so zipfile can open it correctly.
        pk = zip_bytes.find(b"PK\x03\x04")
        if pk > 0:
            zip_bytes = zip_bytes[pk:]
        z = zipfile.ZipFile(io.BytesIO(zip_bytes))
        pacs = [n for n in z.namelist() if n.lower().endswith(".pac")]
        zpacs = [n for n in z.namelist() if n.lower().endswith(".zpac")]
        if pacs:
            return z.read(pacs[0])
        if zpacs:
            return _inner_pac(z.read(zpacs[0]))
        return None

    if low.endswith(".pac"):
        return data
    return _inner_pac(data)


def parse_seam_pairs(path):
    """Extract sewing definitions from an MD project/garment file.

    Returns a list of seam pair dicts:
        {"side0": {"indices": [...], "ratio_start": f, "ratio_end": f},
         "side1": {...}}
    where indices are ORDERED pattern-local mesh point indices.
    """
    pac = _read_pac_bytes(path)
    if not pac:
        return []

    pairs = []
    # Each listSeamLinePair entry contains mapSeamLine0 ... mapSeamLine1 ...
    # and each seam line contains one arrMeshPointIndex array.
    # Walk mapSeamLine0/1 markers in order and take the first
    # arrMeshPointIndex + fRatio values after each marker.
    markers = sorted(
        [(m.start(), 0) for m in re.finditer(rb"mapSeamLine0", pac)]
        + [(m.start(), 1) for m in re.finditer(rb"mapSeamLine1", pac)]
    )

    def _read_side(start, end):
        chunk = pac[start:end]
        side = {"indices": [], "ratio_start": 0.0, "ratio_end": 1.0}

        m = re.search(rb"fRatioStart", chunk)
        if m:
            side["ratio_start"] = struct.unpack_from("<f", chunk, m.end())[0]
        m = re.search(rb"fRatioEnd", chunk)
        if m:
            side["ratio_end"] = struct.unpack_from("<f", chunk, m.end())[0]

        m = re.search(rb"arrMeshPointIndex", chunk)
        if m:
            off = m.end()
            count = struct.unpack_from("<I", chunk, off)[0]
            off += 4
            # one type/size tag byte observed after the count
            tag = chunk[off]
            off += 1
            if 0 < count < 2_000_000 and tag in (4, 5):
                if off + 4 * count <= len(chunk):
                    side["indices"] = list(
                        struct.unpack_from(f"<{count}I", chunk, off)
                    )
        return side

    current = {}
    for k, (pos, which) in enumerate(markers):
        end = markers[k + 1][0] if k + 1 < len(markers) else min(len(pac), pos + 200000)
        side = _read_side(pos, end)
        current[which] = side
        if which == 1 and 0 in current:
            if current[0]["indices"] and current[1]["indices"]:
                pairs.append({"side0": current[0], "side1": current[1]})
            current = {}

    return pairs


# ---------------------------------------------------------------------------
# Reading the garment MESH straight out of the pac (no OBJ/FBX needed)
# ---------------------------------------------------------------------------
#
# CLO/MD write one ``mapMesh2D`` block per simulated pattern, holding
#     uiVertexCount2D u32 N    baRest N*8 bytes (f32 x,y layout position, mm)
#     uiTriangleCount u32 T    baTri  T*12 bytes (u32 x3, pattern-local)
# and a separate ``baPosition3D`` array of N*12 bytes (f32 x,y,z draped
# position, mm, Y-up). Different CLO/MD versions order these differently
# (counts before OR after the arrays; the 3D array inside the block or
# ~1 MB earlier), so the reader is layout-independent:
#   1. read every mapMesh2D block by its counts,
#   2. collect baPosition3D candidates (array must end where a field name
#      starts),
#   3. pair them by vertex count AND a geometric check — draped edge
#      lengths must agree with the flat rest-state edge lengths.

_PAC_MM_LIMIT = 1.0e6
_RE_TRI = re.compile(rb"(?<!Base)baTri(?!Index)")


def _read_mesh2d_block(pac, s, e):
    """Parse one mapMesh2D block -> dict or None."""
    import numpy as np

    vc = pac.find(b"uiVertexCount2D", s, e)
    tc = pac.find(b"uiTriangleCount", s, e)
    if vc < 0 or tc < 0:
        return None
    try:
        n = struct.unpack_from("<I", pac, vc + 15)[0]
        t = struct.unpack_from("<I", pac, tc + 15)[0]
    except struct.error:
        return None
    if not (3 <= n < 2_000_000) or not (1 <= t < 4_000_000):
        return None

    r = pac.find(b"baRest", s, e)
    mt = _RE_TRI.search(pac, s, e)
    if r < 0 or mt is None:
        return None
    r += 6
    bt = mt.end()
    if r + n * 8 > e or bt + t * 12 > e:
        return None

    layout = np.frombuffer(pac, dtype="<f4", count=n * 2, offset=r).reshape(-1, 2)
    tris = np.frombuffer(pac, dtype="<u4", count=t * 3, offset=bt).reshape(-1, 3)
    if not np.isfinite(layout).all() or tris.max() >= n:
        return None
    return {"pos": s, "end": e, "n": n, "layout": layout, "tris": tris}


def _pattern_name(pac, s, fallback):
    """Name of the pattern that owns the mapMesh2D at ``s``.

    The pattern's name element is next to its ``mapFabricShape2D`` marker
    (the nearest one before the mesh block): AFTER it in older files
    (``qsName<n>qsTrimTypeUTF8None``), BEFORE it in newer ones
    (``qsName<n>qsNameUTF8<n>uiID``).
    """
    seg = pac[max(0, s - 12000):s]
    cut = seg.rfind(b"mapFabricShape2D")
    if cut >= 0:
        m = re.search(rb"qsName(.{0,60}?)qsTrimTypeUTF8None", seg[cut:], re.S)
        if m and m.group(1):
            return m.group(1).decode("latin1")
        best = None
        for m in re.finditer(rb"qsName(.{1,60}?)qsNameUTF8\1uiID", seg[max(0, cut - 3000):cut], re.S):
            best = m
        if best is not None:
            return best.group(1).decode("latin1")
    return fallback


def _edge_ratio_ok(verts, rec):
    """Draped edges must match flat rest edges (fabric barely stretches)."""
    import numpy as np

    tris = rec["tris"]
    step = max(1, len(tris) // 400)
    t = tris[::step]
    l2 = rec["layout"].astype(np.float64)
    a, b = t[:, 0], t[:, 1]
    d2 = np.linalg.norm(l2[a] - l2[b], axis=1)
    d3 = np.linalg.norm(verts[a].astype(np.float64) - verts[b].astype(np.float64), axis=1)
    keep = d2 > 1e-6
    if keep.sum() < 3:
        return False
    ratio = float(np.median(d3[keep] / d2[keep]))
    return 0.55 < ratio < 1.8


def _pattern_fabric(pac, s):
    """Fabric index of the pattern whose mapMesh2D starts at ``s`` (-1 = none/unknown)."""
    i = pac.rfind(b"mapFabricShape2D", max(0, s - 700), s)
    if i < 0:
        return -1
    j = pac.find(b"iFabricIndex", i, s)
    if j < 0:
        return -1
    import struct
    return struct.unpack("<i", pac[j + 12:j + 16])[0]


_TEX_EXT = rb"(?:jpg|jpeg|png|tga|tif|tiff|bmp|exr)"


def _srgb_to_linear(c):
    return [(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c]


def read_pac_fabrics(path):
    """Fabric table of a .zprj/.zpac/.pac.

    Returns a list (index == MD fabric index) of dicts
    ``{"texture": basename or None, "size_mm": float, "color": (r, g, b) linear or None}``.
    The pac stores the table in version-dependent layouts, so this is a heuristic:
    textured fabrics are the distinct square-ish albedo textures in file order,
    untextured ones follow with their base colour. Empty list if nothing is found.
    """
    import struct
    pac = _read_pac_bytes(path)
    if not pac:
        return []
    files = []
    for m in re.finditer(rb"qsFileName([^\x00]{3,300}?\." + _TEX_EXT + rb")", pac, re.I):
        name = m.group(1)
        if name.startswith(b"UTF8"):
            continue
        j = pac.find(b"v2Size", max(0, m.start() - 200), m.end() + 1800)
        if j < 0:
            continue
        w, h = struct.unpack("<2f", pac[j + 6:j + 14])
        if not (4.0 < w < 5000.0 and 4.0 < h < 5000.0) or max(w, h) / min(w, h) > 2.5:
            continue          # 1x1 placeholders, logos / prints
        base = name.decode("latin1").replace("\\", "/").split("/")[-1]
        files.append((m.start(), base, float(w)))
    runs = []
    for pos, base, w in files:
        if not runs or runs[-1]["texture"] != base:
            runs.append({"texture": base, "size_mm": w, "color": None, "pos": pos})
    # untextured fabrics: base colours that are not next to a texture
    cols = []
    last = files[-1][0] if files else None
    for m in re.finditer(rb"mapBaseColor", pac):
        if last is None or not (last < m.start() < last + 9000):
            continue
        if any(abs(pos - m.start()) < 3500 for pos, _b, _w in files):
            continue
        j = pac.find(b"v4Color", m.end(), m.end() + 200)
        if j < 0:
            continue
        c = struct.unpack("<4f", pac[j + 7:j + 23])
        if not all(0.0 <= x <= 1.0 for x in c[:3]):
            continue
        c = tuple(round(x, 4) for x in c[:3])
        if not cols or cols[-1] != c:
            cols.append(c)
    out = [{"texture": r["texture"], "size_mm": r["size_mm"], "color": None} for r in runs]
    for c in cols:
        out.append({"texture": None, "size_mm": 300.0, "color": tuple(_srgb_to_linear(c))})
    return out


def read_textures(path, names):
    """{basename: bytes} for the texture files embedded in a .zprj/.zpac (or lying
    beside it)."""
    want = {n.lower() for n in names}
    found = {}

    def walk(zbytes, depth=0):
        pk = zbytes.find(b"PK\x03\x04")
        if pk > 0:
            zbytes = zbytes[pk:]
        try:
            z = zipfile.ZipFile(io.BytesIO(zbytes))
        except Exception:
            return
        for n in z.namelist():
            b = n.replace("\\", "/").split("/")[-1]
            if b.lower() in want and b not in found:
                found[b] = z.read(n)
            elif n.lower().endswith(".zpac") and depth < 2:
                walk(z.read(n), depth + 1)

    low = path.lower()
    if not low.endswith(".pac"):
        walk(open(path, "rb").read())
    folder = os.path.dirname(path)
    for n in names:
        if n not in found:
            p = os.path.join(folder, n)
            if os.path.exists(p):
                found[n] = open(p, "rb").read()
    return found


def read_pac_meshes(path):
    """Extract the draped garment meshes from a .zprj / .zpac / .pac.

    Returns a list (file order == MD pattern order) of dicts:
        {"name": str, "verts": (N,3) float32 mm Y-up, "tris": (T,3) uint32,
         "layout": (N,2) float32 mm}
    Anything that fails validation (trims, logos, stray hits) is skipped.
    """
    import numpy as np

    pac = _read_pac_bytes(path)
    if not pac:
        return []

    map_positions = [m.start() for m in re.finditer(rb"mapMesh2D", pac)]
    recs = []
    for k, s in enumerate(map_positions):
        e = map_positions[k + 1] if k + 1 < len(map_positions) else len(pac)
        rec = _read_mesh2d_block(pac, s, e)
        if rec:
            recs.append(rec)
    if not recs:
        return []

    sizes = {r["n"] for r in recs}
    p3_all = [m.start() for m in re.finditer(rb"baPosition3D", pac)]

    # candidate 3D arrays per vertex count: must end at a field name
    cands = {n: [] for n in sizes}
    for x in p3_all:
        a = x + 12
        for n in sizes:
            end = a + n * 12
            if end + 8 > len(pac) or not pac[end:end + 8].isalpha():
                continue
            cands[n].append(x)

    used = set()
    results = []
    for rec_i, rec in enumerate(recs):
        n, s, e = rec["n"], rec["pos"], rec["end"]
        options = [x for x in cands[n] if x not in used]

        def _rank(x):
            if s <= x < e:
                return (0, x - s)
            if x < s:
                return (1, s - x)
            return (2, x - s)

        options.sort(key=_rank)
        chosen = None
        for x in options:
            verts = np.frombuffer(pac, dtype="<f4", count=n * 3, offset=x + 12)
            verts = verts.reshape(-1, 3)
            if not np.isfinite(verts).all() or np.abs(verts).max() > _PAC_MM_LIMIT:
                continue
            if not _edge_ratio_ok(verts, rec):
                continue
            chosen = (x, verts)
            break
        if chosen is None:
            continue
        used.add(chosen[0])
        results.append({
            "fabric": _pattern_fabric(pac, s),
            "name": _pattern_name(pac, s, f"Pattern_{len(results) + 1}"),
            "verts": chosen[1].copy(),
            "tris": rec["tris"].copy(),
            "layout": rec["layout"].copy(),
            "rec": rec_i,
        })

    return results


# ---------------------------------------------------------------------------
# Bridging pattern-local indices to the imported mesh (self-validating)
# ---------------------------------------------------------------------------


def prep_mesh(obj):
    """Precompute arrays the bridge needs: positions, boundary mask, scale.

    Returns a dict or None if the mesh is unusable.
    """
    import bmesh
    import numpy as np

    mesh = obj.data
    n = len(mesh.vertices)
    if n == 0:
        return None
    coords = np.empty(n * 3)
    mesh.vertices.foreach_get("co", coords)
    P = coords.reshape(-1, 3)

    # Seam lines live on boundary vertices — restricting candidate offsets
    # to boundary verts cuts the search by 1-2 orders of magnitude.
    bmask = np.zeros(n, dtype=bool)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for e in bm.edges:
        if e.is_boundary:
            bmask[e.verts[0].index] = True
            bmask[e.verts[1].index] = True
    bm.free()

    diffs = np.linalg.norm(np.diff(P[: min(n, 8000)], axis=0), axis=1)
    diffs = diffs[diffs > 1e-12]
    med = float(np.median(diffs)) if len(diffs) else 0.0
    if med <= 0:
        return None

    # Island minimum indices = pattern block ORIGINS. MD exports patterns
    # as contiguous vertex blocks, so in an unwelded import each connected
    # island is a pattern and its first vertex index is the origin of its
    # pattern-local index space. This grounds seam mapping deterministically.
    parent = list(range(n))

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    bm2 = bmesh.new()
    bm2.from_mesh(mesh)
    for e in bm2.edges:
        a, b = _find(e.verts[0].index), _find(e.verts[1].index)
        if a != b:
            parent[a] = b
    bm2.free()
    mins = {}
    for i in range(n):
        r = _find(i)
        if r not in mins or i < mins[r]:
            mins[r] = i
    island_origins = sorted(mins.values())

    return {"P": P, "n": n, "bmask": bmask, "med": med,
            "island_origins": island_origins}


def group_seam_pairs(seam_pairs):
    """Group seam pairs by identical index signatures.

    MD stores SYMMETRIC sewings as duplicate records with identical
    pattern-local indices — one per mirrored instance (left arm / right
    arm). Each duplicate must map to a DISTINCT location on the mesh, so
    the bridge needs to know the multiplicity.

    Returns list of (representative_pair, multiplicity).
    """
    groups = {}
    order = []
    for sp in seam_pairs:
        sig = (tuple(sp["side0"]["indices"]), tuple(sp["side1"]["indices"]))
        if sig not in groups:
            groups[sig] = [sp, 0]
            order.append(sig)
        groups[sig][1] += 1
    return [(groups[sig][0], groups[sig][1]) for sig in order]


def map_seam_group(prep, sp, multiplicity=1, cap_factor=2.0, samples=8,
                   eased_factor=8.0):
    """Map one seam signature onto the mesh, returning up to
    ``multiplicity`` DISTINCT locations (symmetric instances).

    Candidates are anchored on the seam ENDPOINTS: sewing pins the ends
    together even when the interior is eased (gathered sleeve caps have
    pointwise slack mid-seam). Both endpoints must land within
    ``cap_factor`` median-edge-lengths; candidates are then ranked by
    interior mean distance, accepted up to ``eased_factor`` (eased seams
    are still true seams — welding pulls the gathers together, which is
    what sewing means).

    Returns list of (v0_indices, v1_indices, score).
    """
    import numpy as np
    from mathutils.kdtree import KDTree as _KD

    P = prep["P"]
    n = prep["n"]
    bmask = prep["bmask"]
    med = prep["med"]
    cap = cap_factor * med
    eased_cap = eased_factor * med

    i0 = sp["side0"]["indices"]
    i1 = sp["side1"]["indices"]
    if len(i0) < 2 or len(i1) < 2:
        return []

    base0, base1 = min(i0), min(i1)
    rel0 = np.array([i - base0 for i in i0])
    rel1 = np.array([i - base1 for i in i1])
    span0, span1 = int(rel0.max()), int(rel1.max())
    if span0 >= n or span1 >= n:
        return []

    m = min(len(rel0), len(rel1))
    ks = np.unique(np.linspace(0, m - 1, min(samples, m)).astype(int))
    s0 = rel0[ks]
    s1 = rel1[(ks * (len(rel1) - 1) // max(1, m - 1)) if m != len(rel1) else ks]

    offs0 = np.arange(0, n - span0)
    offs1 = np.arange(0, n - span1)
    offs0 = offs0[bmask[offs0 + int(s0[0])] & bmask[offs0 + int(s0[-1])]]
    offs1 = offs1[bmask[offs1 + int(s1[0])] & bmask[offs1 + int(s1[-1])]]
    if len(offs0) == 0 or len(offs1) == 0:
        return []

    # KD prefilter on the FIRST endpoint, then require the LAST endpoint
    # to also coincide (endpoint anchoring), rank by interior mean.
    first1 = P[offs1 + int(s1[0])]
    kd = _KD(len(offs1))
    for bi in range(len(offs1)):
        kd.insert(Vector(first1[bi]), bi)
    kd.balance()

    first0 = P[offs0 + int(s0[0])]

    def _collect(cap_ep, cap_int):
        """Acceptance: at least ONE endpoint pinned (≤ cap_ep), the other
        within the eased band, interior tight. Sewing pins ends together
        but drape can let one end gape; along-seam SHIFTS (the crossed-weld
        failure mode) move BOTH endpoints, so the min-endpoint rule
        separates the two cases."""
        found = []  # (interior_score, endpoint_score, o0, o1)
        search_r = max(cap_ep, cap_int)
        for ai in range(len(offs0)):
            for (_co, bi, d_first) in kd.find_range(Vector(first0[ai]), search_r):
                o0 = int(offs0[ai])
                o1 = int(offs1[bi])

                # SELF-MAP guard: when a seam's two sides are exactly
                # coincident in the export, mapping both sides onto the
                # SAME vertex run scores a perfect 0 and ties the true
                # location — then masquerades as "already welded" and the
                # seam is silently skipped (unattached sleeves). A sewing
                # never joins a run to itself: reject overlapping o0/o1
                # UNLESS the mid-run is interior geometry, which is the
                # genuinely-welded-export case (the verify feature).
                if not (o0 + span0 < o1 or o1 + span1 < o0):
                    mid = o0 + int(s0[len(s0) // 2])
                    if 0 <= mid < len(bmask) and bmask[mid]:
                        continue  # boundary mid-run: unwelded seam, spurious self-map

                d_last = float(np.linalg.norm(P[o0 + int(s0[-1])] - P[o1 + int(s1[-1])]))
                if min(d_first, d_last) > cap_ep:
                    continue
                if max(d_first, d_last) > cap_int:
                    continue
                pa = P[o0 + s0]
                pb = P[o1 + s1]
                interior = float(np.linalg.norm(pa - pb, axis=1).mean())
                if interior > cap_int:
                    continue
                found.append((interior, max(d_first, d_last), o0, o1))
        return found

    candidates = _collect(cap, eased_cap)
    if not candidates:
        return []
    candidates.sort()

    # Return a WIDE candidate list: consensus voting needs the true
    # (possibly eased) locations even when shape-aliased perfect fits
    # crowd the top ranks.
    out = []
    for interior, _ep, o0, o1 in candidates[:200]:
        out.append({
            "interior": interior,
            "o0": o0, "o1": o1,
            "rel0": rel0, "rel1": rel1,
            "span0": span0, "span1": span1,
            "med": med,
        })
    return out


def _interval_conflict(o, span, claimed):
    """True if [o, o+span] overlaps any claimed interval beyond corner
    sharing. Adjacent seams legitimately share their 2-3 corner vertices;
    a mis-located run overlaps by dozens — so the test is ABSOLUTE:
    more than a few shared vertices is a conflict."""
    a0, a1 = o, o + span
    allowed = max(2, min(3, span // 2))
    for c0, c1 in claimed:
        lo = max(a0, c0)
        hi = min(a1, c1)
        if hi <= lo:
            continue
        if (hi - lo) > allowed:
            return True
    return False


def _same_weld(a, b, tol=4):
    """Two candidates describe the same physical weld — either directly
    (same location both sides) or SIDE-SWAPPED: MD stores each sewing
    twice, and the swapped record maps as (B, A) instead of (A, B).
    Tolerance is a few vertices — same weld means same LOCATION, and a
    loose tolerance would collapse genuinely distinct nearby seams."""
    direct = abs(a["o0"] - b["o0"]) <= tol and abs(a["o1"] - b["o1"]) <= tol
    swapped = abs(a["o0"] - b["o1"]) <= tol and abs(a["o1"] - b["o0"]) <= tol
    return direct or swapped


def assign_globally(group_candidates):
    """Assign candidate locations to seams, best score first, globally.

    Duplicate handling learned from real garments: MD records each sewing
    TWICE (the second maps to the same weld, usually side-swapped) — those
    collapse to one. A genuine extra instance (same seam type at another
    spot) is accepted only when its score is nearly as good as the best.
    Cross-signature conflicts allow corner sharing (a few vertices) but
    reject substantial run overlap — the crossed-weld failure mode.

    Returns list of (v0_indices, v1_indices, score).
    """
    # Per-group: dedupe same-weld candidates, keep up to `mult` genuinely
    # distinct locations whose quality is close to the group's best.
    kept = []  # (interior, group_idx, cand)
    for gi, (cands, mult) in enumerate(group_candidates):
        if not cands:
            continue
        best = cands[0]["interior"]
        med = cands[0]["med"]
        quality_gate = max(best * 3.0, 0.15 * med)
        group_kept = []
        for c in cands:
            if any(_same_weld(c, k) for k in group_kept):
                continue
            if group_kept and c["interior"] > quality_gate:
                break  # further locations are quality-degraded guesses
            group_kept.append(c)
            if len(group_kept) >= mult:
                break
        for c in group_kept:
            kept.append((c["interior"], gi, c))

    kept.sort(key=lambda x: x[0])

    # NOTE: no cross-signature interval conflicts here. MD legitimately
    # stores OVERLAPPING coverage (full-line sewings alongside sub-range
    # group-stitch records) — overlapping welds of the same seam are
    # harmless subsets. The crossed-weld disaster came solely from FORCED
    # extra instances, which the quality gate above prevents.
    accepted = []  # accepted candidate dicts (for same-weld collapse)
    out = []

    for interior, gi, c in kept:
        # The same weld may arrive via another group (duplicate records
        # split across containers) — collapse silently.
        if any(_same_weld(c, a) for a in accepted):
            continue
        accepted.append(c)
        v0 = [c["o0"] + int(r) for r in c["rel0"]]
        v1 = [c["o1"] + int(r) for r in c["rel1"]]
        out.append((v0, v1, interior))

    return out


def split_wrapped(sp, min_len=4):
    """Split a seam pair at index discontinuities into contiguous sub-runs.

    Seam lines on CLOSED pattern boundaries can WRAP the boundary's index
    origin: [20, 19, ..., 0, N-1, N-2, ...]. A single linear offset cannot
    represent a wrapped run — mapping it produces garbage correspondence
    mid-run (the 50-unit crossed welds). Splitting at any non-±1 step on
    EITHER side yields sub-runs that each map cleanly on their own.
    """
    i0 = sp["side0"]["indices"]
    i1 = sp["side1"]["indices"]
    m = min(len(i0), len(i1))
    if m < 2:
        return [sp]

    cuts = [0]
    for k in range(1, m):
        if abs(i0[k] - i0[k - 1]) != 1 or abs(i1[k] - i1[k - 1]) != 1:
            cuts.append(k)
    cuts.append(m)

    if len(cuts) == 2:
        return [sp]

    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < min_len:
            continue
        out.append({
            "side0": {**sp["side0"], "indices": i0[a:b]},
            "side1": {**sp["side1"], "indices": i1[a:b]},
        })
    return out


def map_seams_to_mesh(obj, seam_pairs, cap_factor=2.0, samples=8,
                      eased_factor=8.0):
    """Resolve all seam pairs onto obj's vertices — CONSENSUS mapping.

    Per-seam independent mapping suffers SHAPE ALIASING: two straight
    seams of equal length fit perfectly at each other's locations, and a
    seam can beat its own true (eased) location with a spurious perfect
    fit elsewhere. The cure is global consistency:

    1. Every candidate offset implies a PATTERN BLOCK ORIGIN
       (offset - base_index). True origins are supported by MANY seam
       sides; aliased fits imply origins nothing else supports.
    2. Origins are locked by consensus vote, then every seam maps
       deterministically against the small set of real origins —
       enumerating origin pairs instead of brute-forcing offsets.

    Symmetric (mirrored) pattern instances appear as separate voted
    origins, so a symmetric seam legitimately maps at two origin pairs.

    Returns (mapped, total): mapped entries are
    (vertex_indices_side0, vertex_indices_side1, score).
    """
    import numpy as np

    prep = prep_mesh(obj)
    if prep is None:
        return [], len(seam_pairs)
    P, n, bmask, med = prep["P"], prep["n"], prep["bmask"], prep["med"]
    cap = cap_factor * med
    eased_cap = eased_factor * med

    split_pairs = []
    for sp in seam_pairs:
        split_pairs.extend(split_wrapped(sp))
    groups = group_seam_pairs(split_pairs)

    # Cheap per-signature data (no candidate search yet)
    per_sig = [(sp, mult, sp["side0"]["indices"], sp["side1"]["indices"], None)
               for sp, mult in groups]

    # ---- Phase C: deterministic mapping against known origins -----------
    def _phase_c(origins):
        mapped_c = []  # candidate dicts for same-weld dedup
        out = []
        for sp, mult, i0, i1, _cands in per_sig:
            a0 = np.asarray(i0)
            a1 = np.asarray(i1)
            m = min(len(a0), len(a1))
            ks = np.unique(np.linspace(0, m - 1, min(samples, m)).astype(int))
            span0 = int(a0.max() - a0.min())
            span1 = int(a1.max() - a1.min())

            combos = []
            for bs0 in origins:
                v0 = a0 + bs0
                if v0.min() < 0 or v0.max() >= n:
                    continue
                if not (bmask[int(v0[0])] and bmask[int(v0[-1])]):
                    continue
                for bs1 in origins:
                    v1 = a1 + bs1
                    if v1.min() < 0 or v1.max() >= n:
                        continue
                    if not (bmask[int(v1[0])] and bmask[int(v1[-1])]):
                        continue

                    o0, o1 = int(v0.min()), int(v1.min())
                    # self-map guard
                    if not (o0 + span0 < o1 or o1 + span1 < o0):
                        midv = int(v0[len(v0) // 2])
                        if 0 <= midv < n and bmask[midv]:
                            continue

                    pa = P[v0[ks]]
                    pb = P[v1[ks]]
                    d = np.linalg.norm(pa - pb, axis=1)
                    d_first, d_last = float(d[0]), float(d[-1])
                    if min(d_first, d_last) > cap:
                        continue
                    if max(d_first, d_last) > eased_cap:
                        continue
                    interior = float(d.mean())
                    if interior > eased_cap:
                        continue
                    combos.append((interior, o0, o1, v0, v1))

            if not combos:
                continue
            combos.sort(key=lambda t: t[0])
            best = combos[0][0]
            # Extra (symmetric) instances must be essentially as good as
            # the best — a degraded second fit is an alias.
            quality_gate = max(best * 1.5, 0.05 * med)

            taken = 0
            for interior, o0, o1, v0, v1 in combos:
                if taken and interior > quality_gate:
                    break
                cd = {"o0": o0, "o1": o1, "span0": span0, "span1": span1}
                if any(_same_weld(cd, a, tol=8) for a in mapped_c):
                    continue
                mapped_c.append(cd)
                out.append(([int(x) for x in v0], [int(x) for x in v1], interior))
                taken += 1
                if taken >= 2:
                    break
        return out

    # FAST PATH: island minima are exact pattern origins for unwelded
    # imports — map against them directly, no brute-force search at all.
    island_origins = list(prep.get("island_origins", []))
    if island_origins:
        out = _phase_c(island_origins)
        if len(out) >= max(1, len(groups) // 2):
            return out, len(groups)

    # FALLBACK (welded exports / unusual layouts): brute-force candidates,
    # vote origins, merge with minima, retry.
    # candidate collection (for origin votes)
    per_sig = []
    for sp, mult in groups:
        cands = map_seam_group(prep, sp, mult, cap_factor=cap_factor,
                               samples=samples, eased_factor=eased_factor)
        per_sig.append((sp, mult, sp["side0"]["indices"], sp["side1"]["indices"], cands))

    # ---- Phase B: consensus vote on pattern block origins ---------------
    votes = {}  # origin -> set of (sig_idx, side) supporters with good fit
    for si, (sp, mult, i0, i1, cands) in enumerate(per_sig):
        b0, b1 = min(i0), min(i1)
        for c in cands:
            if c["interior"] > med:
                continue
            for side, (o, base) in enumerate(((c["o0"], b0), (c["o1"], b1))):
                bs = o - base
                # cluster into an existing origin within +-3
                key = None
                for k in votes:
                    if abs(k - bs) <= 3:
                        key = k
                        break
                if key is None:
                    key = bs
                    votes[key] = set()
                votes[key].add((si, side))

    # Ground truth: island minima ARE the pattern origins in an unwelded
    # import — exact, no statistics. Voted origins are only a FALLBACK
    # for welded exports (fused islands hide interior block starts);
    # mixing them in otherwise adds shifted near-duplicates whose welds
    # overlap real ones (non-manifold damage).
    island_origins = list(prep.get("island_origins", []))
    strong = sorted(votes.items(), key=lambda kv: -len(kv[1]))
    voted = [k for k, sup in strong[:20] if len(sup) >= 3]
    origin_sets = [island_origins] if island_origins else []
    merged = list(island_origins)
    for k in voted:
        if all(abs(k - o) > 3 for o in merged):
            merged.append(k)
    origin_sets.append(sorted(merged))
    if not origin_sets or not origin_sets[-1]:
        return [], len(groups)


    strong = sorted(votes.items(), key=lambda kv: -len(kv[1]))
    voted = [k for k, sup in strong[:20] if len(sup) >= 3]
    merged = list(island_origins)
    for k in voted:
        if all(abs(k - o) > 3 for o in merged):
            merged.append(k)
    merged.sort()
    if not merged:
        return [], len(groups)
    out = _phase_c(merged)
    return out, len(groups)

# ---------------------------------------------------------------------------
# Buttons / findings
# ---------------------------------------------------------------------------


def read_pac_buttons(path):
    """Button placements stored in a .zprj / .zpac.

    Returns ``{"buttons": [...], "styles": [str]}``. Each button is
    ``{"matrix": 4x4 (row-vector, mm, MD Y-up world), "style": int,
    "pattern": int, "v2": (x, y), "tri": int}``. Empty when the file
    has none (or uses a layout this reader does not know)."""
    import numpy as np

    pac = _read_pac_bytes(path)
    out = {"buttons": [], "styles": []}
    if not pac:
        return out

    def field(seg, tag, n):
        k = seg.find(tag)
        return seg[k + len(tag):k + len(tag) + n] if k >= 0 else None

    for m in re.finditer(rb"listButtonSewingArea", pac):
        seg = pac[m.start():m.start() + 2100]
        mb = field(seg, b"m4OffsetMatrix", 64)
        if mb is None or len(mb) < 64:
            continue
        mat = np.frombuffer(mb, dtype="<f4").reshape(4, 4).astype(np.float64)
        if not np.isfinite(mat).all() or np.abs(mat[3, :3]).max() > _PAC_MM_LIMIT:
            continue
        if abs(mat[3, 3] - 1.0) > 1e-3 or np.linalg.norm(mat[0, :3]) < 0.1:
            continue
        pat = field(seg, b"uiPatternSelfIndex", 4)
        tri = field(seg, b"iTriIndex", 4)
        v2 = field(seg, b"v2LocalPosition", 8)
        sty = field(seg, b"uiButtonHeadStyleIndex", 4)
        bb = field(seg, b"v3ABC", 12)
        out["buttons"].append({
            "bary": struct.unpack("<3f", bb) if bb and len(bb) == 12 else None,
            "matrix": mat,
            "style": struct.unpack("<i", sty)[0] if sty and len(sty) == 4 else 0,
            "pattern": struct.unpack("<i", pat)[0] if pat and len(pat) == 4 else -1,
            "tri": struct.unpack("<i", tri)[0] if tri and len(tri) == 4 else -1,
            "v2": struct.unpack("<2f", v2) if v2 and len(v2) == 8 else (0.0, 0.0),
        })
    k = pac.find(b"listButtonHeadStyle")
    if k >= 0:
        names = re.findall(rb"qsName([\w .\-]+?\.btn)qsNameUTF8", pac[k:k + 6000])
        out["styles"] = [n.decode("utf-8", "replace") for n in names]
    try:
        _resolve_button_positions(path, out["buttons"])
    except Exception:
        pass
    return out


def _resolve_button_positions(path, buttons):
    """Fill in ``pos`` (MD mm, Y-up) and ``normal`` for each button from the
    triangle + barycentric coordinates MD stores on the pattern. The pattern is
    identified by matching the stored 2D position against each pattern's flat
    layout, because the pattern index is not the file order."""
    import numpy as np

    meshes = read_pac_meshes(path)
    if not meshes:
        return
    allv = np.concatenate([m["verts"] for m in meshes]).astype(np.float64)
    axis = (allv.min(0) + allv.max(0)) / 2.0
    groups = {}
    for b in buttons:
        groups.setdefault(b["pattern"], []).append(b)
    for _pat, items in groups.items():
        best = None
        for m in meshes:
            L = m["layout"].astype(np.float64)
            c = (L.min(0) + L.max(0)) / 2.0
            tot, ok = 0.0, True
            for b in items:
                if b["bary"] is None or b["tri"] < 0 or b["tri"] >= len(m["tris"]):
                    ok = False
                    break
                t = m["tris"][b["tri"]]
                q = sum(w * L[i] for w, i in zip(b["bary"], t)) - c
                tot += float(np.linalg.norm(q - np.asarray(b["v2"], dtype=np.float64)))
            if ok and (best is None or tot < best[0]):
                best = (tot / len(items), m)
        if best is None or best[0] > 60.0:
            continue
        m = best[1]
        V = m["verts"].astype(np.float64)
        for b in items:
            t = m["tris"][b["tri"]]
            p = sum(w * V[i] for w, i in zip(b["bary"], t))
            n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
            ln = np.linalg.norm(n)
            n = n / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
            radial = np.array([p[0] - axis[0], 0.0, p[2] - axis[2]])
            if float(n @ radial) < 0:
                n = -n
            b["pos"] = p
            b["normal"] = n
            b["pattern_name"] = m["name"]


def read_button_mesh(path, style_name=None):
    """The render mesh of an embedded button style (.btn). Returns
    ``(verts (N,3) mm in the button's own Y-up frame, faces [tuple])`` or None."""
    import numpy as np

    found = []

    def walk(zbytes, depth=0):
        pk = zbytes.find(b"PK\x03\x04")
        if pk > 0:
            zbytes = zbytes[pk:]
        try:
            z = zipfile.ZipFile(io.BytesIO(zbytes))
        except Exception:
            return
        for n in z.namelist():
            base = n.replace("\\", "/").split("/")[-1]
            if base.lower().endswith(".btn"):
                if style_name is None or base.lower() == style_name.lower():
                    found.append(z.read(n))
            elif n.lower().endswith(".zpac") and depth < 2:
                walk(z.read(n), depth + 1)

    walk(open(path, "rb").read())
    for b in found:
        pk = b.find(b"PK\x03\x04")
        if pk < 0:
            continue
        try:
            zz = zipfile.ZipFile(io.BytesIO(b[pk:]))
        except Exception:
            continue
        for n in zz.namelist():
            if n.lower().endswith(".obj"):
                r = _parse_btn_obj(zz.read(n).decode("utf-8", "replace"))
                return None if r is None else (r[0], r[1], n)
    return None


def _parse_btn_obj(text):
    import numpy as np

    V, F, group, groups = [], [], None, {}
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            V.append([float(p[1]), float(p[2]), float(p[3])])
        elif p[0] == "g":
            group = p[1] if len(p) > 1 else ""
        elif p[0] == "f":
            idx = tuple(int(t.split("/")[0]) - 1 for t in p[1:])
            groups.setdefault(group, []).append(idx)
    if not V:
        return None
    use = groups.get("ren_mesh") or max(groups.values(), key=len)
    return np.asarray(V, dtype=np.float32), use
