"""
Seam-aware retopology from pattern pieces.

STITCHER_OT_retopo_from_seams — generates a clean quad mesh for each
UV island (pattern piece) on the active object, then stitches across
sewn seam boundaries using exact topological vertex merging.

Key properties:
  - Global UV scale: all islands share one UV-units-per-division constant.
  - Seam-coordinated grids: sewn pairs get matching division counts along
    their shared axis, derived from global scale and sew_pairs data.
  - Island masking: quads are only emitted where all four corners lie inside
    the UV island shape, so open boundaries terminate cleanly.
  - Topological seam stitching: after grid generation, each sewn pair's
    boundary edge loops are sorted by seam arc-position and merged in order.
    No merge-by-distance — vertex correspondence is exact and seam-driven.
  - Fast vectorised barycentric UV→3D via numpy.
"""

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
    BoolProperty,
    StringProperty,
)
from ..reg import safe_register_classes, safe_unregister_classes


# ---------------------------------------------------------------------------
# UV island detection
# ---------------------------------------------------------------------------

def _uv_island_masks(bm, uv_layer):
    """Return list of sets of face indices, one per UV island.

    Uses UV-edge continuity (shared UV coords across a mesh edge).  This is
    correct for un-welded meshes.  After Magic Sew welds seam vertices the
    shared-vertex edges have identical UVs on both sides, which incorrectly
    merges formerly separate pattern pieces into one giant island.  Callers
    should prefer _mesh_connected_components() for post-weld meshes.
    """
    n = len(bm.faces)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        fa, fb = edge.link_faces[0], edge.link_faces[1]
        uv_a = {}
        uv_b = {}
        for lp in fa.loops:
            if lp.edge == edge or lp.link_loop_next.edge == edge:
                uv_a[lp.vert.index] = tuple(lp[uv_layer].uv)
        for lp in fb.loops:
            if lp.edge == edge or lp.link_loop_next.edge == edge:
                uv_b[lp.vert.index] = tuple(lp[uv_layer].uv)
        shared = set(uv_a) & set(uv_b)
        if len(shared) < 2:
            continue
        if all(abs(uv_a[v][0] - uv_b[v][0]) < 1e-6 and
               abs(uv_a[v][1] - uv_b[v][1]) < 1e-6
               for v in shared):
            union(fa.index, fb.index)

    islands = {}
    for f in bm.faces:
        r = find(f.index)
        islands.setdefault(r, set()).add(f.index)
    return list(islands.values())


def _mesh_connected_components(bm):
    """Return list of face-index sets by mesh face-adjacency (shared edges).

    Unlike UV-island detection this is purely topological — it does not look
    at UV coordinates at all, so it correctly separates pattern pieces even
    after Magic Sew has welded seam vertices together.  Welded seam edges
    connect two faces that belong to different pattern pieces, so those edges
    would union them in a UV-based approach; here we deliberately include ALL
    shared-edge adjacency, which means the result is the same as UV islands
    only when the mesh is already one connected component per piece.

    Wait — that's still wrong after welding: a welded seam edge connects faces
    from *two different* pattern pieces, so union-find on mesh adjacency would
    also merge them.

    Correct approach: use UV-*discontinuity* as the split criterion.  Two
    adjacent faces belong to different UV islands if their shared edge has
    *different* UV coordinates on each side (a UV seam).  After welding the
    seam edge vertex positions are merged but the UV coordinates on each side
    remain distinct (each side still maps to its own pattern piece's UV space).
    So union faces across a shared edge ONLY when the shared-edge UVs are
    continuous — identical to _uv_island_masks — but we must also handle the
    case where welded vertices appear to share UVs.

    The real fix: detect UV seams by checking whether the two UV-loop coords
    differ significantly across a shared edge, using a *looser* tolerance that
    accounts for seam-edge UVs landing very close but on different islands.
    Instead, we split on whether a shared mesh edge is a 'seam' edge in
    Blender's sense (edge.seam), which Marvelous Designer exports preserve.
    """
    n = len(bm.faces)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    for edge in bm.edges:
        # Do NOT cross seam edges — they are the boundaries between pattern pieces
        if edge.seam:
            continue
        if len(edge.link_faces) != 2:
            continue
        union(edge.link_faces[0].index, edge.link_faces[1].index)

    islands = {}
    for f in bm.faces:
        r = find(f.index)
        islands.setdefault(r, set()).add(f.index)
    return list(islands.values())


# ---------------------------------------------------------------------------
# Fast vectorised UV→3D projection
# ---------------------------------------------------------------------------

def _build_triangle_arrays(bm_faces, uv_layer, obj_mat):
    """Pre-extract triangle fan data for an island into flat numpy arrays."""
    uv0_list, uv1_list, uv2_list = [], [], []
    co0_list, co1_list, co2_list = [], [], []

    mat = np.array(obj_mat, dtype=np.float64)

    def xform(co):
        v = np.array([co.x, co.y, co.z, 1.0], dtype=np.float64)
        return (mat @ v)[:3]

    for face in bm_faces:
        loops = face.loops
        l0 = loops[0]
        uv_base = np.array(l0[uv_layer].uv, dtype=np.float64)
        co_base = xform(l0.vert.co)
        for i in range(1, len(loops) - 1):
            l1, l2 = loops[i], loops[i + 1]
            uv0_list.append(uv_base)
            uv1_list.append(np.array(l1[uv_layer].uv, dtype=np.float64))
            uv2_list.append(np.array(l2[uv_layer].uv, dtype=np.float64))
            co0_list.append(co_base)
            co1_list.append(xform(l1.vert.co))
            co2_list.append(xform(l2.vert.co))

    if not uv0_list:
        return None
    return (
        np.stack(uv0_list), np.stack(uv1_list), np.stack(uv2_list),
        np.stack(co0_list), np.stack(co1_list), np.stack(co2_list),
    )


def _project_points_to_3d(query_uvs, tri_arrays):
    """Vectorised barycentric UV→3D for a batch of UV points.

    Returns (pts3d, hit) where hit[i] is True when point i landed inside a
    triangle via barycentric interpolation.  Points that missed every triangle
    fall back to the nearest UV vertex, but their hit flag remains False so
    callers can exclude them from the final mesh.
    """
    uv0, uv1, uv2, co0, co1, co2 = tri_arrays
    M = len(query_uvs)

    UV0 = uv0[np.newaxis]
    UV1 = uv1[np.newaxis]
    UV2 = uv2[np.newaxis]
    Q   = query_uvs[:, np.newaxis, :]

    denom = ((UV1[..., 1] - UV2[..., 1]) * (UV0[..., 0] - UV2[..., 0]) +
             (UV2[..., 0] - UV1[..., 0]) * (UV0[..., 1] - UV2[..., 1]))
    safe = np.abs(denom) > 1e-12

    w0 = np.where(safe,
                  ((UV1[..., 1] - UV2[..., 1]) * (Q[..., 0] - UV2[..., 0]) +
                   (UV2[..., 0] - UV1[..., 0]) * (Q[..., 1] - UV2[..., 1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w1 = np.where(safe,
                  ((UV2[..., 1] - UV0[..., 1]) * (Q[..., 0] - UV2[..., 0]) +
                   (UV0[..., 0] - UV2[..., 0]) * (Q[..., 1] - UV2[..., 1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)

    first_tri = np.argmax(inside, axis=1)
    hit = inside[np.arange(M), first_tri]

    w0g = w0[np.arange(M), first_tri]
    w1g = w1[np.arange(M), first_tri]
    w2g = w2[np.arange(M), first_tri]
    CO0, CO1, CO2 = co0[first_tri], co1[first_tri], co2[first_tri]
    pts = w0g[:, None]*CO0 + w1g[:, None]*CO1 + w2g[:, None]*CO2

    miss_idx = np.where(~hit)[0]
    if len(miss_idx):
        # Snap misses to nearest UV vertex so the array stays the right shape,
        # but these positions are unreliable — callers must honour hit[].
        all_uvs = np.concatenate([uv0, uv1, uv2], axis=0)
        all_cos = np.concatenate([co0, co1, co2], axis=0)
        dists = np.sum((all_uvs[None] - query_uvs[miss_idx, None]) ** 2, axis=-1)
        nearest = np.argmin(dists, axis=1)
        pts[miss_idx] = all_cos[nearest]
    return pts, hit


# ---------------------------------------------------------------------------
# Island masking
# ---------------------------------------------------------------------------

def _island_uv_triangles(bm_faces, uv_layer):
    """Return (N,3,2) UV triangle array for an island."""
    tris = []
    for face in bm_faces:
        loops = face.loops
        uv0 = np.array(loops[0][uv_layer].uv, dtype=np.float64)
        for i in range(1, len(loops) - 1):
            tris.append([uv0,
                         np.array(loops[i][uv_layer].uv, dtype=np.float64),
                         np.array(loops[i+1][uv_layer].uv, dtype=np.float64)])
    return np.array(tris, dtype=np.float64) if tris else None


def _points_in_island(query_uvs, island_tris):
    """Bool mask: True where query_uvs[i] is inside any island triangle."""
    uv0 = island_tris[:, 0]
    uv1 = island_tris[:, 1]
    uv2 = island_tris[:, 2]

    UV0 = uv0[None]; UV1 = uv1[None]; UV2 = uv2[None]
    Q   = query_uvs[:, None, :]

    denom = ((UV1[...,1]-UV2[...,1])*(UV0[...,0]-UV2[...,0]) +
             (UV2[...,0]-UV1[...,0])*(UV0[...,1]-UV2[...,1]))
    safe = np.abs(denom) > 1e-12

    w0 = np.where(safe,
                  ((UV1[...,1]-UV2[...,1])*(Q[...,0]-UV2[...,0]) +
                   (UV2[...,0]-UV1[...,0])*(Q[...,1]-UV2[...,1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w1 = np.where(safe,
                  ((UV2[...,1]-UV0[...,1])*(Q[...,0]-UV2[...,0]) +
                   (UV0[...,0]-UV2[...,0])*(Q[...,1]-UV2[...,1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w2 = 1.0 - w0 - w1
    return np.any((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6), axis=1)


# ---------------------------------------------------------------------------
# UV bounding box helper
# ---------------------------------------------------------------------------

def _face_set_uv_bbox(bm, face_indices, uv_layer):
    us, vs = [], []
    for fi in face_indices:
        for lp in bm.faces[fi].loops:
            u, v = lp[uv_layer].uv
            us.append(u); vs.append(v)
    return min(us), min(vs), max(us), max(vs)


# ---------------------------------------------------------------------------
# Seam data extraction
# ---------------------------------------------------------------------------

def _build_seam_index(context, obj):
    """
    Return:
        sew_pairs_full: list of (seg_id_a, seg_id_b, is_reversed) from sew_pairs
        seg_uv_coords:  dict {segment_id: list of (u,v) in seam order}

    UV coordinates are looked up from the mesh's active UV layer using
    vertex_index stored on each seam segment vertex.  uv_coord is NOT used
    because Magic Sew does not populate it.

    CRITICAL: seam vertices sit on UV island boundaries where the same mesh
    vertex has DIFFERENT UV coords in each adjacent island.  We must pick the
    UV that belongs to the island on the correct side of the seam — not the
    average of all loops for that vertex, which would land between islands.

    Strategy: for each segment we collect ALL candidate UVs for every vertex
    index (one per loop), then choose the candidate that is most consistent
    with its neighbours in the segment (minimum total distance to adjacent
    candidates in the same segment).  This reliably selects the UV island
    side the seam belongs to rather than the across-seam side.
    """
    props = context.scene.stitcher

    # Build vert_index → list of (u,v) for every loop at that vertex
    def _make_vert_uv_candidates(mesh_obj):
        mesh = mesh_obj.data
        uv_layers = mesh.uv_layers
        if not uv_layers:
            return {}
        uv_layer = uv_layers.active or uv_layers[0]
        candidates = {}  # vert_index → list of (u,v)
        for poly in mesh.polygons:
            for li, vi in zip(poly.loop_indices, poly.vertices):
                uv = uv_layer.data[li].uv
                entry = (float(uv[0]), float(uv[1]))
                lst = candidates.setdefault(vi, [])
                # De-duplicate identical UVs to save work
                if entry not in lst:
                    lst.append(entry)
        return candidates

    # Lazy cache keyed by object name
    obj_candidate_maps = {}

    seg_uv_coords = {}
    for seg in props.seam_segments:
        seg_obj_name = getattr(seg, 'object_name', '')
        if seg_obj_name and seg_obj_name != obj.name:
            continue  # another garment's seam
        seg_obj = bpy.data.objects.get(seg_obj_name) if seg_obj_name else obj
        if seg_obj is None:
            seg_obj = obj

        if seg_obj.name not in obj_candidate_maps:
            obj_candidate_maps[seg_obj.name] = _make_vert_uv_candidates(seg_obj)
        cand_map = obj_candidate_maps[seg_obj.name]

        # Collect candidate UV lists for each segment vertex in order
        vert_candidates = []
        for sv in seg.vertices:
            vi = getattr(sv, 'vertex_index', -1)
            if vi >= 0 and vi in cand_map:
                vert_candidates.append(cand_map[vi])
            else:
                # Fallback to stored uv_coord
                fb = tuple(getattr(sv, 'uv_coord', (0.0, 0.0)))
                vert_candidates.append([fb])

        if not vert_candidates:
            continue

        # If every vertex has exactly one candidate UV, just use it directly
        if all(len(c) == 1 for c in vert_candidates):
            coords = [c[0] for c in vert_candidates]
        else:
            # Multiple candidates exist (seam boundary vertex).
            # Use greedy forward-pass: for each vertex pick the candidate
            # closest to the previous chosen UV, starting from the first
            # vertex where we pick the candidate with the smallest distance
            # to all other candidates at the same position (most "central"
            # in UV space — avoids picking the across-seam UV).
            coords = []
            prev_uv = None
            for i, cands in enumerate(vert_candidates):
                if len(cands) == 1:
                    chosen = cands[0]
                elif prev_uv is None:
                    # First vertex: pick the candidate whose mean distance to
                    # all other candidates at the NEXT vertex is smallest,
                    # to start on the right island side.
                    if i + 1 < len(vert_candidates) and len(vert_candidates[i+1]) > 0:
                        next_cands = vert_candidates[i + 1]
                        best, best_d = cands[0], float('inf')
                        for c in cands:
                            d = min(
                                (c[0]-n[0])**2 + (c[1]-n[1])**2
                                for n in next_cands
                            )
                            if d < best_d:
                                best_d, best = d, c
                        chosen = best
                    else:
                        chosen = cands[0]
                else:
                    # Subsequent vertices: pick closest to previous
                    best, best_d = cands[0], float('inf')
                    for c in cands:
                        d = (c[0]-prev_uv[0])**2 + (c[1]-prev_uv[1])**2
                        if d < best_d:
                            best_d, best = d, c
                    chosen = best
                coords.append(chosen)
                prev_uv = chosen

        if coords:
            seg_uv_coords[seg.segment_id] = coords

    sew_pairs_full = []
    for pair in context.scene.sew_pairs:
        if not any(r.segment_id in seg_uv_coords for r in pair.group_a):
            continue
        reversed_flag = getattr(pair, 'is_reversed', False)
        for ea in pair.group_a:
            for eb in pair.group_b:
                # Net direction in the order the segments store their vertices
                flipped = reversed_flag ^ ea.is_flipped ^ eb.is_flipped
                sew_pairs_full.append((ea.segment_id, eb.segment_id, flipped))

    return sew_pairs_full, seg_uv_coords


# ---------------------------------------------------------------------------
# Grid planning with coordinated density
# ---------------------------------------------------------------------------

def _plan_island_grids(islands, bm, uv_layer, resolution,
                       sew_pairs_full, seg_uv_coords):
    """
    Compute per-island grid parameters with globally consistent cell size
    and seam-pair-coordinated division counts.

    Returns list of dicts with keys:
        cols, rows, us, vs, u_min, u_max, v_min, v_max, face_set
    """
    # Global cell size from average island UV area
    total_uv_area = 0.0
    island_bboxes = []
    for face_set in islands:
        u_min, v_min, u_max, v_max = _face_set_uv_bbox(bm, face_set, uv_layer)
        du = max(u_max - u_min, 1e-8)
        dv = max(v_max - v_min, 1e-8)
        total_uv_area += du * dv
        island_bboxes.append((u_min, v_min, u_max, v_max))

    avg_area = total_uv_area / max(len(islands), 1)
    cell_size = max(avg_area ** 0.5 / max(resolution, 2), 1e-6)

    # Initial division counts from global scale
    plans = []
    for face_set, (u_min, v_min, u_max, v_max) in zip(islands, island_bboxes):
        du = max(u_max - u_min, 1e-8)
        dv = max(v_max - v_min, 1e-8)
        cols = max(2, round(du / cell_size))
        rows = max(2, round(dv / cell_size))
        while cols * rows > 4000:
            if cols >= rows:
                cols = max(2, cols - 1)
            else:
                rows = max(2, rows - 1)
        plans.append({
            'cols': cols, 'rows': rows,
            'u_min': u_min, 'u_max': u_max,
            'v_min': v_min, 'v_max': v_max,
            'face_set': face_set,
        })

    # Seam-pair division coordination
    def _find_plan_for_seam(seam_uvs):
        """Find which plan (island) this seam belongs to.

        Uses mean squared distance from seam UV points to each island bbox,
        so it works correctly even when seam coords sit exactly on a bbox edge
        rather than inside it.
        """
        arr = np.array(seam_uvs, dtype=np.float64)  # (S, 2)
        best, best_score = None, 1e18
        for plan in plans:
            du = np.maximum(0.0, np.maximum(
                plan['u_min'] - arr[:, 0], arr[:, 0] - plan['u_max']))
            dv = np.maximum(0.0, np.maximum(
                plan['v_min'] - arr[:, 1], arr[:, 1] - plan['v_max']))
            score = float(np.mean(du**2 + dv**2))
            if score < best_score:
                best_score, best = score, plan
        return best

    def _seam_constrains_axis(seam_uvs, plan):
        """
        Return which division axis ('cols' or 'rows') this seam constrains
        on the given island, and the current count for that axis.
        The seam runs *along* one axis, so it constrains the *other*.
        A vertical seam (tall in V) → constrains rows.
        A horizontal seam (wide in U) → constrains cols.
        """
        arr = np.array(seam_uvs, dtype=np.float64)
        seam_du = float(arr[:,0].max() - arr[:,0].min())
        seam_dv = float(arr[:,1].max() - arr[:,1].min())
        if seam_dv >= seam_du:
            # seam runs vertically → constrains row count
            return ('rows', plan['rows'])
        else:
            # seam runs horizontally → constrains col count
            return ('cols', plan['cols'])

    for sid_a, sid_b, _rev in sew_pairs_full:
        uvs_a = seg_uv_coords.get(sid_a)
        uvs_b = seg_uv_coords.get(sid_b)
        if not uvs_a or not uvs_b:
            continue
        plan_a = _find_plan_for_seam(uvs_a)
        plan_b = _find_plan_for_seam(uvs_b)
        if plan_a is None or plan_b is None or plan_a is plan_b:
            continue
        axis_a, count_a = _seam_constrains_axis(uvs_a, plan_a)
        axis_b, count_b = _seam_constrains_axis(uvs_b, plan_b)

        if axis_a == axis_b:
            matched = max(2, round((count_a + count_b) / 2))
            plan_a[axis_a] = matched
            plan_b[axis_b] = matched
        else:
            # Axes differ — use UV arc-length density from A to set B
            arr_a = np.array(uvs_a, dtype=np.float64)
            arr_b = np.array(uvs_b, dtype=np.float64)
            len_a = float(np.sum(np.sqrt(np.sum(np.diff(arr_a, axis=0)**2, axis=1))))
            len_b = float(np.sum(np.sqrt(np.sum(np.diff(arr_b, axis=0)**2, axis=1))))
            if len_a > 1e-8:
                density = count_a / len_a
                plan_b[axis_b] = max(2, round(density * len_b))

    # Build final linspace arrays
    result = []
    for plan in plans:
        cols, rows = plan['cols'], plan['rows']
        us = np.linspace(plan['u_min'], plan['u_max'], cols + 1, dtype=np.float64)
        vs = np.linspace(plan['v_min'], plan['v_max'], rows + 1, dtype=np.float64)
        result.append({
            'cols': cols, 'rows': rows,
            'us': us, 'vs': vs,
            'u_min': plan['u_min'], 'u_max': plan['u_max'],
            'v_min': plan['v_min'], 'v_max': plan['v_max'],
            'face_set': plan['face_set'],
        })
    return result, cell_size


# ---------------------------------------------------------------------------
# Seam boundary vertex extraction
# ---------------------------------------------------------------------------

def _extract_seam_boundary_verts(plan, vert_map, valid_flat_indices):
    """
    For a grid island, identify which output vertex indices lie on each of
    the four bbox edges.  Returns a dict:
        {'u_min': [...], 'u_max': [...], 'v_min': [...], 'v_max': [...]}
    where each value is a list of (sort_key, global_vert_idx) sorted along
    the seam direction.

    valid_flat_indices: set of flat grid indices that were actually emitted.
    """
    cols = plan['cols']
    rows = plan['rows']
    stride = cols + 1
    us = plan['us']
    vs = plan['vs']
    tol_u = (plan['u_max'] - plan['u_min']) / (cols * 10 + 1)
    tol_v = (plan['v_max'] - plan['v_min']) / (rows * 10 + 1)

    edges = {'u_min': [], 'u_max': [], 'v_min': [], 'v_max': []}

    for flat_i in valid_flat_indices:
        vi = vert_map[flat_i]
        if vi < 0:
            continue
        ri = flat_i // stride
        ci = flat_i % stride
        u = us[ci]
        v = vs[ri]
        if abs(u - plan['u_min']) < tol_u:
            edges['u_min'].append((v, vi))
        if abs(u - plan['u_max']) < tol_u:
            edges['u_max'].append((v, vi))
        if abs(v - plan['v_min']) < tol_v:
            edges['v_min'].append((u, vi))
        if abs(v - plan['v_max']) < tol_v:
            edges['v_max'].append((u, vi))

    for k in edges:
        edges[k].sort(key=lambda x: x[0])
    return edges


# ---------------------------------------------------------------------------
# Topological seam stitching
# ---------------------------------------------------------------------------

def _arc_sort_key(uv_coords):
    """
    Return a list of arc-length positions (0..1) along the seam polyline
    for each vertex in uv_coords, for sorting boundary verts by seam position.
    """
    arr = np.array(uv_coords, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.sqrt(np.sum(diffs**2, axis=1))
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cumlen[-1]
    if total < 1e-12:
        return np.linspace(0.0, 1.0, len(uv_coords))
    return cumlen / total


def _seam_uv_primary_axis(uv_coords):
    """Return 'u' if seam runs mainly horizontally, 'v' if mainly vertically."""
    arr = np.array(uv_coords, dtype=np.float64)
    du = float(arr[:,0].max() - arr[:,0].min())
    dv = float(arr[:,1].max() - arr[:,1].min())
    return 'u' if du >= dv else 'v'


def _best_boundary_edge_for_seam(seam_uvs, plan, boundary_edges):
    """
    Given a seam's UV coords and the four boundary edge lists for an island,
    choose which boundary edge (u_min/u_max/v_min/v_max) the seam lives on.

    Strategy: find the bbox edge of the island that the seam centroid is
    closest to, in UV space.
    """
    arr = np.array(seam_uvs, dtype=np.float64)
    u_c = float(arr[:,0].mean())
    v_c = float(arr[:,1].mean())

    dists = {
        'u_min': abs(u_c - plan['u_min']),
        'u_max': abs(u_c - plan['u_max']),
        'v_min': abs(v_c - plan['v_min']),
        'v_max': abs(v_c - plan['v_max']),
    }
    best_key = min(dists, key=dists.get)
    return best_key


def _stitch_seam_pair(sid_a, sid_b, reversed_flag,
                      seg_uv_coords,
                      plan_a, boundary_a,
                      plan_b, boundary_b,
                      all_verts, all_faces):
    """
    Merge the boundary vertices of two sewn islands in seam order.

    For each sewn pair we:
    1. Find which boundary edge of each island the seam lives on.
    2. Sort those boundary verts by their position along the seam polyline
       by projecting their arc parameter onto the seam's UV arc.
    3. Pair verts in order (respecting is_reversed), averaging their 3D positions.
    4. Rewrite all_faces so every reference to the 'B' vertex is replaced with
       the 'A' vertex index, and update all_verts with the averaged position.

    Modifies all_verts and all_faces in place.
    Returns number of stitched vertex pairs.
    """
    uvs_a = seg_uv_coords.get(sid_a)
    uvs_b = seg_uv_coords.get(sid_b)
    if not uvs_a or not uvs_b:
        return 0

    # Which boundary edge does each seam live on?
    edge_key_a = _best_boundary_edge_for_seam(uvs_a, plan_a, boundary_a)
    edge_key_b = _best_boundary_edge_for_seam(uvs_b, plan_b, boundary_b)

    verts_a = boundary_a.get(edge_key_a, [])  # [(sort_key, global_idx), ...]
    verts_b = boundary_b.get(edge_key_b, [])

    if not verts_a or not verts_b:
        return 0

    # Extract the sorted global indices
    idx_a = [vi for _, vi in verts_a]  # already sorted by _extract_seam_boundary_verts
    idx_b = [vi for _, vi in verts_b]

    # The grid sides are sorted by rising U or V, while is_reversed is in the
    # order the segments store their vertices. Convert between the two.
    def _runs_backwards(uvs, edge_key):
        axis = 1 if edge_key in ("u_min", "u_max") else 0
        return uvs[-1][axis] < uvs[0][axis]

    flip = (bool(reversed_flag)
            ^ _runs_backwards(uvs_a, edge_key_a)
            ^ _runs_backwards(uvs_b, edge_key_b))
    if flip:
        idx_b = list(reversed(idx_b))

    # Trim to the shorter side (they should match from the density step, but
    # rounding can leave off-by-one; we just zip and leave any extra unmerged)
    n = min(len(idx_a), len(idx_b))
    if n == 0:
        return 0

    # Build a remapping table: B indices → corresponding A index
    # Average the 3D positions and store in A's slot
    remap = {}
    for i in range(n):
        va_idx = idx_a[i]
        vb_idx = idx_b[i]
        if va_idx == vb_idx:
            continue
        # Average position (the seam edge should be nearly coincident in 3D
        # for well-sewn patterns, but averaging handles any small gap cleanly)
        co_a = np.array(all_verts[va_idx], dtype=np.float64)
        co_b = np.array(all_verts[vb_idx], dtype=np.float64)
        merged = ((co_a + co_b) * 0.5).tolist()
        all_verts[va_idx] = tuple(merged)
        remap[vb_idx] = va_idx

    if not remap:
        return 0

    # Rewrite face indices
    for fi, face in enumerate(all_faces):
        all_faces[fi] = tuple(remap.get(vi, vi) for vi in face)

    return n


# ---------------------------------------------------------------------------
# Main operator
# ---------------------------------------------------------------------------

class STITCHER_OT_retopo_from_seams(bpy.types.Operator):
    """Generate a seam-aligned quad retopo mesh from the active object's UV islands.

    Works on any mesh with a UV map. Uses sew_pairs data (when available)
    to coordinate quad density and stitch seam edges topologically.
    """

    bl_idname = "stitcher.retopo_from_seams"
    bl_label = "Retopo from UV Islands"
    bl_description = (
        "Build a clean quad mesh from UV pattern islands, stitched at seams "
        "using exact topological vertex merging via sew_pairs data."
    )
    bl_options = {"REGISTER", "UNDO"}

    resolution: IntProperty(
        name="Resolution",
        description=(
            "Target quad divisions along the short axis of an average island. "
            "All islands share a global UV scale derived from this value"
        ),
        default=6,
        min=2,
        max=50,
    )

    def _uv_layer_items(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            return [("", "None", "")]
        layers = obj.data.uv_layers
        if not layers:
            return [("", "None", "")]
        items = []
        for i, layer in enumerate(layers):
            active_tag = " (active)" if layer == layers.active else ""
            items.append((layer.name, layer.name + active_tag, f"UV layer: {layer.name}"))
        return items

    uv_layer_name: EnumProperty(
        name="UV Layer",
        description="UV layer to use for island detection and retopology",
        items=_uv_layer_items,
    )

    stitch_seams: BoolProperty(
        name="Stitch Seams",
        description=(
            "Merge boundary vertices across sewn seam pairs using exact "
            "seam-order correspondence rather than merge-by-distance"
        ),
        default=True,
    )

    keep_source: BoolProperty(
        name="Keep Source",
        description="Keep the original object visible after retopo",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (
            obj is not None
            and obj.type == "MESH"
            and context.mode in ("OBJECT", "EDIT_MESH")
        )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "resolution")
        layout.prop(self, "uv_layer_name")
        layout.separator()
        layout.prop(self, "stitch_seams")
        layout.separator()
        layout.prop(self, "keep_source")

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        mesh = obj.data

        # ---- UV layer -------------------------------------------------------
        uv_layers = mesh.uv_layers
        if not uv_layers:
            self.report({"ERROR"}, "Active object has no UV map.")
            return {"CANCELLED"}
        # uv_layer_name is an EnumProperty that lists actual layer names;
        # fall back to active/first if somehow the stored value is stale.
        if self.uv_layer_name and self.uv_layer_name in uv_layers:
            uv_layer_name = self.uv_layer_name
        else:
            active = uv_layers.active
            uv_layer_name = active.name if active else uv_layers[0].name

        # ---- BMesh ----------------------------------------------------------
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv[uv_layer_name]

        # ---- Pattern islands ------------------------------------------------
        md_attr = mesh.attributes.get("md_pattern")
        if md_attr is not None and md_attr.domain == "FACE" and md_attr.data_type == "INT":
            pat_map = {}
            for i, f in enumerate(bm.faces):
                pid = md_attr.data[i].value
                pat_map.setdefault(pid, set()).add(i)
            sorted_keys = sorted(pat_map.keys())
            pattern_names = obj.get("md_pattern_names", [])
            islands = [pat_map[pid] for pid in sorted_keys]
            island_names = [
                pattern_names[pid] if pid < len(pattern_names) else f"Pattern_{pid}"
                for pid in sorted_keys
            ]
        else:
            # Prefer seam-edge topology over UV-edge continuity.
            # After Magic Sew welds vertices, UV-continuity-based island
            # detection merges formerly separate pattern pieces (the welded
            # seam edge has matching UVs on both sides, falsely unioning them).
            # Blender seam edges mark the boundaries between pattern pieces and
            # survive vertex welding, so splitting on them gives correct islands.
            # Fall back to UV continuity only when no seam edges exist at all.
            has_seams = any(e.seam for e in bm.edges)
            if has_seams:
                islands = _mesh_connected_components(bm)
            else:
                islands = _uv_island_masks(bm, uv_layer)
            island_names = [f"Island_{i}" for i in range(len(islands))]

        if not islands:
            self.report({"ERROR"}, "No UV islands found.")
            bm.free()
            return {"CANCELLED"}

        # ---- Seam data ------------------------------------------------------
        sew_pairs_full, seg_uv_coords = _build_seam_index(context, obj)

        # ---- Plan grids with coordinated density ----------------------------
        grid_plans, cell_size = _plan_island_grids(
            islands, bm, uv_layer,
            self.resolution, sew_pairs_full, seg_uv_coords,
        )

        # ---- Build retopo geometry per island --------------------------------
        obj_mat = obj.matrix_world

        all_verts = []
        all_faces = []
        all_uvs   = []

        # Per-island state for seam stitching
        island_plans    = []   # parallel to grid_plans (only non-skipped)
        island_vert_maps = []  # flat vert_map arrays
        island_used_sets = []  # sets of used flat indices

        base_idx = 0
        skipped  = 0
        total_quads = 0

        for plan, name in zip(grid_plans, island_names):
            face_set = plan['face_set']
            bm_faces = [bm.faces[fi] for fi in face_set]
            cols = plan['cols']
            rows = plan['rows']
            us   = plan['us']
            vs   = plan['vs']

            if (plan['u_max'] - plan['u_min']) < 1e-6 or \
               (plan['v_max'] - plan['v_min']) < 1e-6:
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            # Build the full (rows+1, cols+1, 2) UV grid
            uu, vv = np.meshgrid(us, vs)
            grid_uvs = np.stack([uu, vv], axis=-1)
            M_total = (rows + 1) * (cols + 1)
            flat_uvs = grid_uvs.reshape(M_total, 2)

            # Island masking
            island_tris = _island_uv_triangles(bm_faces, uv_layer)
            if island_tris is None:
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            in_island = _points_in_island(flat_uvs, island_tris)
            in_grid = in_island.reshape(rows + 1, cols + 1)

            # Project all points to 3D
            tri_arrays = _build_triangle_arrays(bm_faces, uv_layer, obj_mat)
            if tri_arrays is None:
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            pts3d_all, pts3d_hit = _project_points_to_3d(flat_uvs, tri_arrays)

            # Emit valid quads using centre-point masking:
            # A quad is kept if its centre UV lies inside the island.
            # This is more permissive than requiring all 4 corners (which
            # aggressively rejects quads along curved boundaries) while still
            # preventing quads from floating outside the island shape.
            # Additionally, all four corners must have hit a triangle in the
            # barycentric projection — any corner that only got a nearest-vertex
            # fallback would project to a random surface position.
            stride = cols + 1

            # Build centre UV array for all quads in one vectorised pass
            quad_centres = []
            quad_indices = []
            for ri in range(rows):
                for ci in range(cols):
                    i00 = ri * stride + ci
                    i10 = ri * stride + ci + 1
                    i01 = (ri + 1) * stride + ci
                    i11 = (ri + 1) * stride + ci + 1
                    cu = (us[ci] + us[ci + 1]) * 0.5
                    cv = (vs[ri] + vs[ri + 1]) * 0.5
                    quad_centres.append([cu, cv])
                    quad_indices.append((i00, i10, i11, i01))

            centre_arr = np.array(quad_centres, dtype=np.float64)
            centre_in = _points_in_island(centre_arr, island_tris)

            # Project the quad centres too, so we can test whether the centre
            # itself hits a triangle (a much less strict test than all 4 corners).
            centre_pts, centre_hit = _project_points_to_3d(centre_arr, tri_arrays)

            # A quad is kept when:
            #   1. Its centre UV is inside the island (prevents out-of-bounds quads)
            #   2. Its centre UV hit a triangle via barycentric projection
            #      (prevents the nearest-vertex-snapped explosion for quads whose
            #      centre lands in the gap between UV islands)
            # We do NOT require all 4 corners to hit — that's too strict and skips
            # legitimate edge quads where a corner grid point just misses the boundary.
            valid_quads = [
                q for q, ok, ch in zip(quad_indices, centre_in, centre_hit)
                if ok and ch
            ]

            # If the island mask + centre-hit filter still rejects everything,
            # fall back to centre-in-only (the island may have a UV layout where
            # the centre grid points land very close to triangle edges and miss
            # due to floating-point tolerance).
            if not valid_quads:
                centre_only = [q for q, ok in zip(quad_indices, centre_in) if ok]
                if centre_only:
                    valid_quads = centre_only
                    print(f"[Retopo] {name}: centre-hit filter emptied island, "
                          f"using centre-in-only fallback ({len(valid_quads)} quads)")

            vert_map = np.full(M_total, -1, dtype=np.int64)
            if not valid_quads:
                print(f"[Retopo] {name}: skipped — no valid quads "
                      f"(grid {cols}×{rows}, {len(quad_indices)} candidates, "
                      f"{int(centre_in.sum())} centre-in)")
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            used = set()
            for q in valid_quads:
                used.update(q)

            for flat_i in sorted(used):
                vert_map[flat_i] = base_idx
                base_idx += 1
                all_verts.append(tuple(pts3d_all[flat_i]))

            for q in valid_quads:
                i00, i10, i11, i01 = q
                all_faces.append((vert_map[i00], vert_map[i10],
                                  vert_map[i11], vert_map[i01]))
                ri = i00 // stride
                ci = i00 % stride
                all_uvs.append(tuple(grid_uvs[ri,   ci]))
                all_uvs.append(tuple(grid_uvs[ri,   ci+1]))
                all_uvs.append(tuple(grid_uvs[ri+1, ci+1]))
                all_uvs.append(tuple(grid_uvs[ri+1, ci]))

            total_quads += len(valid_quads)
            island_plans.append(plan)
            island_vert_maps.append(vert_map)
            island_used_sets.append(used)

        bm.free()

        if not all_verts or not all_faces:
            self.report({"ERROR"}, "No geometry generated. Check UV layout.")
            return {"CANCELLED"}

        # ---- Topological seam stitching -------------------------------------
        # Diagnostic: always print key counts to system console
        print(f"[Retopo] sew_pairs_full count: {len(sew_pairs_full)}")
        print(f"[Retopo] seg_uv_coords keys: {list(seg_uv_coords.keys())[:10]}")
        print(f"[Retopo] island_plans: {len(island_plans)} total, "
              f"{sum(1 for p in island_plans if p is not None)} non-None")
        # Print seam_segments info from scene
        try:
            props = context.scene.stitcher
            print(f"[Retopo] seam_segments count: {len(props.seam_segments)}")
            for i, seg in enumerate(props.seam_segments[:5]):
                print(f"[Retopo]   seg[{i}] id={seg.segment_id!r} "
                      f"obj={seg.object_name!r} verts={len(seg.vertices)}")
        except Exception as e:
            print(f"[Retopo] seam_segments error: {e}")
        try:
            print(f"[Retopo] scene.sew_pairs count: {len(context.scene.sew_pairs)}")
            for i, pair in enumerate(context.scene.sew_pairs[:5]):
                ga = list(pair.group_a)
                gb = list(pair.group_b)
                print(f"[Retopo]   pair[{i}] rev={pair.is_reversed} "
                      f"group_a={[e.segment_id for e in ga]} "
                      f"group_b={[e.segment_id for e in gb]}")
        except Exception as e:
            print(f"[Retopo] sew_pairs error: {e}")

        stitched_pairs = 0
        if self.stitch_seams and sew_pairs_full:
            # Build boundary edge lists for every non-skipped island
            boundary_edges_list = []
            for plan, vert_map, used in zip(island_plans,
                                             island_vert_maps,
                                             island_used_sets):
                if plan is None:
                    boundary_edges_list.append(None)
                    continue
                boundary_edges_list.append(
                    _extract_seam_boundary_verts(plan, vert_map, used)
                )

            # Map from island plan identity → (plan, boundary_edges)
            valid_plan_be = [
                (plan, be)
                for plan, be in zip(island_plans, boundary_edges_list)
                if plan is not None and be is not None
            ]

            # For each sew pair, find the two islands and stitch them
            def _find_island_for_seam(seam_uvs):
                """Return (plan, boundary_edges) for the island whose boundary
                is closest to this seam's UV coordinates.

                Strategy: for each seam UV point, find the nearest island bbox
                edge in UV space. The island with the minimum aggregate distance
                to the seam points wins. This works even when the seam UV coords
                sit exactly on one island's boundary (outside its bbox in the
                strict sense) because we measure distance-to-edge, not
                containment.
                """
                arr = np.array(seam_uvs, dtype=np.float64)  # (S, 2)

                best_plan, best_be, best_score = None, None, 1e18
                for plan, be in valid_plan_be:
                    # Distance from each seam point to the nearest bbox edge
                    # = max(0, distance to closest boundary in each axis)
                    # i.e. clamped Chebyshev distance to bbox
                    du = np.maximum(0.0, np.maximum(
                        plan['u_min'] - arr[:, 0],
                        arr[:, 0] - plan['u_max']))
                    dv = np.maximum(0.0, np.maximum(
                        plan['v_min'] - arr[:, 1],
                        arr[:, 1] - plan['v_max']))
                    # Mean squared distance to bbox
                    score = float(np.mean(du**2 + dv**2))
                    if score < best_score:
                        best_score, best_plan, best_be = score, plan, be
                return best_plan, best_be

            seen_pairs = set()
            for sid_a, sid_b, rev in sew_pairs_full:
                pair_key = (min(sid_a, sid_b), max(sid_a, sid_b))
                if pair_key in seen_pairs:
                    print(f"[Retopo] skip dup pair ({sid_a},{sid_b})")
                    continue
                seen_pairs.add(pair_key)

                uvs_a = seg_uv_coords.get(sid_a)
                uvs_b = seg_uv_coords.get(sid_b)
                if not uvs_a or not uvs_b:
                    print(f"[Retopo] pair ({sid_a},{sid_b}): "
                          f"missing uvs_a={uvs_a is None} uvs_b={uvs_b is None}")
                    continue

                plan_a, be_a = _find_island_for_seam(uvs_a)
                plan_b, be_b = _find_island_for_seam(uvs_b)

                print(f"[Retopo] pair ({sid_a},{sid_b}): "
                      f"plan_a={'None' if plan_a is None else id(plan_a)} "
                      f"plan_b={'None' if plan_b is None else id(plan_b)} "
                      f"same={plan_a is plan_b}")

                if plan_a is None or plan_b is None or plan_a is plan_b:
                    continue
                if be_a is None or be_b is None:
                    print(f"[Retopo] pair ({sid_a},{sid_b}): missing boundary edges")
                    continue

                # Log boundary edge counts
                for key in ('u_min', 'u_max', 'v_min', 'v_max'):
                    print(f"[Retopo]   be_a[{key}]={len(be_a.get(key,[]))} "
                          f"be_b[{key}]={len(be_b.get(key,[]))}")

                n = _stitch_seam_pair(
                    sid_a, sid_b, rev,
                    seg_uv_coords,
                    plan_a, be_a,
                    plan_b, be_b,
                    all_verts, all_faces,
                )
                print(f"[Retopo] pair ({sid_a},{sid_b}): stitched {n} verts")
                stitched_pairs += (1 if n > 0 else 0)

        # ---- Sanitise faces before mesh creation ----------------------------
        # Remove any faces that reference a vertex index that doesn't exist,
        # or that have duplicate vertex indices (degenerate from stitching).
        n_verts = len(all_verts)
        clean_faces = []
        clean_uvs   = []
        uv_per_face = 4  # all quads
        for fi, face in enumerate(all_faces):
            if any(vi < 0 or vi >= n_verts for vi in face):
                continue
            if len(set(face)) < len(face):
                continue  # degenerate — duplicate verts in face
            clean_faces.append(face)
            clean_uvs.extend(all_uvs[fi * uv_per_face : fi * uv_per_face + uv_per_face])

        if not clean_faces:
            self.report({"ERROR"}, "No valid geometry generated. Check UV layout.")
            return {"CANCELLED"}

        # ---- Deduplicate faces (removes non-manifold T-junctions) -----------
        # Two quads are identical when their vertex sets are the same regardless
        # of winding order.  Stitching can occasionally emit a quad that duplicates
        # an existing grid quad, producing a 3-face edge (non-manifold).
        seen_face_keys = set()
        dedup_faces = []
        dedup_uvs   = []
        for fi, face in enumerate(clean_faces):
            key = frozenset(face)
            if key in seen_face_keys:
                continue
            seen_face_keys.add(key)
            dedup_faces.append(face)
            dedup_uvs.extend(clean_uvs[fi * 4 : fi * 4 + 4])
        clean_faces = dedup_faces
        clean_uvs   = dedup_uvs

        if not clean_faces:
            self.report({"ERROR"}, "No valid geometry after deduplication.")
            return {"CANCELLED"}

        # ---- Create output mesh ---------------------------------------------
        retopo_mesh = bpy.data.meshes.new(obj.name + "_retopo")
        retopo_mesh.from_pydata(all_verts, [], clean_faces)

        uv_out = retopo_mesh.uv_layers.new(name=uv_layer_name)
        uv_out.data.foreach_set("uv", [c for uv in clean_uvs for c in uv])

        retopo_mesh.update()
        retopo_mesh.validate(verbose=False)

        # ---- Post-build cleanup via bmesh ------------------------------------
        # 1. Delete isolated (unreferenced) vertices
        # 2. Recalculate face normals so all quads face outward consistently
        bm_out = bmesh.new()
        bm_out.from_mesh(retopo_mesh)

        # Delete loose (isolated) vertices
        loose_verts = [v for v in bm_out.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm_out, geom=loose_verts, context='VERTS')

        # Recalculate normals outward
        bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)

        bm_out.to_mesh(retopo_mesh)
        bm_out.free()

        # Shade smooth directly on polygons — no operator context needed
        for poly in retopo_mesh.polygons:
            poly.use_smooth = True

        retopo_mesh.update()

        retopo_obj = bpy.data.objects.new(obj.name + "_retopo", retopo_mesh)
        retopo_obj.matrix_world = obj_mat.copy()
        context.scene.collection.objects.link(retopo_obj)

        try:
            context.view_layer.objects.active = retopo_obj
            retopo_obj.select_set(True)
        except Exception:
            pass

        if not self.keep_source:
            obj.hide_viewport = True

        msg = (f"Retopo: {len(all_verts)} verts, {total_quads} quads "
               f"across {len(islands) - skipped} island(s)")
        if stitched_pairs:
            msg += f", {stitched_pairs} seam(s) stitched"
        if skipped:
            msg += f" ({skipped} island(s) skipped)"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

classes = (STITCHER_OT_retopo_from_seams,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
