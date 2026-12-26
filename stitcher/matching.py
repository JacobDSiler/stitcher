"""Find sewing by geometry, for garments with no MD project file.

Two open edges belong together when both their ends coincide. Matching whole
edges rather than single vertices keeps corners, where several pieces meet,
from being confused.
"""

import numpy as np
from mathutils.kdtree import KDTree

from .detection import boundary_loops


def find_touching_seams(obj, max_distance):
    """Runs of open edges that lie on top of each other.

    Returns (indices_a, indices_b, mean_distance), matched one to one.
    Distances are in world units.
    """
    loops = boundary_loops(obj)
    matrix = np.array(obj.matrix_world)
    verts = obj.data.vertices

    points, home = [], []
    for k, loop in enumerate(loops):
        for i, v in enumerate(loop["verts"]):
            points.append((matrix @ np.append(np.array(verts[v].co), 1.0))[:3])
            home.append((k, i))
    if not points:
        return []
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    offset = np.cumsum([0] + [len(l["verts"]) for l in loops]).tolist()

    near = [
        {home[j]: d for _co, j, d in tree.find_range(p, max_distance)} for p in points
    ]

    def edge_count(k):
        return len(loops[k]["verts"]) - (0 if loops[k]["closed"] else 1)

    def ends(k, i):
        n = len(loops[k]["verts"])
        return i, (i + 1) % n

    best = {}
    for k, loop in enumerate(loops):
        n_edges = edge_count(k)
        for i in range(n_edges):
            a0, a1 = ends(k, i)
            options = []
            close1 = near[offset[k] + a1]
            for (kb, b0), d0 in near[offset[k] + a0].items():
                nb = len(loops[kb]["verts"])
                for step in (-1, 1):
                    b1 = b0 + step
                    if loops[kb]["closed"]:
                        b1 %= nb
                    d1 = close1.get((kb, b1))
                    if d1 is None:
                        continue
                    edge = b1 if step == -1 else b0
                    if kb == k and edge == i:
                        continue
                    options.append((d0 + d1, kb, edge, step))
            if options:
                best[(k, i)] = min(options)

    runs, seen = [], set()

    def partner(key):
        hit = best.get(key)
        if hit is None or key in seen:
            return None
        back = best.get((hit[1], hit[2]))
        if back is None or (back[1], back[2]) != key or (hit[1], hit[2]) in seen:
            return None
        return hit

    for k in range(len(loops)):
        n_edges = edge_count(k)
        if not n_edges:
            continue
        # Begin at a break in the matching, so a run never starts half way.
        begin = 0
        for i in range(n_edges):
            here, prev = best.get((k, i)), best.get((k, (i - 1) % n_edges))
            if here and (
                prev is None or prev[1] != here[1] or prev[3] != here[3]
                or abs(prev[2] - here[2]) not in (1, edge_count(here[1]) - 1)
            ):
                begin = i
                break
        run = None
        for offset_i in range(n_edges):
            i = (begin + offset_i) % n_edges
            hit = partner((k, i))
            if hit is None:
                run = None
                continue
            cost, kb, edge, step = hit
            a0, a1 = ends(k, i)
            b_low, b_high = ends(kb, edge)
            b0, b1 = (b_high, b_low) if step == -1 else (b_low, b_high)
            seen.update({(k, i), (kb, edge)})
            if run and run["k"] == (k, kb, step) and run["a"][-1] == a0 and run["b"][-1] == b0:
                run["a"].append(a1)
                run["b"].append(b1)
                run["cost"].append(cost / 2)
            else:
                run = {"k": (k, kb, step), "a": [a0, a1], "b": [b0, b1], "cost": [cost / 2]}
                runs.append(run)

    return [
        (
            [loops[r["k"][0]]["verts"][i] for i in r["a"]],
            [loops[r["k"][1]]["verts"][i] for i in r["b"]],
            float(np.mean(r["cost"])),
        )
        for r in runs
    ]
