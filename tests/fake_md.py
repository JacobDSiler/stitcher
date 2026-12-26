"""Writes a small .zprj with the same tagged layout Marvelous Designer uses.

The garment is a tube: a front and a back panel, each draped as half a
cylinder and sewn at both sides, plus one pattern left flat in the 2D window.
"""

import io
import math
import struct
import zipfile

import numpy as np


def panel(columns, rows, width=300.0, height=400.0):
    """Grid pattern. Outline vertices come first, in order, as in MD files."""
    ring = [(c, 0) for c in range(columns)]
    ring += [(columns, r) for r in range(rows)]
    ring += [(c, rows) for c in range(columns, 0, -1)]
    ring += [(0, r) for r in range(rows, 0, -1)]
    cells = ring + [(c, r) for r in range(1, rows) for c in range(1, columns)]
    index = {cell: i for i, cell in enumerate(cells)}
    flat = np.array([(c / columns * width, r / rows * height) for c, r in cells], "<f4")
    tris = []
    for r in range(rows):
        for c in range(columns):
            a, b, d, e = (index[k] for k in ((c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)))
            tris += [(a, b, d), (a, d, e)]
    return flat, np.array(tris, "<u4"), index


def drape(flat, start_angle, width=300.0):
    radius = width / math.pi
    angle = start_angle + flat[:, 0] / width * math.pi
    return np.stack([radius * np.cos(angle), flat[:, 1], -radius * np.sin(angle)], 1).astype("<f4")


def _pattern(name, flat, tris, position):
    tag = name.encode()
    return (
        b"mapFabricShape2D" + b"qsName" + tag + b"qsTrimTypeUTF8None"
        + b"mapMesh2D"
        + b"uiVertexCount2D" + struct.pack("<I", len(flat))
        + b"uiTriangleCount" + struct.pack("<I", len(tris))
        + b"baRest" + flat.tobytes()
        + b"baTri" + tris.tobytes()
        + b"baPosition3D" + position.tobytes()
        + b"bNormalFlippedPattern"
    )


def _seam(side0, side1):
    out = b"listSeamLinePair"
    for k, side in enumerate((side0, side1)):
        out += b"mapSeamLine%d" % k + b"fRatioEnd" + struct.pack("<f", 1.0)
        out += b"fRatioStart" + struct.pack("<f", 0.0)
        out += b"arrMeshPointIndex" + struct.pack("<IB", len(side), 4)
        out += struct.pack(f"<{len(side)}I", *side) + b"zEnd"
    return out


def build(columns=8, rows=12):
    front, tris, index = panel(columns, rows)
    left = [index[(0, r)] for r in range(rows + 1)]
    right = [index[(columns, r)] for r in range(rows + 1)]
    pocket, pocket_tris, _ = panel(3, 3, 80.0, 80.0)
    flat_pocket = np.c_[pocket, np.zeros(len(pocket))].astype("<f4")
    pac = b"CLOHEADER" + b"".join((
        _pattern("Front", front, tris, drape(front, 0.0)),
        _pattern("Back", front + np.array([400, 0], "<f4"), tris, drape(front, math.pi)),
        _pattern("Pocket", pocket + np.array([800, 0], "<f4"), pocket_tris, flat_pocket),
        _seam(right, left),
        _seam(left, right),
    ))
    # The mirrored copy of a seam that MD also writes: must not sew twice.
    return pac + _seam(right, left)


def write(path, **size):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("garment.pac", build(**size))
    with zipfile.ZipFile(path, "w") as z:
        # MD Personal puts its own header in front of the inner zip.
        z.writestr("garment.zpac", b"MDPERSONALHEADER" + inner.getvalue())
    return path


def build_tiers(tiers=4, columns=8, rows=6, strangers=0):
    """A tiered skirt: many pieces, sewn at the sides and to the next tier.

    ``strangers`` adds seams that belong to no piece, as when the file also
    holds sewing for patterns that were never arranged.
    """
    flat, tris, index = panel(columns, rows, 300.0, 100.0)
    left = [index[(0, r)] for r in range(rows + 1)]
    right = [index[(columns, r)] for r in range(rows + 1)]
    bottom = [index[(c, 0)] for c in range(columns + 1)]
    top = [index[(c, rows)] for c in range(columns + 1)]
    parts = []
    for k in range(tiers):
        for side, start in (("Front", 0.0), ("Back", math.pi)):
            position = drape(flat, start)
            position[:, 1] += 100.0 * k
            offset = np.array([400 * len(parts), 0], "<f4")
            parts.append(_pattern(f"{side}{k}", flat + offset, tris, position))
    # One record per actual sewing: both sides of the tube, front and back tops
    seams = [_seam(right, left)] * (2 * tiers) + [_seam(top, bottom)] * (2 * tiers - 2)
    for k in range(strangers):
        run = list(range(k, k + 5))
        seams.append(_seam(run, [i * 1 + 3 for i in run][::-1]))
    return b"".join(parts + seams)


def write_tiers(path, **size):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("garment.pac", build_tiers(**size))
    return path
