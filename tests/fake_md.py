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


def build_half(columns=6, rows=12):
    """The right half of the same tube: half a front and half a back, sewn at the side
    and open in the middle of the body."""
    flat, tris, index = panel(columns, rows, 150.0)
    edge = {side: [index[(side, r)] for r in range(rows + 1)] for side in (0, columns)}
    return b"CLOHEADER" + b"".join((
        _pattern("Front", flat, tris, drape(flat, 0.0)),
        _pattern("Back", flat + np.array([400, 0], "<f4"), tris, drape(flat, 1.5 * math.pi)),
        _seam(edge[0], edge[columns]),
    ))


def write(path, make=None, **size):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("garment.pac", (make or build)(**size))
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


# ---------------------------------------------------------------------------
# The real container: every value is stored with its name, type and size
# ---------------------------------------------------------------------------


def encode(value):
    """(type, bytes) of one value, as MD writes them."""
    if isinstance(value, bool):
        return 0x01, bytes([value])
    if isinstance(value, int):
        return 0x05, struct.pack("<I", value)
    if isinstance(value, float):
        return 0x06, struct.pack("<f", value)
    if isinstance(value, str):
        return 0x0F, value.encode()
    if isinstance(value, bytes):
        return 0x0F, value
    if isinstance(value, tuple):
        return {2: 0x0A, 3: 0x0B, 4: 0x0C}[len(value)], struct.pack(f"<{len(value)}f", *value)
    if isinstance(value, np.ndarray):
        return 0x15, struct.pack("<IB", len(value), 0x05) + value.astype("<u4").tobytes()
    if isinstance(value, list):
        if not value:
            return 0x14, struct.pack("<I", 0)
        items = [encode(v) for v in value]
        sizes = struct.pack(f"<{len(items)}I", *(len(b) for _t, b in items))
        return 0x14, struct.pack("<IB", len(items), items[0][0]) + sizes + b"".join(b for _t, b in items)
    keys = [k.encode() for k in value]
    items = [encode(v) for v in value.values()]
    return 0x16, (
        bytes([len(keys)]) + bytes(map(len, keys)) + bytes(t for t, _b in items)
        + struct.pack(f"<{len(items)}I", *(len(b) for _t, b in items))
        + b"".join(k + b for k, (_t, b) in zip(keys, items))
    )


def _tagged_pattern(name, flat, tris, position, fabric=0):
    return {
        "mapElement": {"qsName": name},
        "baPosition3D": position.astype("<f4").tobytes(),
        "mapFabricShape2D": {
            "iFabricIndex": fabric,
            "mapMesh2D": {
                "uiVertexCount2D": len(flat), "uiTriangleCount": len(tris),
                "baRest": flat.astype("<f4").tobytes(), "baTex": flat.astype("<f4").tobytes(),
                "baTri": tris.astype("<u4").tobytes(),
            },
        },
    }


def _tagged_seam(a, run_a, b, run_b, active=True):
    pair = {"bActive": active}
    for k, (piece, run) in enumerate(((a, run_a), (b, run_b))):
        pair[f"mapSeamLine{k}"] = {
            "arrMeshPointIndex": np.array(run), "mapParamLine": {"uiSelfIndex": piece},
        }
    return pair


def _tagged_fabric(name, color, textures=()):
    return {
        "qsFabricName": name,
        "mapPhysical": {"fSuK": 100000.0, "fBuK": 2000.0, "fDensity": 0.0003, "qsPhysicalPropertyName": "Cotton"},
        "mapColorwayInfo": {
            "uiCurrentCoordinationIndex": 1,
            "listColorwayInfo": [
                {"listFaceMaterial": [{"mapBaseColor": {"v4Color": c}, "fMetalness": 0.0, "fGlossiness": 0.4,
                                       "iNormalIntensityInPercentage": 50,
                                       "listTexture": [
                                           {"enType": kind, "qsFileName": file, "v2Size": (100.0, 50.0),
                                            "fSignedAngle": 90.0, "v2Translation": (0.0, 0.0)}
                                           for kind, file in textures]}]}
                for c in ((0.0, 0.0, 0.0, 1.0), color)
            ],
        },
    }


def disc(centre, radius, lift=2.0):
    out = centre * np.array([1, 0, 1]) / np.linalg.norm(centre * np.array([1, 0, 1]))
    side = np.array([out[2], 0, -out[0]])
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = radius * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.array([0, 1, 0]))
    return np.concatenate([centre + out * lift + ring, centre + out * (lift + 3) + ring])


def build_shirt(columns=8, rows=12):
    """The tube again, with a patch sewn to points in the middle of the front.

    The pieces are not at the start of the list, and one is a button, so
    using a piece's place in the file by mistake gives wrong seams.
    """
    front, tris, index = panel(columns, rows)
    left = [index[(0, r)] for r in range(rows + 1)]
    right = [index[(columns, r)] for r in range(rows + 1)]
    small, small_tris, small_index = panel(3, 3)
    grid = {small_index[(c, r)]: index[(c + 3, r + 4)] for r in range(4) for c in range(4)}
    under = np.array([grid[i] for i in range(len(small))])
    draped = drape(front, 0.0)
    out = draped[under] * np.array([1.005, 1.0, 1.005], "<f4")
    around = [small_index[k] for k in ((0, 3), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3))]
    flat = np.c_[front, np.zeros(len(front))]
    seams = [
        _tagged_seam(1, right, 3, left),
        _tagged_seam(1, left, 3, right),
        _tagged_seam(4, around, 1, [grid[i] for i in around]),
        _tagged_seam(3, right, 1, left),              # the first one again, sides swapped
        _tagged_seam(1, left, 1, right, active=False),
        _tagged_seam(2, left, 1, left),               # to a piece never arranged
    ]
    return encode({
        "listFabric": [
            _tagged_fabric("Plain", (0.5, 0.5, 0.5, 1.0)),
            _tagged_fabric("Printed", (1.0, 1.0, 1.0, 1.0), [(0, "print.png"), (4, "lost.png")]),
        ],
        "mapPatternEditor": {
            "mapPatternList": {"listPattern": [
                {   # a button on the front, 2 mm above it
                    "enPatternType": 2, "uiButtonHeadStyleIndex": 0,
                    "baPosition3D": disc(draped[tris[40]].mean(0), 10.0).astype("<f4").tobytes(),
                    "listButtonSewingArea": [{"enAttachedSide": 0, "mapCenter": {
                        "uiPatternSelfIndex": 1, "iTriIndex": 40, "v3ABC": (1 / 3, 1 / 3, 1 / 3)}}],
                },
                _tagged_pattern("Front", front, tris, draped),
                _tagged_pattern("Spare", front, tris, flat),
                _tagged_pattern("Back", front, tris, drape(front, math.pi)),
                _tagged_pattern("Patch", front[under], small_tris, out, fabric=1),
            ]},
            "mapSeamLinePairGroup": {"listSeamLinePairGroup": [{"mapSeamLinePairList": {"listSeamLinePair": seams}}]},
        },
    })[1]


def png(width=2, height=2):
    import zlib

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\0" + b"\xff\0\0" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def write_shirt(path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("garment.pac", build_shirt())
        z.writestr("print.png", png())
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("garment.zpac", b"MDPERSONALHEADER" + inner.getvalue())
    return path


def avatar(radius=80.0, low=0.0, high=1400.0, sides=24, rows=20):
    """A post for a body, in an .avt as MD writes it: pictures, then a zip."""
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    verts = np.array([(radius * np.cos(a), y, radius * np.sin(a)) for y in np.linspace(low, high, rows) for a in turn], "<f4")
    tris = []
    for r in range(rows - 1):
        for k in range(sides):
            a, b = r * sides + k, r * sides + (k + 1) % sides
            tris += [(a, a + sides, b), (b, a + sides, b + sides)]
    tree = {"uiVersion": 9, "listSkinController": [{
        "mapElement": {"qsName": b"body"},
        "mapMesh": {"baPosition": verts.tobytes(), "baIndex": np.array(tris, "<u4").tobytes(), "bCollidable": True},
    }]}
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("body.dan", encode(tree)[1])
    return b" AVT        CLO " + png() + inner.getvalue()


def add_avatar(path, **shape):
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("body.avt", avatar(**shape))
    return path
