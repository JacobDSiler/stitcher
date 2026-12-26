"""What an MD project says about its garment: pieces, sewing and fabrics.

Everything is read by name from the file's own tree (see ``pac``), so nothing
is guessed. Does not use ``bpy``: this runs in a background thread.
"""

import io
import os
import zipfile
from dataclasses import dataclass, field

import numpy as np

from . import pac

# enType of a fabric texture
TEXTURE_KINDS = {0: "color", 4: "normal", 5: "height", 11: "roughness", 12: "metallic", 21: "opacity"}

# mapPhysical fields worth keeping, with plain names
PHYSICS = {
    "fSuK": "stretch_weft", "fSvK": "stretch_warp", "fHK": "shear",
    "fBuK": "bend_weft", "fBvK": "bend_warp", "fBhK": "bend_bias",
    "fDensity": "density", "fFriction": "friction", "fThickness": "thickness",
    "fIDS": "damping", "fBucklingStiffnessU": "buckling_weft", "fBucklingStiffnessV": "buckling_warp",
}


@dataclass
class Piece:
    index: int
    name: str
    verts: np.ndarray    # draped, mm, Y up
    tris: np.ndarray
    layout: np.ndarray   # flat pattern in the 2D window, mm
    texture: np.ndarray  # fabric coordinates, mm
    fabric: int
    info: dict = field(default_factory=dict)


@dataclass
class Texture:
    kind: str
    file: str
    size: tuple
    angle: float
    offset: tuple
    strength: float


@dataclass
class Fabric:
    name: str
    color: tuple
    metallic: float
    roughness: float
    textures: list
    physics: dict
    normal_strength: float = 1.0


@dataclass
class Project:
    pieces: list
    seams: list      # (piece a, vertices a, piece b, vertices b), matched one to one
    fabrics: list
    files: dict      # texture name in lower case -> bytes
    unread: list     # names of pieces with no usable mesh


def open_garment(path):
    """Returns (pac bytes, {file name: bytes} beside it in the archive)."""
    data = open(path, "rb").read()
    if path.lower().endswith(".pac"):
        return data, {}
    while True:
        start = data.find(b"PK\x03\x04")  # MD Personal puts a header first
        if start < 0:
            raise ValueError("this is not an MD project or garment file")
        archive = zipfile.ZipFile(io.BytesIO(data[start:]))
        names = archive.namelist()
        inner = [n for n in names if n.lower().endswith(".pac")]
        if inner:
            images = (".jpg", ".jpeg", ".jfif", ".png", ".dds", ".tif", ".tiff", ".bmp", ".tga", ".webp")
            files = {
                os.path.basename(n).lower(): archive.read(n)
                for n in names if n.lower().endswith(images)
            }
            return archive.read(inner[0]), files
        nested = [n for n in names if n.lower().endswith(".zpac")]
        if not nested:
            raise ValueError("there is no garment in this file")
        data = archive.read(nested[0])


def read(path, progress=None):
    tick = progress or (lambda share: None)
    data, files = open_garment(path)
    tick(0.1)
    root = pac.parse(data)
    editor = root["mapPatternEditor"]

    pieces, unread = [], []
    patterns = editor["mapPatternList"]["listPattern"]
    for i, pattern in enumerate(patterns):
        tick(0.1 + 0.5 * i / len(patterns))
        element = pattern.get("mapElement")  # buttons sit in this list too, without one
        name = (element.text("qsName") if element else "") or f"Pattern {i + 1}"
        piece = _piece(i, name, pattern)
        if piece is None:
            unread.append(name)
        else:
            pieces.append(piece)

    seams = []
    groups = editor["mapSeamLinePairGroup"]["listSeamLinePairGroup"]
    for i, group in enumerate(groups):
        tick(0.6 + 0.3 * i / len(groups))
        for pair in group["mapSeamLinePairList"]["listSeamLinePair"]:
            if pair.get("bActive") is False:
                continue
            sides = []
            for key in ("mapSeamLine0", "mapSeamLine1"):
                line = pair[key]
                sides += (line["mapParamLine"]["uiSelfIndex"], np.array(line["arrMeshPointIndex"] or (), np.int64))
            if len(sides[1]) > 1 and len(sides[1]) == len(sides[3]):
                seams.append(tuple(sides))

    fabrics = [_fabric(f) for f in root["listFabric"]]
    tick(1.0)
    return Project(pieces, seams, fabrics, files, unread)


def _piece(index, name, pattern):
    shape = pattern.get("mapFabricShape2D")
    mesh = shape.get("mapMesh2D") if shape else None
    if mesh is None or "baPosition3D" not in pattern:
        return None
    n, t = mesh["uiVertexCount2D"], mesh["uiTriangleCount"]

    def array(source, key, kind, width, count):
        at, size = source.raw(key)
        if size < count * width * 4:
            return None
        return np.frombuffer(source.data, kind, count * width, at).reshape(-1, width)

    if n < 3 or t < 1:
        return None
    verts = array(pattern, "baPosition3D", "<f4", 3, n)
    tris = array(mesh, "baTri", "<u4", 3, t)
    layout = array(mesh, "baRest", "<f4", 2, n)
    if verts is None or tris is None or layout is None or pattern.raw("baPosition3D")[1] != n * 12:
        return None
    if tris.max() >= n or not np.isfinite(verts).all() or np.abs(verts).max() > 1e6:
        return None
    texture = array(mesh, "baTex", "<f4", 2, n) if "baTex" in mesh else None
    dynamics = pattern.get("mapPatternDynamics")
    info = {}
    if dynamics:
        for key, plain in (("iLayer", "layer"), ("fPressure", "pressure"), ("bFreeze", "frozen"),
                           ("fLu", "shrink_weft"), ("fLv", "shrink_warp")):
            if key in dynamics:
                info[plain] = dynamics[key]
    return Piece(index, name, verts, tris, layout, layout if texture is None else texture,
                 int(shape.get("iFabricIndex", 0)), info)


def _fabric(source):
    material = None
    info = source.get("mapColorwayInfo")
    if info and len(info["listColorwayInfo"]):
        ways = info["listColorwayInfo"]
        current = min(info.get("uiCurrentCoordinationIndex", 0), len(ways) - 1)
        faces = ways[current]["listFaceMaterial"]
        material = faces[0] if len(faces) else None
    physics = {}
    body = source.get("mapPhysical")
    if body:
        physics = {plain: float(body[key]) for key, plain in PHYSICS.items() if key in body}
        physics["preset"] = body.text("qsPhysicalPropertyName")
    name = source.text("qsFabricName") or "Fabric"
    if material is None:
        return Fabric(name, (0.8, 0.8, 0.8, 1.0), 0.0, 0.5, [], physics)

    textures = []
    for item in material.get("listTexture") or ():
        kind = TEXTURE_KINDS.get(item["enType"])
        file = os.path.basename(item.text("qsFileName").replace("\\", "/"))
        size = item.get("v2Size") or (100.0, 100.0)
        if kind is None or not file or min(size) <= 0:
            continue
        textures.append(Texture(
            kind, file, tuple(size), float(item.get("fSignedAngle", 0.0)),
            tuple(item.get("v2Translation") or (0.0, 0.0)), float(item.get("fIntensity", 1.0)),
        ))
    return Fabric(
        name, tuple(material["mapBaseColor"]["v4Color"]),
        float(material.get("fMetalness", 0.0)),
        1.0 - min(max(float(material.get("fGlossiness", 0.5)), 0.0), 1.0),
        textures, physics,
        material.get("iNormalIntensityInPercentage", 100) / 100.0,
    )
