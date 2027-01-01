"""Run inside Blender:

    blender -b --factory-startup --python-exit-code 1 --python tests/run_tests.py
"""

import json
import os
import sys
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import fake_md  # noqa: E402
import stitcher  # noqa: E402

stitcher.register()

from stitcher import arrange, avatar, cut, draft, detection, drape, drawing, flat, identity, outline, picking, properties, reshape, stitching, mirror  # noqa: E402
from stitcher.operators import edit_sewing, magic_run, toggle_point  # noqa: E402


def grid(name, columns, rows, origin=(0, 0, 0), size=(1.0, 1.0), flip=False):
    """Flat triangulated sheet with UVs."""
    verts = [
        (origin[0] + size[0] * c / columns, origin[1] + size[1] * r / rows, origin[2])
        for r in range(rows + 1) for c in range(columns + 1)
    ]
    faces = []
    for r in range(rows):
        for c in range(columns):
            a = r * (columns + 1) + c
            faces += [(a, a + 1, a + columns + 2), (a, a + columns + 2, a + columns + 1)]
    if flip:
        faces = [f[::-1] for f in faces]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        layer.data[loop.index].uv = verts[loop.vertex_index][:2]
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def select(*objects):
    for o in bpy.context.scene.objects:
        o.select_set(o in objects)
    bpy.context.view_layer.objects.active = objects[0]


def edge_face_counts(obj):
    counts = np.zeros(len(obj.data.edges), dtype=int)
    for loop in obj.data.loops:
        counts[loop.edge_index] += 1
    return counts


def segment_at(x=None, y=None, name=None):
    """The segment lying along x = ... or y = ..."""
    for seg in bpy.context.scene.stitcher.seam_segments:
        if name and seg.object_name != name:
            continue
        axis, value = (0, x) if x is not None else (1, y)
        if all(abs(v.world_co[axis] - value) < 1e-5 for v in seg.vertices):
            return seg.segment_id
    raise AssertionError("no such segment")


class Case(unittest.TestCase):
    def setUp(self):
        properties.clear_all(bpy.context.scene)
        bpy.context.scene.stitcher.md_project_path = ""
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        for m in list(bpy.data.meshes):
            bpy.data.meshes.remove(m)
        self.scene = bpy.context.scene
        self.props = self.scene.stitcher


class Loading(Case):
    def test_register_twice_and_reload(self):
        stitcher.register()
        self.assertTrue(hasattr(bpy.types.Scene, "sew_pairs"))

    def test_every_button_exists(self):
        """Each operator the panels mention must be registered."""
        import re

        folder = os.path.join(ROOT, "stitcher")
        named = set()
        for base, _dirs, files in os.walk(folder):
            for f in files:
                if f.endswith(".py"):
                    text = open(os.path.join(base, f), encoding="utf-8").read()
                    named |= set(re.findall(r'operator\(\s*"stitcher\.(\w+)"', text))
                    named |= set(re.findall(r"bpy\.ops\.stitcher\.(\w+)", text))
        self.assertGreater(len(named), 15)
        for op in sorted(named):
            self.assertTrue(hasattr(bpy.types, "STITCHER_OT_" + op), op)

    def test_drawing_never_updates_the_scene(self):
        """Doing so while a bake runs makes Blender wait for ever."""
        folder = os.path.join(ROOT, "stitcher", "drawing")
        for f in os.listdir(folder):
            if f.endswith(".py"):
                with open(os.path.join(folder, f), encoding="utf-8") as text:
                    self.assertNotIn("evaluated_depsgraph_get", text.read(), f)

    def test_panels_draw(self):
        """Run every panel's draw code against real data."""
        a = grid("A", 4, 4)
        b = grid("B", 4, 4, origin=(1.2, 0, 0))
        select(a, b)
        bpy.ops.stitcher.detect_boundaries()
        stitching.create_pair(self.scene, [segment_at(x=1.0)], [segment_at(x=1.2)])
        self.props.pair_select_mode = True

        class Layout:
            """Accepts anything a real layout does, and checks property names."""

            def __getattr__(self, name):
                return lambda *args, **kw: Layout()

            def prop(self, data, name, **kw):
                assert name in data.bl_rna.properties, name

        from stitcher import panels

        class Holder:
            MAX_ROWS = 30
            layout = Layout()

        for cls in panels.classes:
            if not hasattr(cls, "poll") or cls.poll(bpy.context):
                cls.draw(Holder(), bpy.context)
        self.props.pair_select_mode = False


class Detection(Case):
    def test_square_has_one_outline_and_four_sides(self):
        select(grid("A", 5, 3))
        self.assertEqual(bpy.ops.stitcher.detect_boundaries(), {"FINISHED"})
        loop = self.props.object_boundaries[0].loops[0]
        self.assertTrue(loop.is_closed)
        self.assertEqual(loop.edge_count, 16)
        self.assertEqual(len(self.props.seam_points), 4)
        self.assertEqual(
            sorted(len(s.vertices) for s in self.props.seam_segments), [4, 4, 6, 6]
        )

    def test_hole_is_its_own_outline(self):
        obj = grid("A", 5, 5)
        import bmesh

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        middle = [f for f in bm.faces if all(0.3 < v.co.x < 0.7 and 0.3 < v.co.y < 0.7 for v in f.verts)]
        bmesh.ops.delete(bm, geom=middle, context="FACES")
        bm.to_mesh(obj.data)
        bm.free()
        select(obj)
        bpy.ops.stitcher.detect_boundaries()
        self.assertEqual(len(self.props.object_boundaries[0].loops), 2)

    def test_uids_are_unique_across_copies(self):
        a = grid("A", 3, 3)
        identity.ensure_uids(self.scene, [a])
        before = identity.read_uids(a).copy()
        b = a.copy()
        b.data = a.data.copy()
        self.scene.collection.objects.link(b)
        identity.ensure_uids(self.scene, [a, b])
        ua, ub = identity.read_uids(a), identity.read_uids(b)
        self.assertTrue((ua == before).all())
        self.assertEqual(len(set(ua) & set(ub)), 0)

    def test_points_can_be_added_and_removed(self):
        select(grid("A", 4, 4))
        bpy.ops.stitcher.detect_boundaries()
        loop = self.props.object_boundaries[0].loops[0]
        marked = {p.uid for p in self.props.seam_points}
        spot = next(i for i, v in enumerate(loop.vertices) if v.uid not in marked)
        self.assertTrue(toggle_point(self.props, "A", 0, spot))
        detection.rebuild_segments(self.scene)
        self.assertEqual(len(self.props.seam_segments), 5)
        self.assertFalse(toggle_point(self.props, "A", 0, spot))
        detection.rebuild_segments(self.scene)
        self.assertEqual(len(self.props.seam_segments), 4)

    def test_edit_mode_points_and_selection(self):
        obj = grid("A", 4, 4)
        select(obj)
        bpy.ops.stitcher.detect_boundaries()
        bpy.ops.stitcher.select_seam(segment_id=self.props.seam_segments[0].segment_id)
        self.assertEqual(bpy.context.mode, "EDIT_MESH")
        bpy.ops.stitcher.add_seam_point()
        bpy.ops.object.mode_set(mode="OBJECT")
        self.assertEqual(sum(e.select for e in obj.data.edges), 4)
        self.assertEqual(len(self.props.seam_points), 7)
        bpy.ops.stitcher.select_boundary_loop(object_name="A", loop_index=0)
        bpy.ops.object.mode_set(mode="OBJECT")
        self.assertEqual(sum(e.select for e in obj.data.edges), 16)


class Sewing(Case):
    def sewn(self, a, b, **kw):
        select(a, b)
        bpy.ops.stitcher.detect_boundaries()
        pair = stitching.create_pair(
            self.scene, [segment_at(x=1.0, name="A")], [segment_at(x=b.data.vertices[0].co.x, name="B")], **kw
        )
        self.assertEqual(bpy.ops.stitcher.sew_all_v2(), {"FINISHED"})
        self.assertTrue(self.scene.sew_pairs[0].is_sewn)
        return a

    def test_two_objects_become_one_with_uvs_kept(self):
        obj = self.sewn(grid("A", 4, 6), grid("B", 4, 6, origin=(1.2, 0, 0)))
        self.assertEqual(len(obj.data.vertices), 5 * 7 * 2 - 7)
        self.assertEqual(edge_face_counts(obj).max(), 2)
        self.assertEqual(sum(e.use_seam for e in obj.data.edges), 6)
        # Each side of the seam still has its own place on the flat pattern.
        us = {round(l.uv[0], 4) for l in obj.data.uv_layers["UVMap"].data}
        self.assertTrue({1.0, 1.2} <= us)
        on_seam = [v.co.x for v in obj.data.vertices if 1.0 < v.co.x < 1.2]
        self.assertEqual(len(on_seam), 7)
        np.testing.assert_allclose(on_seam, 1.1, atol=1e-5)
        # Not twisted: every seam vertex stayed at its own height.
        loops = self.props.object_boundaries[0].loops
        self.assertEqual(len(loops), 1)

    def test_different_densities_leave_no_gaps(self):
        for counts in ((3, 11), (11, 3), (5, 6)):
            with self.subTest(counts=counts):
                self.setUp()
                obj = self.sewn(grid("A", 2, counts[0]), grid("B", 2, counts[1], origin=(1.0, 0, 0)))
                seam = [e for e in obj.data.edges if e.use_seam]
                self.assertEqual(len(seam), max(counts))
                counts_by_edge = edge_face_counts(obj)
                self.assertTrue(all(counts_by_edge[e.index] == 2 for e in seam))
                self.assertTrue(all(len(p.vertices) == 3 for p in obj.data.polygons))
                area = sum(p.area for p in obj.data.polygons)
                self.assertAlmostEqual(area, 2.0, places=4)
                uids = identity.read_uids(obj)
                self.assertEqual(len(set(uids.tolist())), len(uids))

    def test_join_position(self):
        self.props.position_mode = "FIRST"
        try:
            obj = self.sewn(grid("A", 2, 3), grid("B", 2, 3, origin=(1.4, 0, 0)))
        finally:
            self.props.position_mode = "MIDPOINT"
        self.assertEqual(sum(abs(v.co.x - 1.0) < 1e-5 for v in obj.data.vertices), 4)

    def test_direction_guess_when_pieces_face_opposite_ways(self):
        obj = self.sewn(grid("A", 2, 4), grid("B", 2, 4, origin=(1.1, 0, 0), flip=True))
        for v in obj.data.vertices:
            if 1.0 < v.co.x < 1.1:
                self.assertAlmostEqual(v.co.y * 4, round(v.co.y * 4), places=4)

    def test_group_sew_splits_where_segments_meet(self):
        """One long edge sewn to two short ones that together match it."""
        long_side = grid("A", 2, 7)
        low = grid("B", 2, 2, origin=(1.0, 0, 0), size=(1.0, 0.45))
        high = grid("C", 2, 3, origin=(1.0, 0.45, 0), size=(1.0, 0.55))
        select(long_side, low, high)
        bpy.ops.stitcher.detect_boundaries()
        pair = stitching.create_pair(
            self.scene,
            [segment_at(x=1.0, name="A")],
            [segment_at(x=1.0, name="B"), segment_at(x=1.0, name="C")],
        )
        self.assertIsNotNone(pair)
        self.assertEqual(bpy.ops.stitcher.sew_all_v2(), {"FINISHED"})
        obj = bpy.context.view_layer.objects.active
        counts = edge_face_counts(obj)
        seam = [e for e in obj.data.edges if e.use_seam]
        self.assertTrue(all(counts[e.index] == 2 for e in seam))
        self.assertAlmostEqual(sum(p.area for p in obj.data.polygons), 2.0, places=4)
        for v in obj.data.vertices:
            self.assertTrue(-1e-5 < v.co.y < 1 + 1e-5)

    def test_dart_in_one_piece(self):
        """Two segments of the same outline that share a corner."""
        verts = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 2, 0), (1.2, 2, 0), (1.1, 1.5, 0),
                 (1, 1, 0), (0.9, 1.5, 0), (0.8, 2, 0), (0, 2, 0)]
        faces = [(0, 1, 6), (1, 2, 6), (2, 3, 6), (3, 5, 6), (3, 4, 5), (0, 6, 9), (9, 6, 7), (9, 7, 8)]
        mesh = bpy.data.meshes.new("D")
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new("D", mesh)
        self.scene.collection.objects.link(obj)
        select(obj)
        bpy.ops.stitcher.detect_boundaries()
        ends = {
            frozenset((s.vertices[0].vertex_index, s.vertices[-1].vertex_index)): s.segment_id
            for s in self.props.seam_segments
        }
        stitching.create_pair(self.scene, [ends[frozenset((4, 6))]], [ends[frozenset((6, 8))]])
        bpy.ops.stitcher.sew_all_v2()
        self.assertEqual(len(obj.data.vertices), 8)
        self.assertEqual(len(obj.data.polygons), 8)
        self.assertEqual(edge_face_counts(obj).max(), 2)

    def test_other_object_sharing_the_mesh_is_untouched(self):
        a = grid("A", 2, 2)
        twin = bpy.data.objects.new("Twin", a.data)
        self.scene.collection.objects.link(twin)
        self.sewn(a, grid("B", 2, 2, origin=(1.0, 0, 0)))
        self.assertEqual(len(twin.data.vertices), 9)

    def test_panel_pairing(self):
        select(grid("A", 2, 2), grid("B", 2, 2, origin=(1.1, 0, 0)))
        bpy.ops.stitcher.detect_boundaries()
        bpy.ops.stitcher.begin_pairing()
        bpy.ops.stitcher.set_pair_segment(segment_id=segment_at(x=1.0))
        bpy.ops.stitcher.set_pair_segment(segment_id=segment_at(x=1.1))
        self.assertEqual(len(self.scene.sew_pairs), 1)
        before = self.scene.sew_pairs[0].is_reversed
        bpy.ops.stitcher.flip_pair(pair_index=0)
        self.assertNotEqual(self.scene.sew_pairs[0].is_reversed, before)
        bpy.ops.stitcher.flip_pair(pair_index=0)
        self.assertEqual(bpy.ops.stitcher.stitch_pair(pair_index=0), {"FINISHED"})
        # New corners must not throw away sewing.
        bpy.ops.stitcher.auto_detect_seam_points()
        self.assertEqual(len(self.scene.sew_pairs), 1)

    def test_picking(self):
        select(grid("A", 4, 4))
        bpy.ops.stitcher.detect_boundaries()
        picker = picking.Picker(self.scene)

        class View:
            perspective_matrix = np.diag([0.5, 0.5, 0.5, 1.0])
            width = height = 400

        view = lambda x, y: picking.View(View, View, ((x * 0.5 + 1) * 200, (y * 0.5 + 1) * 200))
        self.assertEqual(picker.segment(view(1.02, 0.4)), segment_at(x=1.0))
        self.assertEqual(picker.segment(view(0.4, -0.02)), segment_at(y=0.0))
        self.assertIsNone(picker.segment(view(0.5, 0.5)))
        # Anywhere along an edge, not only at its vertices.
        o, position = picker.place(view(1.01, 0.31))
        self.assertAlmostEqual(o.point(position).x, 1.0, places=5)
        self.assertAlmostEqual(o.point(position).y, 0.31, places=4)
        # But corners attract the mouse.
        o, position = picker.place(view(0.99, 0.98))
        self.assertAlmostEqual(o.point(position).y, 1.0, places=5)


class FreeSewing(Case):
    """Seams of any length, starting and ending anywhere."""

    def pieces(self, n=4, gap=0.1, **kw):
        a, b = grid("A", n, n), grid("B", n, n, origin=(1 + gap, 0, 0), **kw)
        select(a, b)
        bpy.ops.stitcher.detect_boundaries()
        return a, b

    def outline(self, name):
        return next(o for o in outline.all_outlines(self.props).values() if o.object_name == name)

    def at(self, o, x, y):
        """The position on an outline at a given place."""
        from mathutils import Vector

        target, best = Vector((x, y, 0)), None
        for i in range(o.count):
            p, q = o.points[i], o.points[(i + 1) % o.count]
            t = min(max((target - p).dot(q - p) / (q - p).length_squared, 0), 1)
            d = (p.lerp(q, t) - target).length
            if best is None or d < best[0]:
                best = (d, i + min(t, 1 - 1e-9))
        self.assertLess(best[0], 1e-5)
        return best[1]

    def stretch(self, name, start, end):
        """Drawn the way a mouse draws it: in small steps from start to end."""
        o = self.outline(name)
        s = outline.Stretch(o, self.at(o, *start), 0.0)
        for k in range(1, 21):
            x, y = (a + (b - a) * k / 20 for a, b in zip(start, end))
            s.travel = o.follow(s.start, s.travel, self.at(o, x, y))
        return s

    def sew(self, first, others):
        ids = outline.add_segments(bpy.context, [first, *others])
        pair = stitching.create_pair(
            self.scene, ids[:1], ids[1:], flips=([False], [False] * len(others)))
        detection.rebuild_segments(self.scene)
        return pair

    def test_direction_follows_the_mouse(self):
        self.pieces()
        up = self.stretch("A", (1, 0.2), (1, 0.7))
        down = self.stretch("A", (1, 0.7), (1, 0.2))
        self.assertAlmostEqual(up.length, 0.5, places=5)
        self.assertAlmostEqual(up.travel, -down.travel, places=5)
        # Back past the start: the other direction, not the long way round.
        o = up.outline
        travel = o.follow(up.start, up.travel, self.at(o, 1, 0.1))
        self.assertAlmostEqual(abs(travel), 0.1, places=5)
        self.assertLess(travel * up.travel, 0)

    def test_seam_can_pass_a_corner(self):
        self.pieces()
        o = self.outline("A")
        s = outline.Stretch(o, self.at(o, 1, 0.8), 0.0)
        for x, y in ((1, 0.9), (1, 1), (0.9, 1), (0.7, 1)):
            s.travel = o.follow(s.start, s.travel, self.at(o, x, y))
        self.assertAlmostEqual(s.length, 0.5, places=5)
        self.assertEqual(len(s.polyline()), 4)  # start, corner, vertex, end

    def test_more_than_half_way_round(self):
        self.pieces()
        o = self.outline("A")
        s = outline.Stretch(o, 0.0, 0.0)
        for k in range(1, 15):
            s.travel = o.follow(s.start, s.travel, float(k))
        self.assertAlmostEqual(s.length, 3.5, places=5)

    def test_part_of_a_side(self):
        """The heart of it: 13 cm to 61 cm of a side with a vertex every 25."""
        a, b = self.pieces()
        before = len(a.data.vertices)
        self.sew(self.stretch("A", (1, 0.13), (1, 0.61)), [self.stretch("B", (1.1, 0.13), (1.1, 0.61))])
        self.assertEqual(len(a.data.vertices), before + 2)
        self.assertTrue(all(len(p.vertices) == 3 for p in a.data.polygons))
        lengths = stitching.pair_lengths(self.props, self.scene.sew_pairs[0])
        for length in lengths:
            self.assertAlmostEqual(length, 0.48, places=5)
        # What is left of the side can be sewn to something else.
        left = sorted(
            round(s.total_length, 4) for s in self.props.seam_segments
            if s.object_name == "A" and all(abs(v.world_co[0] - 1) < 1e-5 for v in s.vertices)
        )
        self.assertEqual(left, [0.13, 0.39, 0.48])

        bpy.ops.stitcher.sew_all_v2()
        obj = bpy.context.view_layer.objects.active
        seam = [e for e in obj.data.edges if e.use_seam]
        length = sum((obj.data.vertices[e.vertices[0]].co - obj.data.vertices[e.vertices[1]].co).length for e in seam)
        self.assertAlmostEqual(length, 0.48, places=4)
        counts = edge_face_counts(obj)
        self.assertTrue(all(counts[e.index] == 2 for e in seam))
        self.assertEqual(counts.max(), 2)
        for v in obj.data.vertices:
            if 1.0 < v.co.x < 1.1:
                self.assertAlmostEqual(v.co.x, 1.05, places=5)
                self.assertTrue(0.12 < v.co.y < 0.62)
        self.assertTrue(all(p.area > 1e-6 for p in obj.data.polygons))

    def test_uvs_on_new_vertices(self):
        a, _b = self.pieces()
        self.sew(self.stretch("A", (1, 0.13), (1, 0.61)), [self.stretch("B", (1.1, 0.13), (1.1, 0.61))])
        layer = a.data.uv_layers["UVMap"].data
        for loop in a.data.loops:
            co = a.data.vertices[loop.vertex_index].co
            self.assertAlmostEqual(layer[loop.index].uv[0], co.x, places=5)
            self.assertAlmostEqual(layer[loop.index].uv[1], co.y, places=5)

    def test_both_ends_on_one_edge(self):
        a, _b = self.pieces()
        self.sew(self.stretch("A", (1, 0.55), (1, 0.70)), [self.stretch("B", (1.1, 0.55), (1.1, 0.70))])
        self.assertAlmostEqual(stitching.pair_lengths(self.props, self.scene.sew_pairs[0])[0], 0.15, places=5)
        self.assertAlmostEqual(sum(p.area for p in a.data.polygons), 1.0, places=5)

    def test_against_the_other_way(self):
        """Drawn upwards on one side and downwards on the other: a twist."""
        self.pieces()
        self.sew(self.stretch("A", (1, 0.2), (1, 0.6)), [self.stretch("B", (1.1, 0.6), (1.1, 0.2))])
        a, b = stitching.oriented_groups(self.props, self.scene.sew_pairs[0])
        self.assertAlmostEqual(a[0][0].world_co[1], 0.2, places=5)
        self.assertAlmostEqual(b[0][0].world_co[1], 0.6, places=5)

    def test_one_to_several(self):
        long_side = grid("A", 2, 5)
        b = grid("B", 2, 2, origin=(1.1, 0, 0), size=(1, 0.4))
        c = grid("C", 2, 2, origin=(1.1, 0.5, 0), size=(1, 0.4))
        select(long_side, b, c)
        bpy.ops.stitcher.detect_boundaries()
        self.sew(
            self.stretch("A", (1, 0.1), (1, 0.7)),
            [self.stretch("B", (1.1, 0.05), (1.1, 0.35)), self.stretch("C", (1.1, 0.55), (1.1, 0.85))],
        )
        self.assertEqual(bpy.ops.stitcher.sew_all_v2(), {"FINISHED"})
        obj = bpy.context.view_layer.objects.active
        counts = edge_face_counts(obj)
        self.assertEqual(counts.max(), 2)
        # B's top end and C's bottom end meet at the middle of the long side.
        self.assertTrue(all(counts[e.index] == 2 for e in obj.data.edges if e.use_seam))
        self.assertEqual(len(detection.boundary_loops(obj)), 1)

    def test_deleting_makes_the_side_whole_again(self):
        self.pieces()
        self.sew(self.stretch("A", (1, 0.13), (1, 0.61)), [self.stretch("B", (1.1, 0.13), (1.1, 0.61))])
        self.assertGreater(len(self.props.seam_segments), 8)
        bpy.ops.stitcher.unpair(pair_index=0)
        self.assertEqual(len(self.props.seam_segments), 8)

    def test_second_seam_on_the_same_edge(self):
        self.pieces(n=3)
        self.sew(self.stretch("A", (1, 0.1), (1, 0.3)), [self.stretch("B", (1.1, 0.1), (1.1, 0.3))])
        self.sew(self.stretch("A", (1, 0.6), (1, 0.9)), [self.stretch("B", (1.1, 0.6), (1.1, 0.9))])
        bpy.ops.stitcher.sew_all_v2()
        obj = bpy.context.view_layer.objects.active
        self.assertEqual(edge_face_counts(obj).max(), 2)
        self.assertEqual(len(detection.boundary_loops(obj)), 2)  # outside, and the gap between

    def test_dragging_an_end(self):
        self.pieces()
        self.sew(self.stretch("A", (1, 0.13), (1, 0.61)), [self.stretch("B", (1.1, 0.13), (1.1, 0.61))])
        seg_id = self.scene.sew_pairs[0].group_a[0].segment_id
        s = outline.stretch_of_segment(
            outline.all_outlines(self.props), properties.resolve_segment_ref(self.props, seg_id))
        self.assertAlmostEqual(s.length, 0.48, places=5)
        s.travel = s.outline.follow(s.start, s.travel, self.at(s.outline, 1, 0.8))
        edit_sewing.resize_segment(bpy.context, seg_id, s)
        a, b = stitching.pair_lengths(self.props, self.scene.sew_pairs[0])
        self.assertAlmostEqual(a, 0.67, places=5)
        self.assertAlmostEqual(b, 0.48, places=5)

    def test_segment_direction_from_the_click(self):
        self.pieces()
        a, b = segment_at(x=1.0), segment_at(x=1.1)
        pair = stitching.create_pair(self.scene, [a], [b], flips=([True], [False]))
        run_a, run_b = stitching.oriented_groups(self.props, pair)
        seg = properties.resolve_segment_ref(self.props, a)
        self.assertEqual(run_a[0][0].uid, seg.vertices[-1].uid)
        self.assertEqual(run_b[0][0].uid, properties.resolve_segment_ref(self.props, b).vertices[0].uid)


class MagicSew(Case):
    ROWS, COLUMNS = 12, 8

    def load(self):
        path = os.path.join(tempfile.mkdtemp(), "tube.zprj")
        fake_md.write(path, columns=self.COLUMNS, rows=self.ROWS)
        self.assertEqual(bpy.ops.stitcher.import_md(filepath=path), {"FINISHED"})
        return bpy.context.view_layer.objects.active

    def test_import(self):
        obj = self.load()
        per_panel = (self.ROWS + 1) * (self.COLUMNS + 1)
        self.assertEqual(len(obj.data.vertices), 2 * per_panel)
        self.assertEqual(list(obj["md_pattern_names"]), ["Front", "Back"])
        self.assertEqual(list(obj["md_skipped_patterns"]), ["Pocket"])
        self.assertAlmostEqual(obj.dimensions.z, 0.4, places=4)

    def test_preview_then_sew_all(self):
        obj = self.load()
        before = len(obj.data.vertices)
        bpy.ops.stitcher.magic_sew_run(mode="PREVIEW")
        self.assertEqual(len(obj.data.vertices), before)
        self.assertEqual(len(self.scene.sew_pairs), 2)
        self.assertTrue(all(p.is_md for p in self.scene.sew_pairs))
        self.assertEqual(bpy.ops.stitcher.sew_all_v2(), {"FINISHED"})
        self.check_tube(obj, before)

    def check_tube(self, obj, before):
        self.assertEqual(len(obj.data.vertices), before - 2 * (self.ROWS + 1))
        self.assertEqual(edge_face_counts(obj).max(), 2)
        self.assertEqual(len(detection.boundary_loops(obj)), 2)  # top and bottom
        self.assertEqual(sum(e.use_seam for e in obj.data.edges), 2 * self.ROWS)
        self.assertTrue(all(p.is_sewn for p in self.scene.sew_pairs))
        self.assertEqual(len(self.scene.sew_pairs), 2)
        uids = identity.read_uids(obj)
        sewn = [s for s in self.props.seam_segments if s.segment_id in drawing.paired_segments(self.scene)]
        self.assertEqual(len(sewn), 4)
        for seg in sewn:
            self.assertEqual(len(seg.vertices), self.ROWS + 1)
            for v in seg.vertices:
                self.assertEqual(uids[v.vertex_index], v.uid)

    def test_magic_sew(self):
        obj = self.load()
        before = len(obj.data.vertices)
        old_uv = np.zeros(len(obj.data.loops) * 2, dtype=np.float32)
        obj.data.uv_layers["UVMap"].data.foreach_get("uv", old_uv)
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})
        self.check_tube(obj, before)
        new_uv = np.zeros_like(old_uv)
        obj.data.uv_layers["UVMap"].data.foreach_get("uv", new_uv)
        rounded = lambda uv: sorted(map(tuple, uv.reshape(-1, 2).round(5).tolist()))
        self.assertEqual(rounded(old_uv), rounded(new_uv))

    def test_sew_after_moving_the_object(self):
        obj = self.load()
        obj.location = (3, -2, 1)
        obj.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        before = len(obj.data.vertices)
        bpy.ops.stitcher.one_click_sew()
        self.check_tube(obj, before)
        self.assertGreater(self.props.seam_segments[0].vertices[0].world_co[0], 1)

    def test_free_seams_and_magic_sew_together(self):
        """Seams added to a preview are sewn with it; re-reading also works."""
        obj = self.load()
        bpy.ops.stitcher.magic_sew_run(mode="PREVIEW")
        o = next(iter(outline.all_outlines(self.props).values()))
        ids = outline.add_segments(bpy.context, [outline.Stretch(o, 0.3, 0.05), outline.Stretch(o, 5.4, 0.05)])
        stitching.create_pair(self.scene, ids[:1], ids[1:], flips=([False], [True]))
        detection.rebuild_segments(self.scene)
        self.assertEqual(len(self.scene.sew_pairs), 3)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(self.scene.sew_pairs), 3)
        self.assertTrue(all(p.is_sewn for p in self.scene.sew_pairs))
        self.assertEqual(edge_face_counts(obj).max(), 2)

    def test_magic_sew_after_an_edge_was_split(self):
        obj = self.load()
        bpy.ops.stitcher.magic_sew_run(mode="PREVIEW")
        before = len(obj.data.vertices)
        side = self.props.seam_segments[0]
        o = outline.all_outlines(self.props)
        s = outline.stretch_of_segment(o, side)
        inner = s.outline.position(s.outline.distance(s.start) + s.travel * 0.31)
        outline.materialize(bpy.context, [outline.Stretch(s.outline, inner, s.travel * 0.2)])
        self.assertEqual(len(obj.data.vertices), before + 2)
        bpy.ops.stitcher.clear_boundaries()
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})
        self.assertEqual(edge_face_counts(obj).max(), 2)
        self.assertEqual(len(detection.boundary_loops(obj)), 2)

    def test_without_a_project_file(self):
        obj = self.load()
        bpy.ops.stitcher.clear_boundaries()
        obj.stitcher_md_project = ""
        self.assertFalse(bpy.ops.stitcher.import_sewing.poll())
        before = len(obj.data.vertices)
        self.assertEqual(magic_run.project_path(bpy.context, obj), None)
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})
        self.check_tube(obj, before)
        self.assertFalse(self.scene.sew_pairs[0].is_md)

    def test_points_that_do_not_touch_stay_open(self):
        obj = self.load()
        bpy.ops.stitcher.magic_sew_run(mode="PREVIEW")
        side = self.props.seam_segments[0]
        for v in list(side.vertices)[:4]:
            obj.data.vertices[v.vertex_index].co.y += 0.05
        obj.data.update()
        stats = stitching.sew_pairs(bpy.context)
        self.assertEqual(stats.too_far, 4)
        self.assertIn("4 points left open", stats.message())

    def test_retopo_of_sewn_garment(self):
        obj = self.load()
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(bpy.ops.stitcher.retopo_from_seams(), {"FINISHED"})
        quads = bpy.data.objects[obj.name + "_retopo"]
        self.assertTrue(all(len(p.vertices) == 4 for p in quads.data.polygons))
        self.assertEqual(edge_face_counts(quads).max(), 2)
        self.assertEqual(len(detection.boundary_loops(quads)), 2)
        longest = max((quads.data.vertices[a].co - quads.data.vertices[b].co).length
                      for a, b in (e.vertices for e in quads.data.edges))
        self.assertLess(longest, 0.15)  # a twisted seam would stretch across


class ImportAndSewing(Case):
    def tube(self, **size):
        return fake_md.write(os.path.join(tempfile.mkdtemp(), "tube.zprj"), **size)

    def job(self, path):
        from stitcher.operators import import_md

        return import_md, import_md.ImportJob(
            path, unit_scale=0.001, include_unarranged=False, fix_normals=True)

    def test_background_reading_matches_a_direct_import(self):
        path = self.tube()
        module, job = self.job(path)
        job.thread.join(20)
        self.assertTrue(job.finished and job.error is None)
        self.assertGreater(job.share, 0.6)
        job.close()
        self.assertEqual(len(job.data["runs"]), 2)
        self.assertEqual(module.ImportJob.running, [])
        bpy.ops.stitcher.import_md(filepath=path)
        obj = bpy.context.view_layer.objects.active
        co = np.zeros(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        np.testing.assert_allclose(co.reshape(-1, 3), job.data["verts"], atol=1e-6)
        self.assertEqual(len(self.scene.sew_pairs), 2)

    def test_many_identical_pieces(self):
        """Tiers repeat the same record; every copy must be sewn."""
        path = fake_md.write_tiers(os.path.join(tempfile.mkdtemp(), "skirt.zpac"), tiers=5)
        bpy.ops.stitcher.import_md(filepath=path)
        obj = bpy.context.view_layer.objects.active
        self.assertEqual(len(self.scene.sew_pairs), 5 * 2 + 4 * 2)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(detection.boundary_loops(obj)), 2)
        self.assertEqual(edge_face_counts(obj).max(), 2)

    def test_seams_of_missing_pieces_do_not_hang(self):
        import time

        path = fake_md.write_tiers(
            os.path.join(tempfile.mkdtemp(), "skirt.zpac"), tiers=20, columns=20, rows=12, strangers=100)
        start = time.time()
        bpy.ops.stitcher.import_md(filepath=path)
        self.assertLess(time.time() - start, 10)
        self.assertEqual(len([p for p in self.scene.sew_pairs]), 20 * 2 + 19 * 2)

    def test_cancelling(self):
        from stitcher.operators import import_md

        def stop(label, share):
            raise import_md.Cancelled

        with self.assertRaises(import_md.Cancelled):
            import_md.prepare_garment(self.tube(), 0.001, progress=stop)
        self.assertEqual(len(bpy.data.objects), 0)

    def test_bad_files_leave_a_log(self):
        folder = tempfile.mkdtemp()
        for name, content in (("junk.zprj", b"not a zip"), ("empty.zpac", b"")):
            path = os.path.join(folder, name)
            open(path, "wb").write(content)
            with self.assertRaises(RuntimeError) as caught:
                bpy.ops.stitcher.import_md(filepath=path)
            self.assertIn(name, str(caught.exception))
            self.assertIn(name, bpy.data.texts["Stitcher Import Log"].as_string())
        self.assertEqual(len(bpy.data.objects), 0)

    def test_import_sewing_keeps_seams_made_by_hand(self):
        bpy.ops.stitcher.import_md(filepath=self.tube())
        o = next(iter(outline.all_outlines(self.props).values()))
        ids = outline.add_segments(bpy.context, [outline.Stretch(o, 0.3, 0.05), outline.Stretch(o, 5.4, 0.05)])
        stitching.create_pair(self.scene, ids[:1], ids[1:], flips=([False], [True]))
        detection.rebuild_segments(self.scene)
        self.assertEqual(bpy.ops.stitcher.import_sewing(), {"FINISHED"})
        self.assertEqual(sorted(p.is_md for p in self.scene.sew_pairs), [False, True, True])

    def test_auto_sew_adds_only_what_is_missing(self):
        bpy.ops.stitcher.import_md(filepath=self.tube())
        self.assertEqual(bpy.ops.stitcher.auto_sew(), {"FINISHED"})
        self.assertEqual(len(self.scene.sew_pairs), 2)
        stitching.remove_pair(self.scene, 0)
        bpy.ops.stitcher.auto_sew()
        self.assertEqual([p.is_md for p in self.scene.sew_pairs], [True, False])
        bpy.ops.stitcher.one_click_sew()
        obj = bpy.context.view_layer.objects.active
        self.assertEqual(len(detection.boundary_loops(obj)), 2)

    def test_import_sewing_after_sewing_does_no_harm(self):
        bpy.ops.stitcher.import_md(filepath=self.tube())
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(bpy.ops.stitcher.import_sewing(), {"CANCELLED"})
        self.assertEqual(len(self.scene.sew_pairs), 2)


class SeveralGarments(Case):
    """Every import is its own object with its own project and seams."""

    def load(self, name, **size):
        path = fake_md.write(os.path.join(tempfile.mkdtemp(), name + ".zprj"), **size)
        self.assertEqual(bpy.ops.stitcher.import_md(filepath=path), {"FINISHED"})
        obj = bpy.context.view_layer.objects.active
        bpy.ops.stitcher.magic_sew_run(mode="PREVIEW")
        return obj, path

    def seams(self, obj):
        return [len(properties.resolve_segment_ref(self.props, p.group_a[0].segment_id).vertices)
                for p in properties.pairs_of(self.scene, obj)]

    def test_the_last_file_is_not_remembered(self):
        """The bug: the dialog was skipped and the previous file came in again."""
        self.load("first")
        last = bpy.context.window_manager.operator_properties_last("stitcher.import_md")
        self.assertFalse(last is not None and last.filepath)
        self.assertTrue(bpy.ops.stitcher.import_md.get_rna_type().properties["filepath"].is_skip_save)

    def test_second_import_leaves_the_first_alone(self):
        shirt, shirt_path = self.load("shirt", columns=8, rows=12)
        coat, coat_path = self.load("coat", columns=6, rows=20)
        self.assertNotEqual(shirt.name, coat.name)
        self.assertEqual(shirt.stitcher_md_project, shirt_path)
        self.assertEqual(coat.stitcher_md_project, coat_path)
        self.assertEqual(bpy.context.selected_objects, [coat])
        self.assertEqual(self.seams(shirt), [13, 13])
        self.assertEqual(self.seams(coat), [21, 21])

        # Sewing one does not touch the other.
        count = len(shirt.data.vertices)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(detection.boundary_loops(coat)), 2)
        self.assertEqual(len(shirt.data.vertices), count)
        self.assertFalse(any(p.is_sewn for p in properties.pairs_of(self.scene, shirt)))

        # Then the first, from its own file, in any order.
        select(shirt)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(shirt.data.vertices), count - 26)
        self.assertTrue(all(p.is_sewn for p in self.scene.sew_pairs))

        for garment, rows in ((shirt, 12), (coat, 20)):
            select(garment)
            bpy.ops.stitcher.retopo_from_seams()
            quads = bpy.data.objects[garment.name + "_retopo"]
            self.assertEqual(len(detection.boundary_loops(quads)), 2)

    def test_same_file_twice(self):
        path = fake_md.write(os.path.join(tempfile.mkdtemp(), "tube.zprj"))
        for _ in range(2):
            bpy.ops.stitcher.import_md(filepath=path)
            bpy.ops.stitcher.magic_sew_run(mode="PREVIEW")
        self.assertEqual({o.name for o in self.scene.objects}, {"tube", "tube.001"})
        self.assertEqual(len(self.scene.sew_pairs), 4)

    def test_clearing_one_keeps_the_other(self):
        shirt, _ = self.load("shirt")
        coat, _ = self.load("coat")
        bpy.ops.stitcher.clear_boundaries()
        self.assertEqual(self.seams(coat), [])
        self.assertEqual(len(self.seams(shirt)), 2)

    def test_renaming_keeps_the_seams(self):
        shirt, _ = self.load("shirt")
        shirt.name = "Fletcher Shirt"
        select(shirt)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(detection.boundary_loops(shirt)), 2)
        self.assertEqual(len(self.seams(shirt)), 2)

    def test_deleting_one(self):
        shirt, _ = self.load("shirt")
        bpy.data.objects.remove(shirt)
        coat, _ = self.load("coat")
        self.assertEqual(properties.tracked_names(self.props), {"coat"})
        self.assertEqual(len(self.scene.sew_pairs), 2)

    def test_hidden_garments_are_not_picked(self):
        shirt, _ = self.load("shirt")
        self.load("coat")
        shirt.hide_set(True)
        self.assertEqual(drawing.visible_objects(self.scene), {"coat"})
        picker = picking.Picker(self.scene)
        picker.refresh()
        self.assertEqual({key[0] for key in picker.outlines}, {"coat"})

    def test_missing_project_does_not_borrow_another(self):
        shirt, _ = self.load("shirt")
        coat, path = self.load("coat")
        os.remove(path)
        self.assertIsNone(magic_run.project_path(bpy.context, coat))

    def test_duplicate_gets_its_own_seams(self):
        shirt, _ = self.load("shirt")
        copy = shirt.copy()
        copy.data = shirt.data.copy()
        self.scene.collection.objects.link(copy)
        select(copy)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(detection.boundary_loops(copy)), 2)
        self.assertEqual(len(self.seams(shirt)), 2)
        self.assertFalse(any(p.is_sewn for p in properties.pairs_of(self.scene, shirt)))


class ExactProject(Case):
    """A file in the layout real MD projects use."""

    def setUp(self):
        super().setUp()
        self.path = fake_md.write_shirt(os.path.join(tempfile.mkdtemp(), "shirt.zprj"))
        bpy.ops.stitcher.import_md("EXEC_DEFAULT", filepath=self.path)
        self.obj = bpy.context.view_layer.objects.active

    def runs(self):
        segments = {s.segment_id: [v.vertex_index for v in s.vertices] for s in self.props.seam_segments}
        return [(segments[p.group_a[0].segment_id], segments[p.group_b[0].segment_id])
                for p in bpy.context.scene.sew_pairs]

    def assert_exact(self):
        """Every seam follows the mesh, and its two sides lie together."""
        edges = {frozenset(e.vertices) for e in self.obj.data.edges}
        co = [v.co for v in self.obj.data.vertices]
        self.assertEqual(sorted(len(a) for a, _b in self.runs()), [10, 13, 13])
        for a, b in self.runs():
            for run in (a, b):
                self.assertTrue(all(frozenset(e) in edges for e in zip(run, run[1:])))
            self.assertLess(max((co[i] - co[j]).length for i, j in zip(a, b)), 0.002)

    def test_seams_follow_the_cloth(self):
        self.assertEqual(list(self.obj["md_pattern_names"]), ["Front", "Back", "Patch"])
        self.assert_exact()

    def test_import_sewing_again_gives_the_same(self):
        bpy.ops.stitcher.import_sewing()
        self.assert_exact()

    def test_patch_is_sewn_to_the_middle_of_the_front(self):
        before = len(self.obj.data.vertices)
        bpy.ops.stitcher.one_click_sew()
        self.assertEqual(len(self.obj.data.vertices), before - 13 - 13 - 10)
        # Of 9 edges, one belongs to a corner triangle that now is the front's own
        self.assertEqual((edge_face_counts(self.obj) == 3).sum(), 8)

    def test_fabrics(self):
        plain, printed = self.obj.data.materials
        self.assertEqual((plain.name.split(".")[0], printed.name.split(".")[0]), ("Plain", "Printed"))
        used = [p.material_index for p in self.obj.data.polygons]
        self.assertEqual(used.count(1), 18)
        shader = plain.node_tree.nodes["Principled BSDF"].inputs
        self.assertAlmostEqual(shader["Base Color"].default_value[0], 0.2140, 3)
        self.assertAlmostEqual(shader["Roughness"].default_value, 0.6, 3)
        self.assertEqual(json.loads(plain["md_physics"])["stretch_weft"], 100000.0)
        image = next(n for n in printed.node_tree.nodes if n.type == "TEX_IMAGE").image
        self.assertEqual(tuple(image.size), (2, 2))
        self.assertIsNotNone(image.packed_file)
        size = next(n for n in printed.node_tree.nodes if n.type == "MAPPING").inputs["Scale"].default_value
        self.assertAlmostEqual(size[0], 0.1)
        self.assertAlmostEqual(size[1], 0.05)
        self.assertEqual(self.obj.data.uv_layers.active.name, "UVMap")


def co(obj):
    return drape.world_points(obj)


def cylinder(radius, low, high, sides=32):
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    verts = [(radius * np.cos(a), radius * np.sin(a), z) for z in (low, high) for a in turn]
    faces = [(k, (k + 1) % sides, sides + (k + 1) % sides, sides + k) for k in range(sides)]
    faces += [tuple(range(sides, 2 * sides))]
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Body", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


class Mannequin(Case):
    def test_measurements_are_what_was_asked_for(self):
        from stitcher import mannequin

        for start in (mannequin.WOMAN, mannequin.MAN):
            for change in ({}, {"height": 1.6, "bust": 1.05, "waist": 0.9, "hip": 1.1}):
                body = mannequin.make(mannequin.replace(start, **change))
                for name in mannequin.GIRTHS:
                    self.assertAlmostEqual(body.tape(body.levels[name]), getattr(body.measures, name), delta=0.01)
        points, quads = mannequin.surface(body, 0.012)
        self.assertAlmostEqual(points[:, 2].max(), 1.6, delta=0.01)
        self.assertAlmostEqual(points[:, 2].min(), 0, delta=0.006)
        edges = np.sort(np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
        self.assertGreaterEqual(np.unique(edges, axis=0, return_counts=True)[1].min(), 2)  # no holes
        a, b, c = (points[quads[:, k]] for k in range(3))
        self.assertGreater((np.cross(b - a, c - a) * a).sum(), 0)  # facing out

    def test_fit_finds_the_pose_from_the_clothes(self):
        from stitcher import mannequin

        worn_by = mannequin.replace(mannequin.MAN, arm_angle=30.0, arm_forward=8.0, leg_angle=9.0, hip=1.05)
        body = mannequin.make(worn_by)
        points, _quads = mannequin.surface(body, 0.014)
        points = points + mannequin._slope(body, points) * 0.012
        arm = np.abs(points[:, 0]) - body.joint[0]
        cloth = points[(points[:, 2] < body.top) & (points[:, 2] > 0.12) & (arm < 0.24)]  # sleeves and legs, no hands
        found, back = mannequin.fit(cloth, mannequin.MAN)
        self.assertAlmostEqual(found.arm_angle, 30, delta=5)
        self.assertAlmostEqual(found.arm_forward, 8, delta=6)
        self.assertAlmostEqual(found.leg_angle, 9, delta=2.5)
        fitted = mannequin.make(found)
        self.assertGreater(np.percentile(fitted.distance(cloth - (0, back, 0)), 3), -0.006)
        skin, _quads = mannequin.surface(fitted, 0.014)
        self.assertGreater(len(skin), 1000)

    def test_buttons(self):
        for o in list(self.scene.objects):
            o.select_set(False)
        bpy.context.view_layer.objects.active = None
        self.assertEqual(bpy.ops.stitcher.add_mannequin(figure="MAN", height=1.9), {"FINISHED"})
        body = self.scene.stitcher_body
        self.assertAlmostEqual(co(body)[:, 2].max(), 1.9, delta=0.01)
        self.assertFalse(body.hide_get())
        self.assertEqual(bpy.ops.stitcher.add_mannequin(figure="WOMAN"), {"FINISHED"})
        self.assertIs(self.scene.stitcher_body, body)  # replaced, not a second one
        self.assertAlmostEqual(co(body)[:, 2].max(), 1.72, delta=0.01)

    def test_a_garment_is_no_avatar(self):
        path = fake_md.write_shirt(os.path.join(tempfile.mkdtemp(), "shirt.zprj"))
        bpy.ops.stitcher.import_md("EXEC_DEFAULT", filepath=path)
        shirt = bpy.context.view_layer.objects.active
        self.scene.stitcher_body = shirt  # as an older file may have it
        self.assertIsNone(drape.body_parts(self.scene))
        self.assertIsNone(self.scene.stitcher_body)
        self.assertEqual(bpy.ops.stitcher.add_mannequin(figure="WOMAN"), {"FINISHED"})
        self.assertIs(bpy.context.view_layer.objects.active, shirt)
        self.assertIsNotNone(drape.body_parts(self.scene))


class RunningTools(Case):
    """Panel buttons work while a sewing tool runs, so its seams can go at any time."""

    def test_seams_changed_from_outside(self):
        from stitcher.operators.modal_tool import ViewportTool, seams_now

        class Tool(ViewportTool):
            bl_label, starts, handled = "Tool", 0, 0

            def __init__(self, scene):
                self.changed, self.seams = False, seams_now(scene)
                self.token = ViewportTool.running = object()

            def on_start(self, context):
                self.starts += 1

            def _handle(self, context, event):
                self.handled += 1
                return {"RUNNING_MODAL"}

        obj = grid("Sheet", 4, 4)
        select(obj)
        bpy.ops.stitcher.detect_boundaries()
        ids = [s.segment_id for s in self.props.seam_segments]
        tool = Tool(self.scene)
        tool.modal(bpy.context, None)
        self.assertEqual((tool.starts, tool.handled), (0, 1))
        stitching.create_pair(self.scene, ids[:1], ids[1:2])
        tool.modal(bpy.context, None)
        self.assertEqual((tool.starts, tool.handled), (1, 2))  # starts afresh, once
        tool.modal(bpy.context, None)
        self.assertEqual((tool.starts, tool.handled), (1, 3))
        newer = Tool(self.scene)  # started from the panel: the first gives way
        self.assertIn("CANCELLED", tool.modal(bpy.context, None))
        bpy.ops.stitcher.clear_boundaries()
        self.assertIn("CANCELLED", newer.modal(bpy.context, None))
        self.assertEqual(newer.handled, 0)
        self.assertIsNone(ViewportTool.running)


class SimulationCase(Case):
    def settings(self, **values):
        sim = self.scene.stitcher_sim
        for name in ("distance", "steps", "keep_folds", "layers", "fall", "gravity", "friction"):
            sim.property_unset(name)
        for name, value in values.items():
            setattr(sim, name, value)
        self.scene.stitcher_body = None

    def pin(self, obj, points):
        group = obj.vertex_groups.new(name="Pin")
        group.add([int(i) for i in points], 1.0, "REPLACE")

    def simulate(self, obj, frames):
        select(obj)
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=frames), {"FINISHED"})
        out = co(bpy.context.view_layer.objects.active)
        self.assertTrue(np.isfinite(out).all())
        return out

    def md(self, **shape):
        path = fake_md.write_shirt(os.path.join(tempfile.mkdtemp(), "shirt.zprj"))
        fake_md.add_avatar(path, **shape)
        bpy.ops.stitcher.import_md("EXEC_DEFAULT", filepath=path)
        return bpy.context.view_layer.objects.active, path


class Simulation(SimulationCase):
    def test_hanging_cloth_has_its_true_length(self):
        """A metre of cloth stretches by weight * g / (2 * stiffness)."""
        for distance in (40, 20):
            self.settings(distance=distance)
            obj = grid("Sheet", 30, 30)
            obj.rotation_euler.x = np.pi / 2
            obj.location.z = 1.0
            bpy.context.view_layer.update()
            top = np.nonzero(co(obj)[:, 2] > 1.99)[0]
            self.pin(obj, top)
            select(obj)
            bpy.ops.stitcher.fabric_preset(preset="Jersey Knit")
            after = self.simulate(obj, 90)
            values = drape.PRESETS["Jersey Knit"]
            ideal = values["density"] * 1e3 * 9.81 / (2 * values["stretch_warp"] * 1e-3)
            self.assertAlmostEqual(1 - after[:, 2].min(), ideal, delta=0.025)
            self.assertLess(np.abs(after[top, 2] - 2).max(), 1e-4)
            bpy.data.objects.remove(obj)

    def test_patterns_drawn_in_blender_are_sewn_round_a_body(self):
        self.settings(distance=25)
        front = grid("Front", 14, 14, origin=(-0.3, 0, 0.6), size=(0.6, 0.5))
        back = grid("Back", 14, 14, origin=(-0.3, 0, 0.6), size=(0.6, 0.5))
        for obj, y in ((front, -0.25), (back, 0.25)):
            for v in obj.data.vertices:
                v.co = (v.co.x, y, 0.6 + v.co.y)
        select(front, back)
        bpy.ops.stitcher.detect_boundaries()
        sides = {}
        for seg in self.props.seam_segments:
            points = np.array([v.world_co for v in seg.vertices])
            if np.ptp(points[:, 0]) < 1e-6:
                sides[(seg.object_name, points[0, 0] > 0)] = seg.segment_id
        for right in (True, False):
            stitching.create_pair(self.scene, [sides[("Front", right)]], [sides[("Back", right)]])
        # Shoulders to stop it slipping: a post a little wider than the tube
        self.scene.stitcher_body = cylinder(0.195, 0.0, 1.6)
        before = [len(front.data.vertices), len(back.data.vertices)]
        after = self.simulate(front, 60)
        self.assertEqual(len(after), sum(before))  # nothing is welded: seams can still be edited
        self.assertEqual([p.is_sewn for p in self.scene.sew_pairs], [False, False])
        obj = bpy.context.view_layer.objects.active
        for pair in self.scene.sew_pairs:
            a, b = stitching.oriented_groups(self.props, pair)
            a, b = (np.array([v.world_co for v in side[0]]) for side in (a, b))
            self.assertLess(np.linalg.norm(a - b, axis=1).max(), 0.001)
        self.assertGreater(np.linalg.norm(after[:, :2], axis=1).min(), 0.193)
        self.assertGreater(np.median(after[:, 2]), 0.75)
        self.assertEqual([layer.name for layer in obj.data.uv_layers][0], "UVMap")
        self.assertIn(flat.PATTERN, obj.data.uv_layers)

    def test_cloth_does_not_fall_through_cloth(self):
        self.settings(distance=25)
        lower = grid("Lower", 20, 20, origin=(-0.25, -0.25, 1.0), size=(0.5, 0.5))
        upper = grid("Upper", 12, 12, origin=(-0.15, -0.15, 1.05), size=(0.3, 0.3))
        select(upper, lower)
        bpy.context.view_layer.objects.active = lower
        bpy.ops.object.join()
        x = co(lower)
        rim = (np.abs(x[:, 2] - 1.0) < 1e-6) & (np.abs(x[:, :2]).max(1) > 0.249)
        self.pin(lower, np.nonzero(rim)[0])
        after = self.simulate(lower, 60)
        top = x[:, 2] > 1.01
        self.assertGreater(after[top, 2].min(), after[~top, 2].min() - 0.01)
        self.assertGreater(after[top, 2].min(), 0.8)

    def test_avatar_is_read_from_the_project(self):
        obj, path = self.md(radius=100.0)
        parts = avatar.read(path)
        self.assertEqual([p.name for p in parts], ["body"])
        self.assertAlmostEqual(float(parts[0].verts[:, 1].max()), 1400, 2)
        self.assertEqual(bpy.ops.stitcher.load_avatar(), {"FINISHED"})
        body = self.scene.stitcher_body
        self.assertTrue(body.hide_get() and body.hide_render)
        self.assertAlmostEqual(co(body)[:, 2].max(), 1.4, 4)

    def test_md_garment_stays_on_its_avatar(self):
        self.settings(distance=25)
        obj, _path = self.md(radius=100.0, low=-600.0)
        before = co(obj)
        after = self.simulate(obj, 45)  # finds the avatar by itself
        self.assertIsNotNone(self.scene.stitcher_body)
        self.assertLess(np.abs(np.median(after[:, 2] - before[:, 2])), 0.02)
        start = np.linalg.norm(before[:, :2], axis=1).min()
        self.assertGreater(np.linalg.norm(after[:, :2], axis=1).min(), min(0.098, start - 1e-4))

    def test_settled_garment_hangs_still(self):
        """Nothing is pulled, so nothing moves: straight from MD and on a second go."""
        self.settings(distance=25)
        obj, _path = self.md(radius=100.0, low=-600.0)
        before = co(obj)
        after = self.simulate(obj, 30)
        self.assertLess(np.abs(after - before).max(), 0.0005)
        self.assertLess(np.abs(self.simulate(obj, 30) - after).max(), 0.0005)

    def test_garment_falls_without_what_held_it(self):
        self.settings(distance=25)
        obj, _path = self.md(radius=100.0, low=-600.0)
        first = np.median(self.simulate(obj, 10)[:, 2])
        self.scene.stitcher_body.location.z -= 3  # the avatar goes, the garment does not
        bpy.context.view_layer.update()
        self.assertLess(np.median(self.simulate(obj, 25)[:, 2]), first - 0.05)

    def test_pulled_cloth_comes_back(self):
        from stitcher.operators.simulate import Session

        self.settings(distance=25)
        obj, _path = self.md(radius=100.0, low=-600.0)
        select(obj)
        session = Session(bpy.context, obj)
        session.prepare()
        x = session.light.start
        held = np.argsort(x[:, 2])[:6]
        for k in range(50):
            session.drag = (held, x[held] + (0, 0, 0.03)) if k < 10 else None
            session.step()
            if k == 9:
                self.assertGreater(np.linalg.norm(session.light_now - x, axis=1).max(), 0.02)
        self.assertLess(np.median(np.linalg.norm(session.light_now - x, axis=1)), 0.01)
        session.cloth.release()  # a new fabric, say: its weight is its own again
        self.assertEqual(session.cloth._weightless().max(), 0)

    def test_layers_keep_their_sides(self):
        """Fine folds of an inner layer do not come through the layer on top."""
        from stitcher.cloth import pieces

        self.settings(distance=30)
        outer = grid("Outer", 20, 20, origin=(0, 0, 1.004), size=(0.4, 0.4))
        inner = grid("Inner", 60, 60, origin=(0, 0, 1.0), size=(0.4, 0.4))
        for v in inner.data.vertices:
            v.co.z += 0.003 * np.sin(v.co.x * 400)
        select(inner, outer)
        bpy.context.view_layer.objects.active = outer
        bpy.ops.object.join()
        mesh = drape.gather(self.scene, outer)
        light = pieces.light_copy(mesh, 0.03)
        np.testing.assert_allclose(light.dress(light.start), mesh.x, atol=1e-6)
        n = 21 * 21
        x = light.start.copy()
        cloth = light.cloth(True)
        pairs = cloth._layer_contacts()
        cloth.squeeze = np.zeros_like(cloth.x)
        moved = cloth.x + np.random.default_rng(0).normal(0, 0.002, cloth.x.shape)
        start = moved.copy()
        cloth._push_layers(moved, cloth.x.copy(), pairs)
        push = (moved - start) * cloth.mass[:, None]  # as hard one way as the other
        self.assertGreater(np.abs(push).sum(), 0)
        self.assertLess(np.abs(push.sum(0)).max(), 1e-9 * np.abs(push).sum() + 1e-15)
        top = light.piece == light.piece[np.argmax(x[:, 2])]
        x[top, 2] -= 0.003  # pressed together: the folds would show
        out = light.dress(x)
        self.assertLess((out[n:, 2] > out[:n, 2].max() + 1e-4).mean(), 0.02)
        light.layers = light.layers[0], None
        out = light.dress(x)
        self.assertGreater((out[n:, 2] > out[:n, 2].max() + 1e-4).mean(), 0.05)

    def test_poses_plan_the_retopo(self):
        """The garment is simulated on a moving mannequin, then put back; joints get density."""
        self.settings(distance=20)
        obj, path = self.md(radius=100.0, low=-600.0)
        from stitcher.cloth import poses

        select(obj)
        with self.assertRaises(RuntimeError):  # nothing to move yet
            bpy.ops.stitcher.simulate_poses("EXEC_DEFAULT")
        self.assertEqual(bpy.ops.stitcher.add_mannequin(figure="WOMAN", fit=False), {"FINISHED"})
        body = self.scene.stitcher_body
        before, stood = co(obj), co(body)
        kept, poses.POSES = poses.POSES, tuple(p for p in poses.POSES if p["name"] in ("Bend forward", "Twist"))
        try:
            self.assertEqual(bpy.ops.stitcher.simulate_poses("EXEC_DEFAULT"), {"FINISHED"})
        finally:
            poses.POSES = kept
        self.assertLess(np.abs(co(obj) - before).max(), 1e-5)
        self.assertLess(np.abs(co(body) - stood).max(), 1e-5)
        self.assertFalse(drape.running)
        self.assertEqual(self.scene.stitcher_sim.distance, 20)

    def test_mannequin_limbs_stay_whole(self):
        """Cloth cutting deep into a thin arm draws the skin in, not inside out."""
        from stitcher import mannequin

        class Rod:  # 2 cm thick, along X
            @staticmethod
            def distance(p):
                return np.linalg.norm(p[:, 1:], axis=1) - 0.01

        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        skin = np.stack([np.zeros(24), 0.01 * np.cos(turn), 0.01 * np.sin(turn)], 1)
        cloth = np.array([(0, 0.001, 0), (0, -0.001, 0), (0, 0, 0.001), (0, 0, -0.001)], float)
        out = mannequin.make_way(skin, Rod, cloth)
        self.assertLess(np.linalg.norm(out[:, 1:], axis=1).max(), 0.01 + 1e-9)
        self.assertGreater((out * skin).sum(1).min(), 0)  # each on its own side

    def test_linear_algebra_takes_turns(self):
        """Blender 4.0 crashes when two threads are in numpy's LAPACK at once."""
        import re
        import threading
        from stitcher import linalg

        root = os.path.dirname(linalg.__file__)
        for folder, _dirs, files in os.walk(root):
            for name in files:
                if name.endswith(".py") and name != "linalg.py":
                    with open(os.path.join(folder, name), encoding="utf-8") as file:
                        self.assertIsNone(re.search(
                            r"np\.(linalg\.(?!norm|LinAlgError)|polyfit|roots)", file.read()), name)
        many = np.random.default_rng(0).random((4000, 3, 3)) + np.eye(3) * 3
        want, worst, stop = np.linalg.inv(many), [0.0], []

        def work():
            while not stop:
                worst[0] = max(worst[0], np.abs(linalg.inv(many) - want).max())

        thread = threading.Thread(target=work)
        thread.start()
        try:
            for _ in range(20000):
                np.testing.assert_allclose(linalg.solve(np.eye(2) * 2, np.ones((2, 1))), 0.5)
        finally:
            stop.append(1)
            thread.join()
        self.assertLess(worst[0], 1e-12)

    def test_a_button_or_the_mannequin_is_selected(self):
        """Simulate knows which garment is meant, and does without a stored scale."""
        self.settings(distance=20)
        obj, _path = self.md(radius=100.0, low=-600.0)
        button = next(o for o in obj.children if o.type == "MESH")
        select(button)
        self.assertIs(drape.meant(bpy.context), obj)
        self.assertEqual(bpy.ops.stitcher.add_mannequin(figure="MAN"), {"FINISHED"})
        select(button)
        still = co(button)
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=2), {"FINISHED"})
        self.assertNotIn("md_layout_scale", button)
        self.assertLess(np.abs(co(button) - still).max(), 0.01)
        select(self.scene.stitcher_body)
        self.assertIs(drape.meant(bpy.context), obj)
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=2), {"FINISHED"})
        scale = obj["md_layout_scale"]
        del obj["md_layout_scale"]
        select(obj)
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=1), {"FINISHED"})
        self.assertAlmostEqual(obj["md_layout_scale"] / scale, 1, 1)

    def rigged(self):
        """Our mannequin as somebody else's character: skinned to an armature with
        its own bone names, which walks off and lifts an arm."""
        from stitcher import deform
        from stitcher.cloth import poses
        from stitcher.operators.add_mannequin import skeleton_of

        bpy.ops.stitcher.add_mannequin(figure="WOMAN", fit=False)
        body = self.scene.stitcher_body
        skeleton = skeleton_of(body)
        weight = poses._full(*deform.skin_weights(drape.world_points(body), skeleton), len(skeleton.names))
        for key in list(body.keys()):
            del body[key]
        data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", data)
        self.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for b, name in enumerate(skeleton.names):
            bone = data.edit_bones.new("DEF_" + name)
            bone.head, bone.tail = skeleton.head[b], skeleton.tail[b]
            if skeleton.parent[b] >= 0:
                bone.parent = data.edit_bones["DEF_" + skeleton.names[skeleton.parent[b]]]
        bpy.ops.object.mode_set(mode="OBJECT")
        for b, name in enumerate(skeleton.names):
            group = body.vertex_groups.new(name="DEF_" + name)
            for i in np.nonzero(weight[:, b] > 0.001)[0]:
                group.add([int(i)], float(weight[i, b]), "REPLACE")
        body.modifiers.new("Armature", "ARMATURE").object = rig
        body.parent = rig
        arm = rig.pose.bones["DEF_upperarm.L"]
        arm.rotation_mode = "XYZ"
        for frame, turn, way in ((1, 0.4, 0.0), (9, 1.0, -0.5)):
            arm.rotation_euler = (turn, 0, 0)
            arm.keyframe_insert("rotation_euler", frame=frame)
            rig.location = (0, way, 0)
            rig.keyframe_insert("location", frame=frame)
        self.scene.frame_start, self.scene.frame_end = 1, 9
        return body, rig

    def test_poses_follow_a_rig(self):
        """An animated character is played with the garment on it, though it was fitted
        to the rest pose and the character stands elsewhere now; all is put back."""
        from stitcher.operators import wear_test

        self.settings(distance=20)
        obj, _path = self.md(radius=100.0, low=-600.0)
        body, rig = self.rigged()
        self.assertTrue(wear_test.rigs(self.scene))
        self.scene.frame_set(7)
        select(obj)
        before, seen = co(obj), {}
        real = wear_test.poses.WearTest.follow

        def follow(test, now):
            real(test, now)
            seen[test.name] = test.cloth.particles().mean(0) - test.light.start.mean(0)

        wear_test.poses.WearTest.follow = follow
        try:
            self.assertEqual(bpy.ops.stitcher.simulate_poses("EXEC_DEFAULT"), {"FINISHED"})
        finally:
            wear_test.poses.WearTest.follow = real
        self.assertEqual(list(seen), [f"frame {k}" for k in range(1, 10)])
        self.assertLess(abs(seen["frame 1"][1]), 0.06)
        self.assertLess(abs(seen["frame 9"][1] + 0.5), 0.06)  # it came along
        self.assertLess(np.abs(co(obj) - before).max(), 1e-5)
        self.assertEqual(self.scene.frame_current, 7)
        self.assertEqual(rig.data.pose_position, "POSE")
        self.assertFalse(body.hide_get())
        self.assertNotIn("Stitcher Preview", bpy.data.objects)
        self.assertFalse(drape.running)
        # No such animation
        self.scene.frame_start = self.scene.frame_end = 9
        self.scene.stitcher_sim.motion = "ANIMATION"
        select(obj)
        obj.vertex_groups.clear()
        bpy.ops.stitcher.simulate_poses("EXEC_DEFAULT")
        self.assertFalse(obj.vertex_groups)
        # Not worn at all
        self.scene.stitcher_sim.motion = "POSES"
        obj.location.x += 3
        bpy.context.view_layer.update()
        bpy.ops.stitcher.simulate_poses("EXEC_DEFAULT")
        self.assertFalse(obj.vertex_groups)

    def test_movement_of_bones(self):
        """Bones are read back from the points they carry; one without points goes along."""
        from stitcher.cloth import rig

        rng = np.random.default_rng(1)
        points = rng.normal(size=(60, 3))
        weight = np.zeros((60, 3))
        weight[:30, 1] = weight[30:, 2] = 1
        a = 0.7
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        after = points + (1, 2, 3)
        after[30:] = points[30:] @ turn.T
        out = rig.movement(points, after, weight, [-1, 0, 1])
        np.testing.assert_allclose(out[1][:3, 3], (1, 2, 3), atol=1e-9)
        np.testing.assert_allclose(out[0], out[1])
        np.testing.assert_allclose(out[2][:3, :3], turn, atol=1e-9)
        heads = np.zeros((3, 3))
        np.testing.assert_allclose(rig.between(out, heads, [-1, 0, 1], 1.0), out, atol=1e-9)
        np.testing.assert_allclose(rig.between(out, heads, [-1, 0, 1], 0.0), np.tile(np.eye(4), (3, 1, 1)), atol=1e-9)

    def test_density_leaves_seams_closed(self):
        """Refined or not, a retopo has the same open edges; awkward outlines refine too."""
        import bmesh
        from stitcher.operators import retopo_native

        square = np.array([(x, 0.0) for x in np.arange(0, 1, 0.1)] + [(1.0, y) for y in np.arange(0, 1, 0.1)]
                          + [(1 - x, 1.0) for x in np.arange(0, 1, 0.1)] + [(0.0, 1 - y) for y in np.arange(0, 1, 0.1)])
        even, _faces = retopo_native._fill_outline(square, 0.1)
        points, faces = retopo_native._fill_outline(square, 0.1, lambda q: (q[:, 0] > 0.5).astype(int), 1)
        np.testing.assert_allclose(points[:len(square)], square, atol=1e-9)
        left = points[len(square):, 0] < 0.45
        self.assertGreater((~left).sum(), 2.5 * left.sum())
        self.assertGreater(len(points), len(even))
        area = sum(abs(sum(points[f[i]][0] * points[f[i - 1]][1] - points[f[i - 1]][0] * points[f[i]][1]
                           for i in range(len(f)))) / 2 for f in faces)
        self.assertAlmostEqual(area, 1, 6)

        def outline(density):
            obj, _path = self.md()
            if density:
                x = co(obj)
                retopo_native.write_density_group(obj, (x[:, 0] > np.median(x[:, 0])).astype(float))
            select(obj)
            bpy.ops.stitcher.retopo_native("EXEC_DEFAULT", edge_length=0.03, density_boost=3)
            bm = bmesh.new()
            bm.from_mesh(bpy.context.view_layer.objects.active.data)
            return len(bm.faces), sum(e.calc_length() for e in bm.edges if e.is_boundary)

        plain, dense = outline(False), outline(True)
        self.assertGreater(dense[0], plain[0] * 1.2)
        self.assertAlmostEqual(dense[1], plain[1], delta=0.03 * plain[1])

    def test_skeleton_poses(self):
        from stitcher import deform, mannequin
        from stitcher.cloth import poses

        body = mannequin.make(mannequin.WOMAN)
        bones = mannequin.skeleton(body)
        up = next(p for p in poses.POSES if p["name"] == "Arms up")
        change = poses.matrices(bones, up)
        for side in "LR":
            k = bones.index(f"hand.{side}")
            hand = change[k][:3, :3] @ bones.tail[k] + change[k][:3, 3]
            self.assertGreater(hand[2], 1.72)
            self.assertGreater(hand[0] * (1 if side == "L" else -1), 0.15)
        self.assertTrue(np.allclose(poses.matrices(bones, up, 0), np.eye(4)))
        skin, _quads = mannequin.surface(mannequin.make(mannequin.replace(mannequin.WOMAN, arm_angle=25)), 0.015)
        found = deform.fit_humanoid_body(skin)  # any other avatar, with its arms held low
        k = found.index("upperarm.L")
        way = found.tail[k] - found.head[k]
        self.assertAlmostEqual(np.degrees(np.arctan2(way[0], -way[2])), 25, delta=8)

    def test_places_on_slivers_stay_finite(self):
        from stitcher.cloth import pieces

        corners = np.array([(0.0, 0.0), (1.0, 0.0), (0.5, 1e-13)])
        points = np.array([(0.5, 0.3), (2.0, -1.0), (0.2, 0.0)])
        _which, share, _off = pieces._where(points, corners, np.array([[0, 1, 2]]))
        self.assertTrue(np.isfinite(share).all())
        self.assertTrue(np.allclose(share.sum(1), 1))
        self.assertLess(np.abs(share).max(), 5)

    def test_nothing_to_hang_on_is_refused(self):
        self.settings()
        obj = grid("Sheet", 4, 4)
        select(obj)
        before = co(obj)
        with self.assertRaises(RuntimeError):
            bpy.ops.stitcher.simulate("EXEC_DEFAULT")
        self.assertTrue((co(obj) == before).all())

    def test_fabric_values_are_kept_as_md_text(self):
        obj = grid("Sheet", 2, 2)
        select(obj)
        bpy.ops.stitcher.fabric_preset(preset="Denim")
        material = obj.active_material
        self.assertAlmostEqual(material.stitcher_fabric.density, 400, 3)
        material.stitcher_fabric.density = 250
        values = json.loads(material["md_physics"])
        self.assertAlmostEqual(values["density"], 250e-6, 9)
        self.assertEqual(values["preset"], "Denim")
        self.assertAlmostEqual(drape.fabric_table(obj)[0, 6], 0.25, 6)


class Reshaping(SimulationCase):
    """Edit Pattern: the 2D shape changes, everything on it stays."""

    def shirt(self):
        obj, _path = self.md(radius=100.0, low=-600.0)
        return obj, flat.sheet(self.scene)[obj.name]

    def corner(self, outline, x, y):
        shape = outline.shape(0)[outline.points[0]]
        return int(np.argmin(np.abs(shape - (x, y)).sum(1)))

    def edit(self, obj, g, pattern, points, step, match=False):
        outline = reshape.Outline(g, pattern)
        chosen = {self.corner(outline, *p) for p in points}
        edit = reshape.Edit(obj, g, outline, 0, outline.follow_points(0, chosen), match)
        fits = edit.move(step)
        edit.keep(obj)
        return fits

    def test_points_and_edges(self):
        obj, g = self.shirt()
        outline = reshape.Outline(g, 0)
        self.assertEqual([len(p) for p in outline.points], [4])
        lengths = sorted(outline.length(0, k) for k in range(4))
        np.testing.assert_allclose(lengths, [0.3, 0.3, 0.4, 0.4], atol=1e-3)

    def test_edge_moves_by_exactly_that_much(self):
        obj, g = self.shirt()
        places = reshape.layout(g)
        self.edit(obj, g, 0, [(-0.15, -0.2), (0.15, -0.2)], (0, -0.1))
        np.testing.assert_allclose(g.high[0] - g.low[0], (0.3, 0.5), atol=1e-4)
        np.testing.assert_allclose(g.high[1] - g.low[1], (0.3, 0.4), atol=1e-4)
        after = flat.FlatGarment(obj)  # as stored
        np.testing.assert_allclose(after.high[0] - after.low[0], (0.3, 0.5), atol=1e-4)
        np.testing.assert_allclose(reshape.layout(after), reshape.layout(g), atol=1e-4)
        # The far edge stays put, the inside spreads evenly
        moved = reshape.layout(after) - places
        mine = np.repeat(g.tri_owner == 0, 3)[np.argsort(g.tri_corner.ravel())]
        y = places[mine, 1] - places[mine, 1].min()
        np.testing.assert_allclose(moved[mine, 1], -0.1 * (1 - y / 0.4), atol=2e-3)
        self.assertLess(np.abs(moved[~mine]).max(), 1e-6)
        np.testing.assert_allclose(reshape.get_worn(obj), places, atol=1e-4)
        layout = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.attributes["md_layout"].data.foreach_get("vector", layout)
        corner = flat._get(obj.data.loops, "vertex_index", len(obj.data.loops))
        np.testing.assert_allclose(layout.reshape(-1, 3)[corner, :2], reshape.layout(after), atol=3e-4)

    def test_print_is_not_stretched(self):
        obj, g = self.shirt()

        def scale():
            fabric, place = reshape._uv(obj.data, "Fabric"), reshape.layout(flat.FlatGarment(obj))
            t = g.tri_corner[g.tri_owner == 0]
            a, b = fabric[t[:, 1]] - fabric[t[:, 0]], place[t[:, 1]] - place[t[:, 0]]
            return np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)

        before = scale()
        self.edit(obj, g, 0, [(0.15, 0.2)], (0.05, 0.08))
        np.testing.assert_allclose(scale(), before, rtol=0.01)

    def test_seams_survive(self):
        obj, g = self.shirt()
        before = [[r.segment_id for r in (*p.group_a, *p.group_b)] for p in self.scene.sew_pairs]
        count = len(obj.data.vertices), len(obj.data.polygons)
        self.edit(obj, g, 0, [(0.15, 0.2)], (0.05, 0.0))
        self.assertEqual(before, [[r.segment_id for r in (*p.group_a, *p.group_b)] for p in self.scene.sew_pairs])
        self.assertEqual(count, (len(obj.data.vertices), len(obj.data.polygons)))
        for pair in self.scene.sew_pairs:
            self.assertIsNotNone(stitching.oriented_groups(self.props, pair))

    def spot(self, outline, x, y):
        return outline.nearest(np.array((x, y)))[0]

    def test_add_a_point(self):
        """A point anywhere on an edge: the shape, the sewing and the 3D stay as they are."""
        obj, g = self.shirt()
        area = np.abs(reshape._signed(g.local[g.tris])).sum()
        pairs = [[r.segment_id for r in (*p.group_a, *p.group_b)] for p in self.scene.sew_pairs]
        low = drape.world_points(obj).min(0), drape.world_points(obj).max(0)
        many = len(obj.data.vertices)
        outline = reshape.Outline(g, 0, self.props)
        n = len(outline.points[0])
        g, place = reshape.add_point(self.scene, obj, g, outline, self.spot(outline, -0.0437, -0.2), False)
        self.assertEqual(len(obj.data.vertices), many + 1)
        np.testing.assert_allclose(g.local[place], (-0.0437, -0.2), atol=1e-4)
        self.assertAlmostEqual(np.abs(reshape._signed(g.local[g.tris])).sum(), area, 6)
        outline = reshape.Outline(g, 0, self.props)
        self.assertEqual(len(outline.points[0]), n + 1)
        self.assertIn(place, outline.runs[0][outline.points[0]])
        self.assertEqual(pairs, [[r.segment_id for r in (*p.group_a, *p.group_b)] for p in self.scene.sew_pairs])
        for pair in self.scene.sew_pairs:
            self.assertIsNotNone(stitching.oriented_groups(self.props, pair))
        np.testing.assert_allclose((drape.world_points(obj).min(0), drape.world_points(obj).max(0)), low, atol=1e-6)
        # A place next to a vertex uses that vertex
        corner = self.spot(outline, 0.1497, -0.2)
        reshape.add_point(self.scene, obj, g, outline, corner, False)
        self.assertEqual(len(obj.data.vertices), many + 1)
        # Stored: read again from the mesh, it is still there
        flat.forget()
        g = flat.sheet(self.scene)[obj.name]
        outline = reshape.Outline(g, 0, self.props)
        self.assertEqual(len(outline.points[0]), n + 1)
        # It moves by itself, its neighbours stay
        k = self.corner(outline, -0.0437, -0.2)
        edit = reshape.Edit(obj, g, outline, 0, outline.follow_points(0, {k}), False)
        self.assertTrue(edit.move((0, -0.05)))
        edit.keep(obj)
        np.testing.assert_allclose(g.high[0] - g.low[0], (0.3, 0.45), atol=1e-4)
        # and taken away again, the edge is straight
        outline = reshape.Outline(g, 0, self.props)
        k = int(np.argmin(outline.shape(0)[outline.points[0]][:, 1]))
        self.assertEqual(reshape.remove_point(self.scene, obj, g, outline, 0, k, False), "GONE")
        np.testing.assert_allclose(g.high[0] - g.low[0], (0.3, 0.4), atol=1e-4)
        outline = reshape.Outline(g, 0, self.props)
        self.assertEqual(len(outline.points[0]), n)
        self.assertAlmostEqual(np.abs(reshape._signed(g.local[g.tris])).sum(), area, 5)

    def test_points_split_segments(self):
        """Segment Sewing starts and ends at points; what is sewn stays whole."""
        obj, g = self.shirt()

        def loose():
            used = {r.segment_id for p in self.scene.sew_pairs for q in (p.group_a, p.group_b) for r in q}
            return sum(s.segment_id not in used for s in self.props.seam_segments)

        outline = reshape.Outline(g, 0, self.props)
        sewn = {s.segment_id: len(s.vertices) for s in self.props.seam_segments}
        before = loose()
        ends = reshape._sewn_ends(self.scene, obj.name)
        run = outline.runs[0]
        for x, y in ((0, -0.2), (0, 0.2), (0.15, 0), (-0.15, 0)):
            spot = self.spot(outline, x + 0.0031 * (y != 0), y + 0.0031 * (x != 0))
            used = {r.segment_id for p in self.scene.sew_pairs for q in (p.group_a, p.group_b) for r in q}
            here = {int(g.place_of[spot[0]]), int(g.place_of[spot[1]])}
            if not any(here <= {v.vertex_index for v in s.vertices}
                       for s in self.props.seam_segments if s.segment_id in used):
                break
        g, place = reshape.add_point(self.scene, obj, g, outline, spot, False)
        self.assertEqual(loose(), before + 1)
        outline = reshape.Outline(g, 0, self.props)
        k = int(np.nonzero(outline.runs[0][outline.points[0]] == place)[0][0])
        self.assertEqual(reshape.remove_point(self.scene, obj, g, outline, 0, k, False), "GONE")
        self.assertEqual(loose(), before)
        self.assertTrue(ends and len(run) and sewn)

    def test_remove_a_corner(self):
        """The border runs straight past a corner that is taken away; a sewn one stays."""
        obj, g = self.shirt()
        outline = reshape.Outline(g, 0, self.props)
        ends = reshape._sewn_ends(self.scene, obj.name)
        run, pts = outline.runs[0], outline.points[0]
        k = next(k for k in range(len(pts)) if int(g.place_of[run[pts[k]]]) in ends)
        self.assertEqual(reshape.remove_point(self.scene, obj, g, outline, 0, k, False), "SEWN")
        self.scene.sew_pairs.clear()
        obj, g = self.shirt()
        self.scene.sew_pairs.clear()
        from stitcher import detection
        detection.rebuild_segments(self.scene)
        area = np.abs(reshape._signed(g.local[g.tris[g.tri_owner == 0]])).sum()
        outline = reshape.Outline(g, 0, self.props)
        self.assertEqual(len(outline.points[0]), 4)
        self.assertEqual(reshape.remove_point(
            self.scene, obj, g, outline, 0, self.corner(outline, 0.15, 0.2), False), "GONE")
        self.assertAlmostEqual(np.abs(reshape._signed(g.local[g.tris[g.tri_owner == 0]])).sum(), area / 2, 3)
        outline = reshape.Outline(g, 0, self.props)
        self.assertEqual(len(outline.points[0]), 3)
        self.assertEqual(reshape.remove_point(self.scene, obj, g, outline, 0, 0, False), "FEW")
        self.assertIsNotNone(reshape.get_worn(obj))  # the 3D still has to follow

    def test_points_come_in_pairs(self):
        """Pieces cut the same get and lose their points together, mirrored too."""
        obj, g = self.shirt()
        twins = reshape.matching(obj, g, 0)
        self.assertTrue(twins)
        other, mirrored = twins[0]
        outline = reshape.Outline(g, 0, self.props)
        n = len(reshape.Outline(g, other, self.props).points[0])
        g, place = reshape.add_point(self.scene, obj, g, outline, self.spot(outline, -0.05, -0.2), True)
        there = reshape.Outline(g, other, self.props)
        self.assertEqual(len(there.points[0]), n + 1)
        x = there.shape(0)[there.points[0]]
        self.assertLess(np.linalg.norm(x - (0.05 if mirrored else -0.05, -0.2), axis=1).min(), 1e-3)
        outline = reshape.Outline(g, 0, self.props)
        k = int(np.nonzero(outline.runs[0][outline.points[0]] == place)[0][0])
        self.assertEqual(reshape.remove_point(self.scene, obj, g, outline, 0, k, True), "GONE")
        self.assertEqual(len(reshape.Outline(g, other, self.props).points[0]), n)

    def test_undo_a_point_while_simulating(self):
        obj, g = self.shirt()
        outline = reshape.Outline(g, 0, self.props)
        n, many = len(outline.points[0]), len(obj.data.vertices)
        reshape.history.clear()
        drape.running.add(obj.name)
        try:
            g, _place = reshape.add_point(self.scene, obj, g, outline, self.spot(outline, 0.043, -0.2), False)
            self.assertEqual(len(obj.data.vertices), many)  # the simulation counts on them
            self.assertEqual(len(reshape.Outline(g, 0, self.props).points[0]), n + 1)
            self.assertEqual(reshape.take_back(self.scene), obj.name)
        finally:
            drape.running.discard(obj.name)
            reshape.history.clear()
        self.assertEqual(len(reshape.Outline(g, 0, self.props).points[0]), n)

    def test_matching_pieces_change_together(self):
        obj, g = self.shirt()
        self.assertEqual([p for p, _m in reshape.matching(obj, g, 0)], [1])
        self.assertEqual(reshape.matching(obj, g, 2), [])
        self.edit(obj, g, 0, [(-0.15, -0.2), (0.15, -0.2)], (0, -0.1), match=True)
        np.testing.assert_allclose((g.high - g.low)[:2], [(0.3, 0.5)] * 2, atol=1e-3)

    def test_mirrored_piece(self):
        a = grid("Half", 8, 8, size=(0.4, 0.4))
        for v in a.data.vertices:  # a slanted side tells left from right
            v.co.x = v.co.x * (1 - 0.8 * v.co.y) + 0.1
        b = a.copy()
        b.data = a.data.copy()
        self.scene.collection.objects.link(b)
        for v in b.data.vertices:
            v.co.x = -v.co.x
        b.data.flip_normals()  # still facing the same way
        select(a, b)
        bpy.context.view_layer.objects.active = a
        bpy.ops.object.join()
        bpy.ops.stitcher.detect_boundaries()
        reshape.prepare(a)
        g = flat.sheet(self.scene)["Half"]
        (other, mirrored), = reshape.matching(a, g, 0)
        self.assertEqual((other, mirrored), (1, True))
        outline = reshape.Outline(g, 0)
        k = int(np.argmax(outline.shape(0)[outline.points[0]][:, 0]))
        edit = reshape.Edit(a, g, outline, 0, outline.follow_points(0, {k}))
        edit.move((0.05, 0.0))
        step = g.local - edit.start
        self.assertAlmostEqual(step[g.owner == 0, 0].max(), 0.05, 4)
        self.assertAlmostEqual(step[g.owner == 1, 0].min(), -0.05, 3)

    # -- mirrored cloth --------------------------------------------------

    def half(self):
        """Half a tube: half a front and half a back, open in the middle of the body."""
        path = os.path.join(tempfile.mkdtemp(), "half.zprj")
        fake_md.write(path, fake_md.build_half)
        bpy.ops.stitcher.import_md("EXEC_DEFAULT", filepath=path)
        return bpy.context.active_object

    def now(self, obj):
        return flat.sheet(self.scene)[obj.name]

    def upright(self, obj, pattern, x):
        """(border, edge) of the long upright edge at the left (-1) or right (1)."""
        outline = reshape.Outline(self.now(obj), pattern, self.scene.stitcher)
        ends = [(k, outline.garment.local[outline.edge(0, k)]) for k in range(len(outline.points[0]))]
        return 0, max(ends, key=lambda e: np.ptp(e[1][:, 1]) + x * e[1][:, 0].mean())[0]

    def unfold(self, obj, pattern, x, **options):
        border, edge = self.upright(obj, pattern, x)
        return bpy.ops.stitcher.unfold(name=obj.name, pattern=pattern, border=border, edge=edge, **options)

    def alike(self, obj, pattern, within=2e-4):
        """Both halves of a linked pattern are mirror images."""
        g = self.now(obj)
        link, = (k for k in mirror.links_of(obj) if k.a == k.b == pattern)
        places = mirror.layout(g)[mirror._outer(g, pattern)]
        self.assertLess(mirror._apart(link(places), places).max(), within)

    def test_unfold(self):
        obj = self.half()
        count = len(obj.data.vertices)
        self.assertEqual(self.unfold(obj, 0, 1), {"FINISHED"})
        g = self.now(obj)
        np.testing.assert_allclose((g.high - g.low)[0], (0.3, 0.4), atol=1e-4)
        self.assertEqual(len(obj.data.vertices), count + count // 2 - 13)  # one piece, joined at the fold
        self.assertFalse(obj.data.validate())
        co = np.array([v.co for v in obj.data.vertices])
        self.assertAlmostEqual(co[:, 0].min(), -co[:, 0].max(), 4)  # worn on the other side
        flat_ = mirror.layout(g)
        world = mirror.world(obj, g)
        for a, b in ((0, 1), (1, 2)):  # and neither stretched nor turned inside out
            np.testing.assert_allclose(np.linalg.norm(world[g.tris[:, a]] - world[g.tris[:, b]], axis=1),
                                       np.linalg.norm(flat_[g.tris[:, a]] - flat_[g.tris[:, b]], axis=1), rtol=0.03)
        signs = reshape._signed(g.local[g.tris])
        self.assertTrue((signs > 0).all() or (signs < 0).all())
        out = np.array([p.normal.dot(p.center.xy.to_3d()) for p in obj.data.polygons])
        self.assertTrue((out > 0).all() or (out < 0).all())
        self.assertEqual(len(self.scene.sew_pairs), 1)  # half a back has no other side
        self.alike(obj, 0)
        # With the back unfolded too, its new side is sewn to that of the front
        self.assertEqual(self.unfold(obj, 1, -1), {"FINISHED"})
        self.assertEqual(len(self.scene.sew_pairs), 2)
        bpy.ops.stitcher.one_click_sew()
        self.assertTrue(all(p.is_sewn for p in self.scene.sew_pairs))
        self.assertEqual(len(detection.boundary_loops(obj)), 2)  # a tube: open above and below
        # and it still becomes quads
        bpy.ops.stitcher.retopo_native("EXEC_DEFAULT", edge_length=0.04)
        self.assertTrue(any("stitcher_source" in o for o in bpy.data.objects))

    def test_unfold_says_why_not(self):
        obj = self.half()
        with self.assertRaisesRegex(mirror.Refused, "sewn to another"):
            g = self.now(obj)
            mirror.unfold(bpy.context, obj, g, reshape.Outline(g, 0), *self.upright(obj, 0, -1))
        g = self.now(obj)
        outline = reshape.Outline(g, 0)
        border, edge = self.upright(obj, 0, 1)
        edit = reshape.Edit(obj, g, outline, border, outline.follow_curve(border, edge, 0.5), False)
        edit.move((0.03, 0))
        edit.keep(obj)
        with self.assertRaisesRegex(mirror.Refused, "bends by 3.0 cm"):
            mirror.fold_at(obj, self.now(obj), reshape.Outline(self.now(obj), 0), border, edge)
        count = len(obj.data.vertices)
        self.assertEqual(bpy.ops.stitcher.unfold(name=obj.name, pattern=0, border=border, edge=edge), {"CANCELLED"})
        self.assertEqual(len(obj.data.vertices), count)

    def test_linked_halves_change_together(self):
        obj = self.half()
        self.unfold(obj, 0, 1)
        g = self.now(obj)
        self.edit(obj, g, 0, [(0.15, -0.2)], (0.04, -0.05))
        self.alike(obj, 0)
        np.testing.assert_allclose((g.high - g.low)[0], (0.38, 0.45), atol=1e-3)
        # A point on the mirror line follows the hand along it, once, and not across
        outline = reshape.Outline(g, 0)
        g, place = reshape.add_point(self.scene, obj, g, outline, outline.nearest((0.0, -9.0))[0], False)
        outline = reshape.Outline(g, 0)
        was = g.local[place].copy()
        edit = reshape.Edit(obj, g, outline, 0, outline.follow_points(0, {outline.find(place)[1]}), False)
        edit.move((0.03, -0.02))
        np.testing.assert_allclose(g.local[place] - was, (0, -0.02), atol=1e-4)
        edit.keep(obj)
        self.alike(obj, 0)
        # A point added on one side comes on the other as well, and goes there too
        outline = reshape.Outline(g, 0)
        count = len(outline.points[0])
        spot, _far = outline.nearest((0.2, 0.03))
        g, _place = reshape.add_point(self.scene, obj, g, outline, spot, False)
        outline = reshape.Outline(g, 0)
        self.assertEqual(len(outline.points[0]), count + 2)
        i, k = outline.find(_place)
        reshape.remove_point(self.scene, obj, g, outline, i, k, False)
        self.assertEqual(len(reshape.Outline(self.now(obj), 0).points[0]), count)
        flat.selected.add((obj.name, 0))
        bpy.ops.stitcher.unlink_patterns()
        self.assertEqual(mirror.links_of(obj), [])

    def test_symmetrize_halves(self):
        obj, g = self.shirt()
        for step, keep in (((0.05, -0.03), (-1, 0)), ((0.02, 0.04), (1, 0))):
            shape = g.local[reshape.Outline(g, 0).runs[0]]
            low = shape[np.lexsort((shape[:, 0], np.round(shape[:, 1], 2)))]
            self.edit(obj, g, 0, [tuple(low[-1])], step)  # one shoulder is off now
            before = mirror.layout(g)[g.owner == 0]
            place = g.centre[0] + np.array(keep) * 0.05
            self.assertEqual(bpy.ops.stitcher.symmetrize(name=obj.name, pattern=0, place=place), {"FINISHED"})
            g = self.now(obj)
            self.alike(obj, 0)
            after = mirror.layout(g)[g.owner == 0]
            side = (after - g.centre[0])[:, 0] * keep[0] > 0.02
            np.testing.assert_allclose(after[side], before[side], atol=6e-3)  # that half stayed
            bpy.ops.stitcher.symmetrize(name=obj.name, pattern=0, place=place)
            np.testing.assert_allclose(mirror.layout(self.now(obj))[g.owner == 0], after, atol=1e-3)
            mirror.unlink(obj, [0])
        self.assertEqual(len(self.scene.sew_pairs), 3)

    def test_symmetrize_makes_the_other_piece(self):
        obj = self.half()
        self.unfold(obj, 0, 1)
        bpy.ops.stitcher.symmetrize(name=obj.name, pattern=1)
        g = self.now(obj)
        self.assertEqual(g.count, 3)
        self.assertEqual(g.names[2], "Back (Mirrored)")
        self.assertFalse(((g.low[2] < g.high[:2]) & (g.high[2] > g.low[:2])).all(1).any())  # beside the others
        x = mirror.world(obj, g)[g.owner == 2, 0]
        self.assertLess(x.max(), 1e-4)
        self.assertEqual(len(self.scene.sew_pairs), 2)  # sewn to the other side of the front
        self.assertFalse(obj.data.validate())
        # Linked: changing the copy changes the first one
        low = (g.high - g.low)[2]
        self.edit(obj, g, 2, [(-0.075, -0.2), (0.075, -0.2)], (0, -0.1))
        np.testing.assert_allclose((g.high - g.low)[1:], [low + (0, 0.1)] * 2, atol=1e-3)
        # Again: nothing new is made
        bpy.ops.stitcher.symmetrize(name=obj.name, pattern=1)
        self.assertEqual(self.now(obj).count, 3)

    def test_symmetrize_matches_a_pair(self):
        obj = self.half()
        bpy.ops.stitcher.symmetrize(name=obj.name, pattern=0)
        mirror.store(obj, [])
        g = self.now(obj)
        self.edit(obj, g, 2, [(-0.075, 0.2)], (-0.005, 0.015))
        bpy.ops.stitcher.symmetrize(name=obj.name, pattern=0)  # the left one becomes like this one
        g = self.now(obj)
        self.assertEqual(g.count, 3)
        np.testing.assert_allclose((g.high - g.low)[2], (g.high - g.low)[0], atol=1e-3)
        self.assertEqual([(k.a, k.b) for k in mirror.links_of(obj)], [(0, 2)])

    def test_folding_over_is_stopped(self):
        obj, g = self.shirt()
        outline = reshape.Outline(g, 0)
        k = self.corner(outline, 0.15, 0.2)
        edit = reshape.Edit(obj, g, outline, 0, outline.follow_points(0, {k}), False)
        self.assertTrue(edit.move((-0.05, 0)))
        good = g.local.copy()
        self.assertFalse(edit.move((-0.6, -0.6)))
        np.testing.assert_array_equal(g.local, good)
        edit.undo()
        np.testing.assert_array_equal(g.local, edit.start)

    def test_points_close_together_move_as_one(self):
        obj, g = self.shirt()
        outline = reshape.Outline(g, 0)
        self.assertEqual(outline.together(0, {0}, 0.01), {0})
        outline.points[0] = np.unique(np.append(outline.points[0], outline.points[0][0] + 1))
        self.assertEqual(outline.together(0, {0}, 0.05), {0, 1})
        self.assertEqual(outline.together(0, {1}, 0.05), {0, 1})

    def test_bending_an_edge(self):
        obj, g = self.shirt()
        outline = reshape.Outline(g, 0)
        for share in (0.3, 0.5, 0.8):
            value = outline.follow_curve(0, 0, share)
            self.assertAlmostEqual(value.max(), 1.0, 1)
            self.assertAlmostEqual(np.abs(value[outline.points[0]]).max(), 0, 6)

    def test_turned_piece_stays_where_it_is(self):
        obj, g = self.shirt()
        g.places[0] = (0.1, 0.2, 0.7)
        g.write_places(obj)
        outline = reshape.Outline(g, 0)
        far = outline.runs[0][outline.points[0][self.corner(outline, -0.15, 0.2)]]
        before = g.on_sheet(np.array([far]))
        self.edit(obj, g, 0, [(0.15, -0.2)], (0.1, -0.1))
        np.testing.assert_allclose(g.on_sheet(np.array([far])), before, atol=1e-6)
        flat.forget()  # and after an undo, read again
        g = flat.sheet(self.scene)[obj.name]
        np.testing.assert_allclose(g.on_sheet(np.array([far])), before, atol=1e-4)

    def test_cloth_takes_on_the_new_length(self):
        """A pinned sheet, cut 20 cm longer, then 10 cm shorter than at first."""
        self.settings(distance=30)
        obj = grid("Sheet", 24, 24, size=(0.6, 0.6))
        for v in obj.data.vertices:
            v.co = (v.co.x, 0, v.co.y + 1.0)
        top = [v.index for v in obj.data.vertices if v.co.z > 1.599]
        self.pin(obj, top)
        select(obj)
        bpy.ops.stitcher.fabric_preset(preset="Cotton")
        bpy.ops.stitcher.detect_boundaries()
        self.assertAlmostEqual(np.ptp(self.simulate(obj, 40)[:, 2]), 0.6, delta=0.02)
        reshape.prepare(obj)
        for step, length in ((-0.2, 0.8), (0.3, 0.5)):
            g = flat.sheet(self.scene)["Sheet"]
            half = (g.high[0] - g.low[0]) / 2
            self.edit(obj, g, 0, [(-half[0], -half[1]), (half[0], -half[1])], (0, step))
            self.assertIsNotNone(reshape.get_worn(obj))
            before = np.ptp(co(obj)[:, 2])
            part = np.ptp(self.simulate(obj, 15)[:, 2])  # stopped halfway: the rest follows later
            self.assertTrue(min(before, length) < part < max(before, length))
            self.assertIsNotNone(reshape.get_worn(obj))
            self.assertAlmostEqual(np.ptp(self.simulate(obj, 90)[:, 2]), length, delta=0.025)
            self.assertIsNone(reshape.get_worn(obj))

    def test_taking_back_while_simulating(self):
        obj, g = self.shirt()
        before = reshape.layout(g)
        self.edit(obj, g, 0, [(0.15, 0.2)], (0.05, 0.08))
        self.assertEqual(reshape.take_back(self.scene), obj.name)
        np.testing.assert_allclose(reshape.layout(flat.FlatGarment(obj)), before, atol=1e-4)
        self.assertIsNone(reshape.take_back(self.scene))


class Drawing(Case):
    """Patterns drawn from nothing, put on the body and sewn."""

    def setUp(self):
        super().setUp()
        self.scene.stitcher_body = None

    def half(self, x=0.0):
        n, at = draft.Node, lambda *p: np.array(p, float)
        return [n(at(x, 0)), n(at(x + 0.26, 0)), n(at(x + 0.24, 0.36)), n(at(x + 0.19, 0.42), at(0, -0.03), at(0, 0.05)),
                n(at(x + 0.18, 0.56)), n(at(x + 0.09, 0.60)), n(at(x, 0.50), at(0.06, 0), at(-0.06, 0))]

    def top(self):
        obj = draft.new_garment(bpy.context)
        draft.add_pattern(bpy.context, obj, draft.whole(self.half(), 0.0), 0.012, "Front", 0.0)
        return obj

    def sheet(self, obj):
        self.assertFalse(obj.data.validate())
        return flat.sheet(self.scene)[obj.name]

    def place(self, obj, pattern, start, way):
        placing = arrange.Placing(self.scene, obj, self.sheet(obj), pattern)
        hit, normal, _face, _far = placing.body.tree.ray_cast(start, way)
        placing.at(hit, normal)
        placing.keep(bpy.context)
        return placing

    def test_half_becomes_a_linked_whole(self):
        obj = self.top()
        g = self.sheet(obj)
        np.testing.assert_allclose(g.high[0] - g.low[0], (0.52, 0.60), atol=1e-6)
        link, = mirror.links_of(obj)
        places = mirror.layout(g)
        np.testing.assert_allclose(link(places)[:, 0], -places[:, 0], atol=1e-9)
        line = reshape.Outline(g, 0, self.scene.stitcher)
        self.assertEqual(len(line.points[0]), 11)
        # A sewing goes on round a curve: eight edges, not one for every point
        self.assertEqual(len(self.scene.stitcher.seam_segments), 8)
        self.assertGreater(min(p.normal.y * -1 for p in obj.data.polygons), 0.99)  # the right side out

    def test_what_cannot_be_drawn_says_why(self):
        obj = self.top()
        n = [draft.Node(np.array(p, float)) for p in ((1, 0), (2, 1), (2, 0), (1, 1))]
        with self.assertRaisesRegex(mirror.Refused, "crosses itself"):
            draft.add_pattern(bpy.context, obj, n, 0.02)
        g = self.sheet(obj)
        spot, _far = reshape.Outline(g, 0).nearest(np.array([0.1, -0.3]))
        with self.assertRaises(mirror.Refused):
            draft.cut_dart(bpy.context, obj, g, 0, spot, 0.9, g.centre[0])
        self.assertEqual(self.sheet(obj).used.sum(), 1)

    def test_hole_dart_and_fineness(self):
        obj = self.top()
        g = self.sheet(obj)
        area = flat_area(g, 0)
        c = g.centre[0]
        draft.cut_hole(bpy.context, obj, g, 0, draft.rectangle(c + (-0.05, 0), c + (0.05, 0.04)))
        g = self.sheet(obj)
        self.assertAlmostEqual(flat_area(g, 0), area - 0.004, 5)
        self.assertEqual(len(reshape.Outline(g, 0).runs), 2)
        spot, _far = reshape.Outline(g, 0).nearest(np.array([0.1, -0.3]))
        draft.cut_dart(bpy.context, obj, g, 0, spot, 0.03, c + (0.1, -0.2))
        g = self.sheet(obj)
        self.assertAlmostEqual(flat_area(g, 0), area - 0.004 - 0.03 * 0.1 / 2, 4)
        self.assertEqual(len(self.scene.sew_pairs), 1)
        low, high, many = g.low[0].copy(), g.high[0].copy(), len(obj.data.vertices)
        draft.set_fineness(bpy.context, obj, g, 0, 0.02)
        g = self.sheet(obj)
        self.assertLess(len(obj.data.vertices), 0.7 * many)
        np.testing.assert_allclose((g.low[0], g.high[0]), (low, high), atol=1e-6)
        self.assertEqual(len(self.scene.sew_pairs), 1)

    def test_duplicate_and_delete(self):
        obj = self.top()
        flat.selected.clear()
        flat.selected.add((obj.name, 0))
        self.assertEqual(bpy.ops.stitcher.duplicate_pattern(linked=True), {"FINISHED"})
        self.assertEqual(flat.selected, {(obj.name, 1)})
        g = self.sheet(obj)
        self.assertEqual(g.names, ["Front", "Front Copy"])
        self.assertEqual({(k.a, k.b) for k in mirror.links_of(obj)}, {(0, 0), (1, 1), (0, 1)})
        self.assertGreater(g.on_sheet(np.nonzero(g.owner == 1)[0])[:, 0].min(),
                           g.on_sheet(np.nonzero(g.owner == 0)[0])[:, 0].max())
        self.assertEqual(bpy.ops.stitcher.delete_pattern(), {"FINISHED"})
        self.assertEqual(self.sheet(obj).used.sum(), 1)
        self.assertFalse(flat.selected)
        self.assertEqual({(k.a, k.b) for k in mirror.links_of(obj)}, {(0, 0)})
        name = obj.name
        flat.selected.add((name, 0))
        bpy.ops.stitcher.delete_pattern()
        self.assertNotIn(name, bpy.data.objects)

    def test_from_nothing_to_a_worn_top(self):
        bpy.ops.stitcher.add_mannequin(figure="WOMAN")
        obj = self.top()
        back = [draft.Node(n.at + (0.6, 0), n.before, n.after) for n in self.half()]
        draft.add_pattern(bpy.context, obj, draft.whole(back, 0.6), 0.012, "Back", 0.6)
        front = self.place(obj, 0, (0.01, -2, 1.12), (0, 1, 0))
        behind = self.place(obj, 1, (-0.02, 2, 1.16), (0, -1, 0))
        self.assertEqual(front.wrap.place, "Body, front, over the shoulders")
        self.assertEqual(behind.wrap.place, "Body, back, level with Front")
        points, g = mirror.world(obj, self.sheet(obj)), self.sheet(obj)
        edges = g.tris[:, :2]
        worn = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        flats = np.linalg.norm(g.local[edges[:, 0]] - g.local[edges[:, 1]], axis=1)
        self.assertLess(np.abs(worn / flats - 1).max(), 0.02)  # wrapped, not stretched
        select(obj)
        self.assertEqual(bpy.ops.stitcher.auto_sew(), {"FINISHED"})
        self.assertEqual(len(self.scene.sew_pairs), 4)  # two sides, two shoulders; no hem
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=40), {"FINISHED"})
        self.assertGreater(co(obj)[:, 2].max(), 1.40)  # it hangs from the shoulders
        self.assertGreater(co(obj)[:, 2].min(), 0.75)
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})

    def line(self, *points):
        return cut.Path.of([draft.Node(np.array(p, float)) for p in points])

    def test_cut_keeps_the_sewing(self):
        obj = self.top()
        back = [draft.Node(n.at + (0.6, 0), n.before, n.after) for n in self.half()]
        draft.add_pattern(bpy.context, obj, draft.whole(back, 0.6), 0.012, "Back", 0.6)
        g = self.sheet(obj)
        outlines = [reshape.Outline(g, p, self.scene.stitcher) for p in (0, 1)]
        uids, ids = identity.read_uids(obj), []
        for p, line in enumerate(outlines):  # the right side of both
            k = next(k for k in range(len(line.points[0])) if line.length(0, k) > 0.3
                     and g.local[line.edge(0, k)][:, 0].min() > 0.1)
            ids.append(properties.add_segment(self.scene.stitcher, obj, g.place_of[line.edge(0, k)].tolist(), uids).segment_id)
        stitching.create_pair(self.scene, ids[:1], ids[1:], flips=[[False], [False]])
        detection.rebuild_segments(self.scene)
        before = self.sheet(obj)
        c, area = before.centre[0], flat_area(before, 0)
        where = before.on_sheet(np.nonzero(before.owner == 0)[0])
        parts = cut.cut(bpy.context, obj, {0: self.line(c + (-0.5, 0), c + (0.5, 0))})
        self.assertEqual(len(parts), 2)
        g = self.sheet(obj)
        self.assertAlmostEqual(sum(flat_area(g, p) for p in parts), area, 7)
        self.assertEqual({(k.a, k.b) for k in mirror.links_of(obj)}, {(p, p) for p in (1, *parts)})
        seam, new = self.scene.sew_pairs
        self.assertEqual((len(seam.group_a), len(seam.group_b)), (2, 1))  # over both pieces now

        def long(group):
            return sum(properties.resolve_segment_ref(self.scene.stitcher, r.segment_id).total_length for r in group)

        self.assertAlmostEqual(long(seam.group_a), long(seam.group_b), 3)
        self.assertAlmostEqual(long(new.group_a), long(new.group_b), 5)
        now = g.on_sheet(np.nonzero(np.isin(g.owner, parts))[0])
        np.testing.assert_allclose((now.min(0), now.max(0)), (where.min(0), where.max(0)), atol=0.007)
        select(obj)
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})
        self.assertTrue(all(p.is_sewn for p in self.scene.sew_pairs))

    def test_cut_on_one_half_is_cut_on_the_other(self):
        obj = self.top()
        c = self.sheet(obj).centre[0]
        parts = cut.cut(bpy.context, obj, {0: self.line(c + (0.1, -0.4), c + (0.12, 0), c + (0.14, 0.4))}, sew=False)
        self.assertEqual(len(parts), 3)
        self.assertEqual(len(self.scene.sew_pairs), 0)
        links = {frozenset((k.a, k.b)) for k in mirror.links_of(obj)}
        self.assertEqual(links, {frozenset(parts[:1]), frozenset(parts[1:])})

    def test_cuts_that_make_no_sense(self):
        obj = self.top()
        c = self.sheet(obj).centre[0]
        for points in (((-0.5, 0), (0, 0)), ((1, 0), (2, 0)), ((-0.1, 0), (0.1, 0.05))):
            with self.assertRaises(mirror.Refused):
                cut.cut(bpy.context, obj, {0: self.line(*(c + p for p in points))})
        self.assertEqual(self.sheet(obj).used.sum(), 1)

    def test_big_corner_goes(self):
        obj = self.top()
        g = self.sheet(obj)
        line = reshape.Outline(g, 0, self.scene.stitcher)
        k = int(np.argmin([np.linalg.norm(g.local[line.runs[0][q]] - (0.26, -0.3)) for q in line.points[0]]))
        self.assertEqual(cut.straighten(bpy.context, obj, g, line, 0, k), "GONE")
        now = self.sheet(obj)
        self.assertLess(flat_area(now, 0), 0.7 * flat_area(g, 0))
        self.assertEqual(len(reshape.Outline(now, 0, self.scene.stitcher).points[0]), 9)  # both halves
        x = mirror.layout(now)[reshape.Outline(now, 0).runs[0]]
        self.assertLess(reshape._off(mirror.links_of(obj)[0](x), x), 1e-4)

    def test_cloth_reaches_almost_straight_outlines(self):
        x = np.linspace(0, 1, 120)
        bow = 1e-7 * np.sin(x * 90)
        ring = np.concatenate([np.column_stack([x, bow]), np.column_stack([x, 0.5 + bow])[::-1]])
        points, tris = draft.fill([ring], 0.01)
        p = points[tris]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        size = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        self.assertAlmostEqual(size.sum() / 2, draft.area(ring), 9)
        self.assertGreater(size.min(), 1e-6)  # no slivers

    def test_parts_of_the_body(self):
        bpy.ops.stitcher.add_mannequin(figure="WOMAN")
        body = arrange.body_of(self.scene)
        for x, z, name in ((0, 1.6, "Head"), (0, 1.3, "Body"), (0.1, 1.38, "Body"), (0.35, 1.18, "Left Arm"),
                           (-0.45, 1.05, "Right Arm"), (0.1, 0.45, "Left Leg"), (-0.1, 0.75, "Right Leg")):
            for way in (1, -1):
                hit, normal, _face, _far = body.tree.ray_cast((x, -2 * way, z), (0, way, 0))
                tube = body.tube(np.array(hit), np.array(normal), 0.2)
                self.assertEqual(tube.name, name, (x, z, way))
        hit, normal, _face, _far = body.tree.ray_cast((0.1, -2, 0.75), (0, 1, 0))
        self.assertEqual(body.tube(np.array(hit), np.array(normal), 0.2, True).name, "Body")


def flat_area(g, pattern):
    a, b, c = (g.local[g.tris[g.tri_owner == pattern][:, k]] for k in range(3))
    return float(np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() / 2)


class PatternSheet(Case):
    """The 2D window's idea of where things are."""

    def setUp(self):
        super().setUp()
        path = fake_md.write_shirt(os.path.join(tempfile.mkdtemp(), "shirt.zprj"))
        flat.forget()
        bpy.ops.stitcher.import_md("EXEC_DEFAULT", filepath=path)
        self.obj = bpy.context.view_layer.objects.active

    def garment(self):
        return flat.sheet(self.scene)[self.obj.name]

    def length(self, points, unit):
        return float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum() * unit)

    def check_lengths(self):
        g = self.garment()
        for seg in self.props.seam_segments:
            line = g.line([v.vertex_index for v in seg.vertices])
            if np.isfinite(line).all() and seg.total_length > 0.05:
                self.assertAlmostEqual(self.length(line, g.unit), seg.total_length, delta=0.01 * seg.total_length + 0.002)

    def test_everything_fits_on_the_sheet_at_true_size(self):
        g = self.garment()
        self.assertEqual(g.names, ["Front", "Back", "Patch"])
        spots = g.on_sheet(np.arange(len(g.owner)))
        self.assertGreaterEqual(spots.min(), -1e-6)
        self.assertLessEqual(spots.max(), 1 + 1e-6)
        self.check_lengths()

    def test_joined_seams_keep_a_place_on_each_pattern(self):
        whole = self.garment().outline_edges().shape[0]
        bpy.ops.stitcher.one_click_sew()
        g = self.garment()
        self.assertIsNotNone(g.places_first)
        # The patch's corner triangle now is the front's own, which opens three edges
        self.assertLessEqual(abs(g.outline_edges().shape[0] - whole), 3)
        pairs = [p for p in self.scene.sew_pairs if p.is_sewn]
        self.assertEqual(len(pairs), 3)
        for pair in pairs:
            seg = properties.resolve_segment_ref(self.props, pair.group_a[0].segment_id)
            runs = g.runs([v.vertex_index for v in seg.vertices])
            self.assertEqual(len({int(g.owner[r[0]]) for r in runs}), 2)
        shared = np.bincount(g.place_of)
        self.assertEqual((shared == 3).sum() + (shared == 2).sum(), 36)

    def test_moving_and_turning_only_changes_the_sheet(self):
        g = self.garment()
        uv = np.empty(len(self.obj.data.loops) * 2, np.float32)
        self.obj.data.uv_layers["UVMap"].data.foreach_get("uv", uv)
        corner = g.tris[np.nonzero(g.tri_owner == 2)[0][0]]
        middle = g.on_sheet(corner).mean(0)
        self.assertEqual(g.at(middle), 2)
        g.places[2] = (5.0, 0.0, 1.0)
        g.write_places(self.obj)
        flat.forget()
        g = self.garment()
        self.assertNotEqual(g.at(middle), 2)
        self.assertEqual(g.at(g.on_sheet(corner).mean(0)), 2)
        self.check_lengths()
        after = np.empty_like(uv)
        self.obj.data.uv_layers["UVMap"].data.foreach_get("uv", after)
        self.assertTrue((uv == after).all())

    def test_picking_on_the_sheet(self):
        class Region:
            width = height = 1000

            class view2d:
                region_to_view = staticmethod(lambda x, y: (x / 1000, y / 1000))

        g = self.garment()
        picker = picking.Picker(self.scene)
        windows, flat.windows = flat.windows, lambda: [None]
        try:
            for seg in self.props.seam_segments:
                if seg.total_length < 0.1 or seg.loop_id < 0:
                    continue
                line = g.line([v.vertex_index for v in seg.vertices])
                spot = line[len(line) // 2, :2] * 1000
                view = picking.View(Region, flat.FlatView(Region), tuple(spot))
                self.assertTrue(view.flat)
                found, share = picker.segment_at(view)
                hit = properties.resolve_segment_ref(self.props, found)
                near = g.line([v.vertex_index for v in hit.vertices])[:, :2] * 1000
                self.assertLess(np.linalg.norm(near - spot, axis=1).min(), 1.0)
                o, position = picker.place(view)
                placed = o.spot(position)
                self.assertLess(np.linalg.norm(placed.flat[:2] * 1000 - spot), 1.0)
                self.assertLess(picking.pixels_from(view, placed), 1.0)
        finally:
            flat.windows = windows

    def test_any_mesh_with_uvs(self):
        bpy.data.objects.remove(self.obj)
        properties.clear_all(self.scene)
        obj = grid("Sheet", 4, 4, size=(0.5, 0.5))
        for loop in obj.data.uv_layers[0].data:
            loop.uv *= 0.1
        self.assertFalse(flat.is_garment(obj))
        select(obj)
        bpy.ops.stitcher.detect_boundaries()
        g = flat.sheet(self.scene)["Sheet"]
        self.assertAlmostEqual(float((g.high - g.low)[0][0]), 0.5, 3)


class GameReady(Case):
    """From an MD file to a finished asset."""

    def setUp(self):
        super().setUp()
        self.folder = tempfile.mkdtemp()
        self.path = fake_md.write_shirt(os.path.join(self.folder, "shirt.zprj"))
        self.scene.stitcher_bake_dir = os.path.join(self.folder, "maps")

    def imported(self):
        bpy.ops.stitcher.import_md("EXEC_DEFAULT", filepath=self.path)
        return bpy.context.view_layer.objects.active

    def retopo(self, obj):
        select(obj)
        self.assertEqual(bpy.ops.stitcher.retopo_native(quality="CUSTOM", edge_length=0.12), {"FINISHED"})
        return bpy.data.objects["shirt_Retopo"]

    def check_quads(self, quads):
        patterns = {a.value for a in quads.data.attributes["md_pattern"].data}
        self.assertEqual(patterns, {0, 1, 2})
        counts = edge_face_counts(quads)
        self.assertEqual((counts > 2).sum(), 0)
        # Open edges: the tube's two rims and the patch, never the side seams
        rims = [e for e, c in zip(quads.data.edges, counts) if c == 1]
        faces = [p for p in quads.data.polygons if quads.data.attributes["md_pattern"].data[p.index].value < 2]
        tube = {v for p in faces for v in p.vertices}
        heights = [quads.data.vertices[v].co.z for v in tube]
        for e in rims:
            if set(e.vertices) <= tube:
                z = quads.data.vertices[e.vertices[0]].co.z
                self.assertTrue(min(abs(z - min(heights)), abs(z - max(heights))) < 1e-4)

    def test_retopo_joins_the_seams(self):
        self.check_quads(self.retopo(self.imported()))

    def test_retopo_is_the_same_after_sewing(self):
        before = len(self.retopo(self.imported()).data.polygons)
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        properties.clear_all(self.scene)
        obj = self.imported()
        bpy.ops.stitcher.one_click_sew()
        quads = self.retopo(obj)
        self.check_quads(quads)
        self.assertEqual(len(quads.data.polygons), before)

    def test_button_sits_on_the_cloth(self):
        obj = self.imported()
        button, = [o for o in obj.children if "stitcher_finding" in o]
        self.assertAlmostEqual(button["stitcher_finding_d_mm"], 20.0, 1)
        ok, near, normal, _i = obj.closest_point_on_mesh(button.matrix_world.translation)
        self.assertLess((near - button.matrix_world.translation).length, 0.002)
        up = button.matrix_world.to_3x3().col[2].normalized()
        self.assertGreater(up.dot(button.matrix_world.translation * Vector((1, 1, 0))), 0)

    def test_patterns_face_the_same_way(self):
        obj = self.imported()
        for poly in obj.data.polygons:
            out = poly.center.copy()
            out.z = 0
            self.assertGreater(poly.normal.dot(out), 0)

    def finished(self, edge="HEM"):
        from stitcher.operators import add_finish

        quads = self.retopo(self.imported())
        select(quads)
        self.assertEqual(bpy.ops.stitcher.add_finish(), {"FINISHED"})
        quads.stitcher_finish.thickness = 2
        quads.stitcher_finish.edge = edge
        return add_finish, quads, quads.stitcher_finish

    def shown(self, obj):
        """The mesh the modifier makes."""
        bpy.context.view_layer.update()
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        where = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", where)
        return mesh, where.reshape(-1, 3)

    def test_finish_closes_the_garment(self):
        add_finish, quads, settings = self.finished("RAW")
        self.assertEqual(len(settings.openings), 6)  # the tube's rims and the patch's four sides
        for edge in ("RAW", "SOFT"):
            settings.edge = edge
            mesh, _where = self.shown(quads)
            uses = {}
            for p in mesh.polygons:
                for key in p.edge_keys:
                    uses[key] = uses.get(key, 0) + 1
            self.assertEqual(set(uses.values()), {2})
        self.assertEqual(len(quads.data.polygons) * 2, sum(
            a.value < 2 for a in mesh.attributes["stitcher_part"].data))

    def test_finish_has_its_thickness_and_hem(self):
        add_finish, quads, settings = self.finished("HEM")
        settings.openings[0].width = 30
        thin, done = add_finish.work_out(quads)
        where = add_finish.finish.place(done, thin.co, thin.normal)
        count = len(thin.co)
        away = np.linalg.norm(where[:count] - where[count:2 * count], axis=1)
        self.assertAlmostEqual(float(away.min()), 0.002, 4)  # more at creases, to be even
        # the first opening goes round the tube: its hem is 3 cm up from the rim
        run = add_finish.finish.openings(thin)[0][0]
        rim = thin.co[thin.corner[run]][:, 2].mean()
        ids = {id_ for f, part in zip(done.faces, done.part) if part == 2 for id_ in f}
        heights = np.abs(where[sorted(ids)][:, 2] - rim)
        self.assertAlmostEqual(float(heights[heights < 0.1].max()), 0.03, delta=0.003)

    def test_finish_follows_the_garment(self):
        """The modifier puts every point where our own sum does, in any shape."""
        add_finish, quads, settings = self.finished("BOUND")
        quads.shape_key_add(name="Basis")
        key = quads.shape_key_add(name="Bent")
        for v in key.data:
            v.co.x += 2 * v.co.z ** 2
        key.value = 1
        mesh, shown = self.shown(quads)
        thin, done = add_finish.work_out(quads)
        bent = np.array([v.co for v in key.data])
        normal = bpy.data.meshes.new("bent")
        normal.from_pydata(bent.tolist(), [], [list(p.vertices) for p in quads.data.polygons])
        want = add_finish.finish.place(done, bent, np.array([v.normal for v in normal.vertices]))
        self.assertLess(np.abs(shown - want).max(), 1e-5)
        self.assertGreater(np.abs(shown - add_finish.finish.place(done, thin.co, thin.normal)).max(), 0.01)

    def test_finish_uvs_do_not_overlap(self):
        add_finish, quads, settings = self.finished("HEM")
        self.assertTrue(add_finish.needs_layout(quads))
        self.assertEqual(bpy.ops.stitcher.fit_finish_uvs(), {"FINISHED"})
        self.assertFalse(add_finish.needs_layout(quads))
        mesh, _where = self.shown(quads)
        uv = np.empty(len(mesh.loops) * 2, np.float32)
        mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        self.assertGreaterEqual(uv.min(), 0)
        self.assertLessEqual(uv.max(), 1)
        size = 512
        hits = np.zeros((size, size), int)
        area = {}
        for p in mesh.polygons:
            q = uv[list(p.loop_indices)] * size
            part = mesh.attributes["stitcher_part"].data[p.index].value
            area[part] = area.get(part, 0) + abs(sum(
                q[i][0] * q[i - 1][1] - q[i - 1][0] * q[i][1] for i in range(len(q)))) / 2
            for y in range(int(q[:, 1].min()), int(q[:, 1].max()) + 1):
                for x in range(int(q[:, 0].min()), int(q[:, 0].max()) + 1):
                    at = np.array((x + 0.5, y + 0.5))
                    side = [(q[i] - q[i - 1])[0] * (at - q[i - 1])[1] - (q[i] - q[i - 1])[1] * (at - q[i - 1])[0]
                            for i in range(len(q))]
                    hits[y, x] += min(side) > 1e-3 or max(side) < -1e-3
        self.assertLessEqual((hits > 1).sum(), 2)
        self.assertAlmostEqual(area[1] / area[0], 0.25, 2)  # the inside at half the size

    def lapel(self):
        """A sheet hanging with its top folded over the front: 30 cm wide, the fold 10 cm deep."""
        from stitcher import finish

        line = [(0.0, z) for z in np.arange(0, 0.51, 0.025)]
        line += [(-0.01 * np.sin(a), 0.5 + 0.01 * (1 - np.cos(a))) for a in (0.8, 1.6, 2.4)]
        line += [(-0.02, z) for z in np.arange(0.5, 0.39, -0.025)]
        line = np.array(line)
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        co, uv, faces = [], [], []
        for i, ((y, z), v) in enumerate(zip(line, far)):
            for k in range(13):
                co.append((k * 0.025, y, z))
                uv.append((k * 0.025, v))
                if i and k:
                    n = len(co) - 1
                    faces.append((n - 14, n - 13, n, n - 1))
        me = bpy.data.meshes.new("Lapel")
        me.from_pydata([tuple(map(float, c)) for c in co], [], faces)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(uv)[np.array(faces).reshape(-1)].reshape(-1))
        me.attributes.new("md_pattern", "INT", "FACE")
        obj = bpy.data.objects.new("Lapel", me)
        self.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        select(obj)
        return finish, obj

    def test_hem_changes_sides_on_a_lapel(self):
        """The front of the sheet is its right side. Folded over the front, one sees the
        wrong side, so there the hem goes to the other one."""
        from stitcher.operators import add_finish

        finish, obj = self.lapel()
        for turned in (False, True):  # it is about sides, not about the direction of a normal
            if turned:
                break
            thin = add_finish.read(obj)
            back = finish.folded_back(thin)
            middle = np.array([p.center for p in obj.data.polygons])
            self.assertTrue(back[middle[:, 1] < -0.015].all())
            self.assertFalse(back[(middle[:, 1] > -0.005) & (middle[:, 2] < 0.4)].any())
        bpy.ops.stitcher.add_finish()
        settings = obj.stitcher_finish
        settings.thickness, settings.edge = 2, "HEM"
        kind, _width = add_finish._styles(obj, thin)
        at = thin.co[thin.corner]
        top = thin.free & (at[:, 1] < -0.015) & (thin.co[thin.corner[thin.next]][:, 1] < -0.015)
        low = thin.free & (at[:, 2] < 0.3) & (at[:, 1] > -0.001)
        self.assertEqual(set(kind[top]), {-finish.HEM})
        self.assertEqual(set(kind[low]), {finish.HEM})
        # The hem of the folded part lies between it and the front, out of sight
        thin, done = add_finish.work_out(obj)
        where = finish.place(done, thin.co, thin.normal)
        hem = sorted({i for f, part in zip(done.faces, done.part) if part == finish.EDGE for i in f})
        near = [i for i in hem if where[i][2] < 0.42 and where[i][1] < -0.005 and 0.05 < where[i][0] < 0.25]
        self.assertGreater(len(near), 10)
        self.assertGreater(min(where[i][1] for i in near), -0.0225)
        self.assertAlmostEqual(max(where[i][1] for i in near), -0.02 + 0.003, 3)
        for opening in settings.openings:
            opening.side = "INSIDE"
        kind, _width = add_finish._styles(obj, thin)
        self.assertEqual(set(kind[top]), {finish.HEM})

    def sewn_on_turned(self):
        """The same sheet, its folded part a pattern of its own that is sewn on turned over:
        its right side is what one sees, as on a real lapel."""
        from stitcher import sides

        finish, obj = self.lapel()
        me = obj.data
        back = np.array([p.center.y < -0.0095 for p in me.polygons])
        me.attributes["md_pattern"].data.foreach_set("value", back.astype(np.int32))
        sides._reverse(obj, [1])
        return finish, sides, obj, back

    def test_wrong_side_is_noticed(self):
        """Folded over the front, a lapel shows its wrong side. Turned over it is right."""
        finish, sides, obj, _back = self.sewn_on_turned()
        self.assertEqual(sides.check(obj), [])
        sides._reverse(obj, [1])
        self.assertEqual(sides.check(obj), [1])
        self.assertEqual(sides.known(obj), [1])
        self.assertEqual(bpy.ops.stitcher.flip_patterns(which="WRONG"), {"FINISHED"})
        self.assertEqual(sides.known(obj), [])
        self.assertEqual(bpy.ops.stitcher.flip_patterns(which="WRONG"), {"CANCELLED"})
        flat.selected.clear()
        self.assertEqual(bpy.ops.stitcher.flip_patterns(), {"CANCELLED"})

    def test_finish_across_turned_seam(self):
        """Right side of one pattern sewn to the wrong side of another: the cloth is just as
        thick there, closed, and what one sees has the full texture."""
        from stitcher.operators import add_finish

        finish, sides, obj, back = self.sewn_on_turned()
        turned = sides.disagreeing(obj.data)
        self.assertEqual(turned.sum(), 12)
        self.assertTrue(all(obj.data.edges[i].use_edge_sharp for i in np.nonzero(turned)[0]))
        before = [tuple(p.vertices) for p in obj.data.polygons]
        for inside in ("FULL", "BAND", "NONE"):
            for edge in ("RAW", "SOFT", "HEM", "ROLLED", "BOUND", "PIPED"):
                with self.subTest(edge=edge, inside=inside):
                    add_finish.add_finish(obj, 2.0, edge)
                    settings = obj.stitcher_finish
                    settings.inside, settings.band = inside, 3
                    thin, done = add_finish.work_out(obj)
                    self.assertEqual(thin.back.sum(), min(back.sum(), (~back).sum()))
                    places = finish.place(done, thin.co, thin.normal)
                    # the modifier does the same
                    graph = bpy.context.evaluated_depsgraph_get()
                    graph.update()
                    seen = obj.evaluated_get(graph).data
                    self.assertEqual(len(seen.vertices), done.points)
                    co = np.array([v.co for v in seen.vertices])
                    self.assertLess(np.abs(co - places).max(), 2e-4)
                    # every pattern has its right side, where its own faces look
                    normal = finish._unit(np.array([p.normal for p in seen.polygons]))
                    outer = done.part == finish.OUTER
                    self.assertEqual(sorted(done.source[outer].tolist()), list(range(len(before))))
                    own = np.array([p.normal for p in obj.data.polygons])[done.source]
                    self.assertGreater((normal * own).sum(1)[outer].min(), 0.8)
                    inner = done.part == finish.INNER
                    if inner.any():
                        self.assertLess((normal * own).sum(1)[inner].max(), -0.8)
                    # and lies a thickness from its inside, at the seam too
                    middle = np.array([p.center for p in seen.polygons])
                    base = np.array([p.center for p in obj.data.polygons])[done.source]
                    self.assertGreater(((middle - base) * own).sum(1)[outer].min(), 0.0005)
                    if inside == "FULL" and edge not in ("BOUND", "PIPED"):
                        uses = {}
                        for f in done.faces:
                            for a, b in zip(f, f[1:] + f[:1]):
                                uses[min(a, b), max(a, b)] = uses.get((min(a, b), max(a, b)), 0) + 1
                        if edge == "RAW":
                            self.assertEqual(set(uses.values()), {2})
        self.assertEqual([tuple(p.vertices) for p in obj.data.polygons], before)  # the user's choice stays

    def test_hem_lies_on_the_wrong_side(self):
        """On both patterns the hem goes to the wrong side of their own cloth."""
        from stitcher.operators import add_finish

        finish, sides, obj, back = self.sewn_on_turned()
        add_finish.add_finish(obj, 2.0, "HEM")
        thin, done = add_finish.work_out(obj)
        kind, _width = add_finish._styles(obj, thin)
        self.assertTrue((kind[thin.free] > 0).all())
        places = finish.place(done, thin.co, thin.normal)
        own = np.array([p.normal for p in obj.data.polygons])[done.source]
        base = np.array([p.center for p in obj.data.polygons])[done.source]
        middle = np.array([places[f].mean(0) for f in done.faces])
        flat_edge = (done.part == finish.EDGE) & (np.abs(base[:, 2] - 0.5) > 0.05) | \
            (done.part == finish.EDGE) & (base[:, 2] < 0.45)
        away = ((middle - base) * own).sum(1)[flat_edge]
        self.assertLess(away.max(), 0.0015)
        self.assertLess(away.min(), -0.0025)

    def test_flip_sides(self):
        """Only the picked pattern turns over, the retopo along with the garment, and all
        that follows still works."""
        from stitcher import sides

        obj = self.imported()

        def ways(o):
            return sides.seen_from_behind(o)

        self.assertEqual(ways(obj), set())  # as in MD
        quads = self.retopo(obj)
        select(obj)
        flat.selected.clear()
        flat.selected.add((obj.name, 0))
        self.assertEqual(bpy.ops.stitcher.flip_patterns(), {"FINISHED"})
        self.assertEqual((ways(obj), ways(quads)), ({0}, {0}))
        select(quads)
        flat.selected.clear()
        flat.selected.add((quads.name, 0))
        self.assertEqual(bpy.ops.stitcher.flip_patterns(), {"FINISHED"})
        self.assertEqual((ways(obj), ways(quads)), (set(), set()))
        select(obj)
        self.assertEqual(bpy.ops.stitcher.flip_patterns(which="SEWN"), {"FINISHED"})
        self.assertIn(1, ways(obj))
        self.assertEqual(bpy.ops.stitcher.flip_patterns(which="SEWN"), {"FINISHED"})
        self.assertEqual(bpy.ops.stitcher.flip_patterns(), {"FINISHED"})
        bpy.ops.stitcher.one_click_sew()
        bpy.ops.stitcher.add_mannequin(figure="MAN")
        select(obj)
        self.scene.stitcher_sim.distance = 30
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=2), {"FINISHED"})
        self.assertEqual(ways(obj), {0})
        flat.selected.clear()
        again = self.retopo(obj)
        self.check_quads(again)
        self.assertEqual(ways(again), {0})
        self.assertTrue(sides.disagreeing(again.data).any())

    def test_simulate_with_a_finish_on(self):
        """The finish has more faces than the garment: buttons still find their cloth."""
        obj = self.imported()
        bpy.ops.stitcher.one_click_sew()
        bpy.ops.stitcher.add_finish()
        button = bpy.data.objects.new("Button", bpy.data.meshes.new("Button"))
        self.scene.collection.objects.link(button)
        button.parent = obj
        face = obj.data.polygons[7]
        button.matrix_world = obj.matrix_world @ Matrix.Translation(face.center)
        bpy.context.view_layer.update()
        self.scene.stitcher_sim.distance = 30
        from stitcher.operators import simulate
        corners = {child.name: at for child, _was, at in simulate.Session._riders(obj)}
        from mathutils.geometry import closest_point_on_tri
        spot = obj.matrix_world.inverted() @ button.matrix_world.translation
        under = closest_point_on_tri(spot, *(obj.data.vertices[i].co for i in corners[button.name]))
        self.assertLess((under - spot).length, 1e-4)
        bpy.ops.stitcher.add_mannequin(figure="MAN")
        select(obj)
        self.assertEqual(bpy.ops.stitcher.simulate("EXEC_DEFAULT", frames=2), {"FINISHED"})

    def test_three_cornered_pattern(self):
        """A gusset has three corners, and so has no opposite sides."""
        from stitcher.operators import retopo_native

        for n in (1, 6):  # a single triangle, and one with points along its edges
            row = [(x, y) for y in range(n + 1) for x in range(n + 1 - y)]
            where = {c: i for i, c in enumerate(row)}
            tris = [(where[x, y], where[x + 1, y], where[x, y + 1]) for x, y in row if x + y < n]
            tris += [(where[x + 1, y], where[x + 1, y + 1], where[x, y + 1]) for x, y in row if x + y < n - 1]
            flat_co = np.array(row, float) * 0.12 / n
            count = len(row)
            for density in (None, np.ones(count)):
                made = retopo_native.build_retopo(dict(
                    n=count, L=flat_co, P3=np.column_stack([flat_co, np.zeros(count)]), F=np.array(tris),
                    pid=np.zeros(count, int), npat=1, weld=np.arange(count), source=np.arange(count)),
                    density=density, edge_length=0.03)
                area = sum(abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(f, [*f[1:], f[0]]))) / 2
                           for f in made["face_uv"])
                self.assertAlmostEqual(area, 0.0072, 4)

    def folded_flat(self, bend, gap, inside_out):
        """Two curved pieces sewn along two edges, like the tip of a collar: at the tip
        two quads lie back to back."""
        from stitcher import finish

        n, step = 5, 0.025
        at = np.array([(x, y) for y in range(n + 1) for x in range(n + 1)], float)
        sewn, off = (at == n).any(1), at - n
        height = step * bend * (off[:, 0] ** 2 + off[:, 0] * off[:, 1]) / n
        apart = np.where(sewn, 0, gap)
        top = np.column_stack([at * step, height + apart])
        low = np.column_stack([at * step, height - apart])
        under = np.where(sewn, np.arange(len(at)), len(at) + np.cumsum(~sewn) - 1)
        quads = np.array([(y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x)
                          for y in range(n) for x in range(n)])
        faces = np.concatenate([quads, under[quads][:, ::-1]])
        uv = np.concatenate([at[q] * step for q in (quads, quads[:, ::-1])])
        if inside_out:
            faces, uv = faces[:, ::-1], uv[:, ::-1]
        thin = finish.one_way(np.concatenate([top, low[~sewn]]), faces.reshape(-1), np.arange(len(faces)) * 4,
                              np.full(len(faces), 4), uv.reshape(-1, 2), np.repeat([0, 1], len(quads)))
        count = len(thin.corner)
        done = finish.build(thin, finish.Look(thickness=0.003), np.full(count, finish.SOFT), np.zeros(count))
        return thin, done, finish.place(done, thin.co, thin.normal)

    def test_finish_of_a_collar_tip(self):
        """No inner layer may show through where cloth is folded flat on itself."""
        import itertools

        from mathutils.bvhtree import BVHTree
        from stitcher import facets

        ways = np.array([w for w in itertools.product((-1, 0, 1), repeat=3) if any(w)], float)
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        for bend, gap, inside_out in itertools.product((0, 0.3), (0.0005, 0.002), (False, True)):
            thin, done, points = self.folded_flat(bend, gap, inside_out)
            tris, _of = facets.Facets(done.faces).triangles(points)
            tree = BVHTree.FromPolygons(points.tolist(), tris.tolist())
            q = points[tris]
            cross = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            area = np.linalg.norm(cross, axis=1) / 2
            shows = 0
            for t in np.nonzero(area > 1e-9)[0].tolist():
                for w in ways[(ways @ cross[t]) < -0.3 * area[t]]:  # from its wrong side
                    start = q[t].mean(0) + w * 2e-5
                    if tree.ray_cast(start.tolist(), w.tolist())[0] is None:
                        shows += area[t] * 1e6
                        break
            self.assertLess(shows, 15, (bend, gap, inside_out))  # mm2
            far = np.linalg.norm(points - (thin.co[done.on] * done.share[:, :, None]).sum(1), axis=1)
            self.assertLess(far.max(), 0.0035)

    def test_quads_cutting_through_each_other(self):
        from stitcher import facets

        # Back to back on three points; the fourth ones are clear of each other
        points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0.3), (1, 1, 0.5)], float)
        mesh = facets.Facets([(0, 1, 3, 2), (1, 0, 2, 4)])
        self.assertEqual(len(np.unique(np.sort(mesh.cuts(points)[0], axis=1), axis=0)), 1)
        self.assertEqual(len(mesh.uncross(points)), 0)
        self.assertEqual(mesh.turned.sum(), 1)

    def test_poses_go_both_ways(self):
        from stitcher.cloth import poses

        for what in ("lean", "twist"):
            self.assertEqual(sum(p[what] for p in poses.POSES), 0)
            self.assertEqual(sum(p[what] != 0 for p in poses.POSES), 2)

    def test_collapsed_quads_open_again(self):
        """Smoothing may not leave a face crushed to a point or folded over."""
        from mathutils.bvhtree import BVHTree
        from stitcher.operators import retopo_native

        n = 9
        flat_co = np.array([(x, y, 0.0) for y in range(n) for x in range(n)]) * 0.02
        faces = [(y * n + x, y * n + x + 1, (y + 1) * n + x + 1, (y + 1) * n + x)
                 for y in range(n - 1) for x in range(n - 1)]
        uv = np.array([flat_co[v][:2] for f in faces for v in f]) * 0.3  # another scale
        tree = BVHTree.FromPolygons(flat_co.tolist(), faces)
        rim = np.array([x in (0, n - 1) or y in (0, n - 1) for y in range(n) for x in range(n)])
        P = flat_co.copy()
        for v in faces[36]:  # one quad crushed
            P[v] = P[faces[36][0]] + (P[v] - P[faces[36][0]]) * 0.01
        P[2 * n + 2] = P[2 * n + 4] + (0.004, 0, 0)  # and a point pulled across its neighbour
        owner = np.zeros(len(P), int)

        def smallest():
            q = P[np.array(faces)]
            return min(np.cross(q[:, (k + 1) % 4] - q[:, k], q[:, k - 1] - q[:, k])[:, 2].min()
                       for k in range(4))

        self.assertLess(smallest(), 1e-6)
        self.assertEqual(retopo_native._unpinch(P, flat_co, faces, uv, {0: tree}, np.zeros(len(faces), int), owner, rim, {}), 0)
        self.assertGreater(smallest(), 0.25 * 0.02 ** 2)
        self.assertTrue((P[rim] == flat_co[rim]).all())

    def test_small_gaps_get_no_hem(self):
        obj = self.imported()
        quads = self.retopo(obj)
        bpy.ops.stitcher.add_finish()
        settings = quads.stitcher_finish
        settings.openings[0].length = 0.01
        settings.edge = "HEM"
        self.assertNotEqual(settings.openings[0].finish, "HEM")
        self.assertTrue(all(o.finish == "HEM" for o in list(settings.openings)[1:]))

    def tube(self, name, radius, facing=False):
        """A sleeve round the z axis as a retopo garment; a strip of it may be sewn on turned over."""
        from stitcher import sides

        n, rows = 40, 11
        co = [(radius * np.cos(a), radius * np.sin(a), z * 0.03)
              for z in range(rows) for a in np.arange(n) * 2 * np.pi / n]
        faces = [(z * n + k, z * n + (k + 1) % n, (z + 1) * n + (k + 1) % n, (z + 1) * n + k)
                 for z in range(rows - 1) for k in range(n)]
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(map(float, c)) for c in co], [], faces)
        me.uv_layers.new(name="UVMap").data.foreach_set(
            "uv", np.array([(k + (i in (1, 2)), z + (i > 1)) for z in range(rows - 1) for k in range(n)
                            for i in range(4)], np.float32).reshape(-1) * 0.02)
        me.attributes.new("md_pattern", "INT", "FACE").data.foreach_set(
            "value", np.array([int(facing and k < 12) for _z in range(rows - 1) for k in range(n)], np.int32))
        obj = bpy.data.objects.new(name, me)
        obj["stitcher_source"] = name + " source"
        self.scene.collection.objects.link(obj)
        if facing:
            sides._reverse(obj, [1])
        bpy.context.view_layer.update()
        return obj

    def test_layers_separate_without_selecting(self):
        """The outer garment moves off the inner one all round, also where a facing is sewn on
        turned over; finished meshes and buttons come along."""
        from stitcher.operators import add_finish, clearance

        def radius(o):
            return np.array([(o.matrix_world @ v.co).to_2d().length for v in o.data.vertices])

        for facing in (False, True):
            for name in ("Shirt", "Coat"):
                for o in [o for o in bpy.data.objects if o.name.startswith(name)]:
                    bpy.data.objects.remove(o)
            shirt = self.tube("Shirt", 0.100)
            self.assertFalse(clearance.outfit(bpy.context))
            self.assertEqual(bpy.ops.stitcher.layer_clearance(), {"CANCELLED"})
            coat = self.tube("Coat", 0.101, facing)
            self.assertTrue(clearance.outfit(bpy.context))
            bpy.ops.object.select_all(action="DESELECT")
            add_finish.add_finish(coat, 2.0, "SOFT")
            final = add_finish.realise(coat)
            coat.hide_set(True)
            child = bpy.data.objects.new("Hanging", None)
            self.scene.collection.objects.link(child)
            child.parent = final
            self.assertEqual({o.name for o in clearance.garments(bpy.context)}, {"Shirt", "Coat"})
            self.assertEqual(bpy.ops.stitcher.layer_clearance("INVOKE_DEFAULT"), {"FINISHED"})
            self.assertAlmostEqual(radius(shirt).max(), 0.1, 5)  # the inner one never moves
            # 2 mm of cloth and one of air
            self.assertGreater(radius(coat).min(), 0.1025)
            self.assertLess(radius(coat).max(), 0.106)
            new = bpy.data.objects["Coat_Finished"]
            self.assertGreater(radius(new).min(), 0.1012)
            self.assertEqual(child.parent, new)
            bpy.data.objects.remove(child)

    def test_sides_an_older_import_turned(self):
        """Garments read by an older Stitcher get MD's sides back, and nothing else turns."""
        from stitcher import sides

        obj = self.imported()
        self.assertEqual(sides.turned_by_import(obj), [])
        sides._reverse(obj, [1, 2])
        obj["md_flipped_patterns"] = [obj["md_pattern_names"][1]]  # 2 was turned by hand
        del obj["stitcher_sides"]
        self.assertEqual(sides.turned_by_import(obj), [1])
        self.assertEqual(bpy.ops.stitcher.flip_patterns(which="MD"), {"FINISHED"})
        self.assertEqual(sides.seen_from_behind(obj), {2})

    def test_final_mesh_keeps_weights(self):
        add_finish, quads, settings = self.finished("ROLLED")
        group = quads.vertex_groups.new(name="Bone")
        top = max(v.co.z for v in quads.data.vertices)
        for v in quads.data.vertices:
            group.add([v.index], v.co.z / top if v.co.z > 0 else 0.0, "REPLACE")
        self.assertEqual(bpy.ops.stitcher.apply_finish(), {"FINISHED"})
        final = bpy.context.view_layer.objects.active
        self.assertEqual(final.name, "shirt_Retopo_Finished")
        self.assertFalse(final.modifiers)
        for v in final.data.vertices:
            weight = sum(g.weight for g in v.groups)
            self.assertLess(abs(weight - max(v.co.z / top, 0)), 0.05)
        select(quads)
        self.assertEqual(bpy.ops.stitcher.remove_finish(), {"FINISHED"})
        self.assertFalse(quads.modifiers)

    def test_openings_keep_their_finish(self):
        add_finish, quads, settings = self.finished("SOFT")
        settings.openings[1].finish = "HEM"
        self.assertEqual(settings.openings[1].width, 20)
        settings.openings[1].width = 35
        self.assertEqual(settings.openings[1].width, 35)
        settings.openings[1].finish = "PIPED"
        self.assertEqual(settings.openings[1].width, 4)
        name = settings.openings[1].name
        bpy.ops.stitcher.find_openings()
        self.assertEqual([o.name for o in settings.openings if o.finish == "PIPED"], [name])

    def test_settings_are_kept(self):
        """What is chosen for the one button is there again next time, and in the dialogs."""
        import tempfile
        from unittest import mock
        from stitcher import recipe
        from stitcher.operators import production

        s = recipe.current()
        before = recipe.values(s)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, STITCHER_SETTINGS=folder):
            try:
                recipe.put(s, recipe.BUILT_IN["Game Garment"])
                self.assertFalse(os.path.exists(recipe.path()))  # only the user's own changes are written
                s.density, s.edge, s.quality, s.maps = "POSES", "HEM", "HERO", {"NORMAL", "ID"}
                s.folder = folder
                self.assertEqual(bpy.ops.stitcher.save_recipe(name="Coats"), {"FINISHED"})
                self.assertEqual(bpy.ops.stitcher.use_recipe(name="Quick Look"), {"FINISHED"})
                self.assertEqual((s.density, s.quality, s.add_thick), ("NONE", "PREVIEW", False))
                recipe.put(s, before)  # as after a restart
                recipe.restore()
                self.assertEqual((s.density, s.quality, s.add_thick), ("NONE", "PREVIEW", False))
                bpy.ops.stitcher.use_recipe(name="Coats")
                self.assertEqual((s.density, s.edge, s.quality, s.maps, s.folder),
                                 ("POSES", "HEM", "HERO", {"NORMAL", "ID"}, folder))
                self.assertIn("simulate poses", production.in_short(s))
                bpy.ops.stitcher.forget_recipe(name="Coats")
                self.assertNotIn("Coats", recipe.saved())
                with open(recipe.path(), "w") as f:  # a broken file does no harm
                    f.write("{")
                recipe.restore()
                recipe.put(s, {"density": "NO SUCH", "gone": 1, "edge": "RAW"})
                self.assertEqual(s.edge, "RAW")
            finally:
                recipe.put(s, before)

    def test_same_name_again_is_sewn_again(self):
        """A garment that takes the name of a deleted one does not count as sewn already."""
        from stitcher import properties

        obj = self.imported()
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})
        joined = len(obj.data.vertices)
        bpy.data.objects.remove(obj)
        obj = self.imported()
        self.assertEqual(obj.name, "shirt")
        self.assertGreater(len(obj.data.vertices), joined)
        self.assertTrue(all(not p.is_sewn for p in properties.pairs_of(self.scene, obj)))
        self.assertEqual(bpy.ops.stitcher.one_click_sew(), {"FINISHED"})
        self.assertEqual(len(obj.data.vertices), joined)
        obj.name = "Kept"  # another one may take its old name; its sewing stays its own
        other = self.imported()
        self.assertEqual(other.name, "shirt")
        self.assertTrue(properties.pairs_of(self.scene, obj))
        self.assertTrue(all(p.is_sewn for p in properties.pairs_of(self.scene, obj)))
        # and the one button joins the seams before anything else
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        for density in ("NONE", "POSES"):
            for o in list(bpy.data.objects):
                bpy.data.objects.remove(o)
            self.assertEqual(bpy.ops.stitcher.whole_garment(
                "EXEC_DEFAULT", filepath=self.path, density=density, bake=False, add_thick=False), {"FINISHED"})
            self.assertEqual(len(bpy.data.objects["shirt"].data.vertices), joined)

    def test_one_button_follows_the_settings(self):
        """Density, size, edges, maps and folder all reach the result."""
        for density in ("AUTO", "QUICK", "POSES"):
            with self.subTest(density=density):
                for o in list(bpy.data.objects):
                    bpy.data.objects.remove(o)
                bake = density == "AUTO"
                folder = os.path.join(self.scene.stitcher_bake_dir, "mine")
                self.assertEqual(bpy.ops.stitcher.whole_garment(
                    "EXEC_DEFAULT", filepath=self.path, polycount="CUSTOM", edge_mm=30, density=density,
                    density_boost=3, bake=bake, maps={"BASECOLOR"}, quality="PREVIEW", fabric="CUSTOM",
                    thickness_mm=3, edge="HEM", inside="BAND", folder=folder), {"FINISHED"})
                quads = bpy.data.objects["shirt_Retopo"]
                self.assertAlmostEqual(quads.stitcher_finish.thickness, 3)
                self.assertEqual((quads.stitcher_finish.edge, quads.stitcher_finish.inside), ("HEM", "BAND"))
                self.assertIn("Density", bpy.data.objects["shirt"].vertex_groups)
                self.assertIn("shirt_Retopo_Finished", bpy.data.objects)
                if bake:
                    self.assertEqual([f for f in os.listdir(folder) if f.endswith(".png")],
                                     ["shirt_Retopo_BaseColor.1001.png"])
                else:
                    self.assertTrue(self.scene.stitcher_body.hide_get())
                self.assertFalse(drape.running)

    def test_bake_puts_the_result_on(self):
        """Bake Maps alone: UVs that were never laid out are, and the garment is not white any more."""
        from stitcher.operators import guide

        quads = self.retopo(self.imported())
        self.assertIn("white", " ".join(guide.next_step(bpy.context)[0]))
        self.assertEqual(bpy.ops.stitcher.bake_maps(maps={"BASECOLOR"}, resolution="1024"), {"FINISHED"})
        self.assertIn("stitcher_pack_cfg", quads)
        self.assertTrue(guide.has_look(quads))

    def test_the_way_back_from_the_final_mesh(self):
        from stitcher.operators import add_finish, guide

        quads = self.retopo(self.imported())
        add_finish.add_finish(quads, 1.0, "SOFT")
        final = add_finish.realise(quads)
        quads.hide_set(True)
        select(final)
        self.assertIn("Bake", guide.next_step(bpy.context)[0][0])  # it is white
        self.assertEqual(bpy.ops.stitcher.make_game_ready(quality="PREVIEW", maps={"BASECOLOR"}), {"FINISHED"})
        final = bpy.data.objects["shirt_Retopo_Finished"]
        self.assertTrue(guide.has_look(final))
        self.assertTrue(quads.hide_get() and bpy.data.objects["shirt"].hide_get() and not final.hide_get())
        select(final)
        self.assertIn("Done", guide.next_step(bpy.context)[0][0])
        self.assertEqual(bpy.ops.stitcher.back_to_quads(), {"FINISHED"})
        self.assertEqual(bpy.context.active_object, quads)
        self.assertTrue(final.hide_get())
        self.assertTrue(os.path.isfile(guide.GUIDE))

    def test_whole_file_in_one_go(self):
        result = bpy.ops.stitcher.whole_garment("EXEC_DEFAULT", filepath=self.path, quality="PREVIEW")
        self.assertEqual(result, {"FINISHED"})
        shell = bpy.data.objects["shirt_Retopo_Finished"]
        self.assertFalse(shell.hide_get())
        material, = shell.data.materials
        self.assertEqual(material.name, "shirt_Retopo_Mat")
        maps = sorted(f.split("_")[-1] for f in os.listdir(self.scene.stitcher_bake_dir))
        self.assertEqual(maps, ["AO.1001.png", "BaseColor.1001.png", "Normal.1001.png"])
        # The patch is red, the shirt is grey: both must be in the baked color
        image = next(n.image for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and n.label == "BaseColor")
        px = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        self.assertGreater(((px[:, 0] > 0.9) & (px[:, 1] < 0.1)).sum(), 500)
        self.assertGreater((np.abs(px[:, :3] - 0.5).max(1) < 0.03).sum(), 5000)
        for kind in (bpy.data.objects, bpy.data.materials, bpy.data.images, bpy.data.meshes):
            self.assertFalse([d.name for d in kind if d.name.startswith("_bake")])


class Handler(Case):
    def test_overlay_follows_the_object(self):
        obj = grid("A", 2, 2)
        select(obj)
        bpy.ops.stitcher.detect_boundaries()
        obj.location.z = 5
        bpy.context.view_layer.update()
        self.assertAlmostEqual(self.props.seam_segments[0].vertices[0].world_co[2], 5)


class ZReload(Case):
    def test_reload_and_unregister(self):
        """Last: what Blender's Reload Scripts does after a file changes."""
        import importlib

        stitcher.unregister()
        self.assertFalse(hasattr(bpy.types.Scene, "stitcher"))
        importlib.reload(stitcher)
        stitcher.register()
        select(grid("A", 2, 2))
        self.assertEqual(bpy.ops.stitcher.detect_boundaries(), {"FINISHED"})
        stitcher.unregister()
        self.assertFalse(hasattr(bpy.types, "STITCHER_PT_main"))


if __name__ == "__main__":
    print("Blender", bpy.app.version_string)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)
