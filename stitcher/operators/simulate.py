"""Simulate: drape a garment live, with its MD fabrics, on its avatar."""

import json
import threading
import time
import traceback

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .. import avatar, drape, drawing, flat, jobs, properties, reshape
from ..cloth import pieces, solver
from ..reg import safe_register_classes, safe_unregister_classes

PIN = "Pin"
SETTLED = "stitcher_settled"
MADE_FOR = "stitcher_avatar_of"  # on an avatar: the MD file it came from
GRAB = 0.05  # radius of the bit of cloth the mouse takes hold of, metres


class Stop(Exception):
    pass


def _seat(corners):
    """The place and tilt of a triangle, as a matrix."""
    a, b, c = (Vector(p) for p in corners)
    along, normal = (b - a).normalized(), (b - a).cross(c - a)
    if normal.length < 1e-12:
        return None
    normal.normalize()
    turn = Matrix((along, normal.cross(along), normal)).transposed()
    return Matrix.Translation((a + b + c) / 3) @ turn.to_4x4()


class Session:
    """One garment being simulated. ``prepare`` and ``step`` run in a thread;
    the rest reads Blender data and belongs to the main one."""

    def __init__(self, context, obj):
        scene = context.scene
        obj = drape.with_partners(context, obj)
        self.name, self.settings = obj.name, scene.stitcher_sim
        self.scene = scene
        self.distance = self.settings.distance / 1000
        self.mesh = drape.gather(scene, obj)
        if not len(self.mesh.tris):
            raise ValueError("there is no cloth here to simulate")
        self.before = self.mesh.x.copy()
        self.pinned = self._pins(obj)
        self.riders = self._riders(obj)
        self.settled = obj.get(SETTLED)  # on what it last came to rest
        if self.settled is not None:
            self.settled = list(self.settled)
        self.body = drape.body_parts(scene)
        self.project = None
        if self.body is None and not scene.stitcher_body and obj.stitcher_md_project:
            self.project = bpy.path.abspath(obj.stitcher_md_project)
        body = scene.stitcher_body
        self.own = np.allclose(obj.matrix_world, Matrix(), atol=1e-4) and bool(self.project) or (
            body is not None and bool(obj.stitcher_md_project) and body.get(MADE_FOR) == obj.stitcher_md_project
            and np.allclose(obj.matrix_world, body.matrix_world, atol=1e-4))
        self.made_for = obj.stitcher_md_project
        self.new_avatar = None
        self.points = None
        self.frames = 0
        self.worn = reshape.get_worn(obj)  # the shape the cloth has now, if edited since
        self.first = self._layout(obj)
        self.new_cut = self.mesh.cut
        self.edited = self.worn is not None
        self.drag = None  # (particles, world points)
        self.table = drape.fabric_table(obj)
        self.new_table = None
        self.read_settings()
        self.text, self.share, self.cancelled = "Simulate: getting ready", 0.0, False

    @staticmethod
    def _layout(obj):
        return reshape._uv(obj.data, reshape.flat.layer_name(obj)) * reshape.flat.scale_of(obj)

    def recut(self, corners):
        """A pattern is being reshaped: the flat place of every corner, now."""
        places = np.zeros((len(self.mesh.owner), 2))
        places[self.mesh.corners] = corners
        self.new_cut, self.edited = places, True

    def _pins(self, obj):
        group = obj.vertex_groups.get(PIN)
        if group is None:
            return None
        weight = np.zeros(len(obj.data.vertices))
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group == group.index:
                    weight[v.index] = g.weight
        return weight > 0.5 if (weight > 0.5).any() else None

    @staticmethod
    def _riders(obj):
        """Buttons and trims sitting on the garment: (object, where, the cloth beneath)."""
        found = [c for c in obj.children if c.type == "MESH" and "stitcher_source" not in c]
        if not found:
            return []
        # On the garment itself: Blender's own lookup would search the mesh its modifiers make
        me = obj.data
        me.calc_loop_triangles()
        tris = flat._get(me.loop_triangles, "vertices", len(me.loop_triangles), 3)
        co = flat._get(me.vertices, "co", len(me.vertices), 3, np.float32)
        tree = BVHTree.FromPolygons(co.tolist(), tris.tolist())
        to_local = obj.matrix_world.inverted()
        out = []
        for child in found:
            index = tree.find_nearest(to_local @ child.matrix_world.translation)[2]
            if index is not None:
                out.append((child, child.matrix_world.copy(), tris[index].tolist()))
        return out

    def carry(self, points):
        """Move the buttons along with the cloth."""
        for child, was, corners in self.riders:
            old, new = _seat(self.before[corners]), _seat(points[corners])
            if old is not None and new is not None:
                child.matrix_world = new @ old.inverted() @ was

    def read_settings(self):
        s = self.settings
        self.options = s.gravity, bool(s.layers), int(s.steps), s.friction

    def _support(self, points):
        """What holds the garment up, in a few numbers: the body, the pins, gravity
        and where the garment is on them."""
        def sums(x):
            return [len(x), *x.min(0), *x.max(0), *x.mean(0), *x.std(0)] if len(x) else [0.0] * 13
        body = np.zeros((0, 3)) if self.body is None else np.asarray(self.body[0])
        pins = np.zeros((0, 3)) if self.pinned is None else points[self.pinned]
        return [float(v) for v in (*sums(body), *sums(pins), *points.mean(0), self.options[0])]

    def _balanced(self):
        """Does the garment hang where it had settled? As it came from MD, on its own
        avatar, or as it last came to rest here. On anything else it finds its own way."""
        now = self._support(self.before)
        if self.settled is not None:
            return len(self.settled) == len(now) and np.allclose(self.settled, now, rtol=0, atol=0.002)
        return self.own and self.options[0] == 1

    def rest(self, obj):
        """Note on what the garment came to rest, or that it had not yet."""
        obj[SETTLED] = self._support(self.points) if self.cloth.speed < 0.05 else [0.0]
        obj["stitcher_simulated"] = True

    # -- in the thread ---------------------------------------------------

    def prepare(self, progress=lambda share: None):
        if self.project:
            try:
                parts = [p for p in avatar.read(self.project) if p.solid]
            except (OSError, ValueError, KeyError, IndexError):
                parts = []
            if parts:
                self.new_avatar = parts
                self.body = drape.avatar_mesh(parts)
        if self.body is None and self.pinned is None and not self.settings.fall:
            raise Stop(
                "There is no body to hang the garment on. Under Simulation, press Woman or Man "
                f'to add a mannequin that fits it (or give fixed points a vertex group called "{PIN}")')
        self.light = pieces.light_copy(self.mesh, self.distance, progress)
        if self.settings.keep_folds:
            self.cloth = self.light.cloth(True)
            if not self._balanced():
                self.cloth.release()
        else:
            self.cloth = self.light.cloth(False)
        if self.body is not None:
            body = solver.Body(*self.body)
            at, places, normals = body.near(self.cloth.x, 0.02)
            if len(at) > 50 and self.cloth.taken is not None:
                # Cloth that already lies on this body keeps the distance it has
                away = solver.dot(self.cloth.x[at] - places, normals) - self.cloth.thickness[at] / 2
                body.gap = float(np.clip(np.percentile(away, 5), 0.0008, 0.0045))
            self.cloth.bodies.append(body)
        low = min(0.0, float(self.mesh.x[:, 2].min()) - 0.002)
        floor = np.array([[-50, -50, low], [50, -50, low], [50, 50, low], [-50, 50, low]], float)
        self.cloth.bodies.append(solver.Body(floor, np.array([[0, 1, 2], [0, 2, 3]]), gap=0.001))
        if self.pinned is not None:
            near = (self.pinned[self.mesh.vertex][:, None] * self.light.share).ravel()
            total = np.bincount(self.light.on.ravel(), near, len(self.light.start))
            most = np.bincount(self.light.on.ravel(), self.light.share.ravel(), len(self.light.start))
            self.pins = np.nonzero(total > 0.5 * np.maximum(most, 1e-9))[0]
        else:
            self.pins = np.zeros(0, np.int64)
        self.pins_at = self.light.start[self.pins]

    def step(self):
        cloth = self.cloth
        gravity, cloth.layers, cloth.substeps, friction = self.options
        if gravity != cloth.gravity and self.frames:
            cloth.release()
        cloth.gravity = gravity
        for body in cloth.bodies:
            body.friction = friction
        if self.new_table is not None:
            table, self.new_table = self.new_table, None
            cloth.refabric(table)
        cut = self.new_cut
        if cut is not None and self.light.ease(cloth, cut) and cut is self.new_cut:
            self.new_cut = None
        drag = self.drag
        if drag is not None:
            cloth.hold(np.concatenate([self.pins, drag[0]]), np.concatenate([self.pins_at, drag[1]]))
        else:
            cloth.hold(self.pins, self.pins_at)
        cloth.frame()
        points = cloth.particles()
        if not np.isfinite(points).all():
            raise Stop("The simulation became unstable and was stopped. A smaller particle distance or more steps may help")
        self.light_now = points
        dressed = self.light.dress(points)
        lost = ~np.isfinite(dressed).all(1)
        if lost.any():
            dressed[lost] = self.before[lost]
        self.points = dressed
        self.frames += 1

    # -- in the main thread ----------------------------------------------

    def object(self):
        obj = self.scene.objects.get(self.name)
        if obj is None or obj.type != "MESH" or len(obj.data.vertices) != len(self.before):
            raise Stop("The garment was changed or deleted, so the simulation stopped")
        return obj

    def wear(self, obj, back):
        """Note which flat shape the cloth has taken on by now."""
        if back:
            reshape.set_worn(obj, self.worn if self.worn is not None or not self.edited else self.first)
            return
        if not self.edited:
            return
        old, new = self.worn if self.worn is not None else self.first, self._layout(obj)
        g = self.mesh
        first = np.zeros(len(g.owner), np.int64)  # a corner for every place
        first[g.corners] = np.arange(len(g.corners))
        tris = first[g.tris]
        done = reshape.progress(
            tris, g.tri_owner, self.before[g.vertex[g.corners]], self.points[g.vertex[g.corners]], old, new)
        if done.min() > 0.93:
            reshape.set_worn(obj, None)
        else:
            reshape.set_worn(obj, old + (new - old) * done[g.owner[g.corners]][:, None])

    def show(self, points):
        drape.put_back(self.object(), points)
        self.carry(points)

    def keep_avatar(self, context):
        if self.new_avatar is not None:
            parts, self.new_avatar = self.new_avatar, None
            body = drape.add_avatar(context, f"{self.name} Avatar", parts)
            body.hide_set(True)
            body.hide_render = True
            context.scene.stitcher_body = body
            body[MADE_FOR] = self.made_for


def _settle(context, session):
    """Bring seams, buttons and drawings up to date with the new shape."""
    drape.running.discard(session.name)
    obj = context.scene.objects.get(session.name)
    if obj is not None:
        properties.refresh_object_caches(context.scene.stitcher, obj)
    drawing.tag_dirty()


class STITCHER_OT_simulate(bpy.types.Operator):
    """Drape the garment live with its own fabrics: seams pull shut, cloth rests on the avatar and
on itself. Drag the cloth with the mouse. Space or this button keeps the result, Esc puts it back"""

    bl_idname = "stitcher.simulate"
    bl_label = "Simulate"
    bl_options = {"UNDO"}

    frames: bpy.props.IntProperty(
        name="Frames", default=60, min=1, max=10000, options={"SKIP_SAVE"},
        description="How long to simulate when run from a script")

    settle: bpy.props.BoolProperty(
        name="Until Settled", default=False, options={"SKIP_SAVE", "HIDDEN"},
        description="Stop by itself once the cloth has come to rest")

    active = None

    @classmethod
    def poll(cls, context):
        obj = drape.meant(context)
        if cls.active is not None:
            return True
        return (context.mode == "OBJECT" and obj is not None and obj.type == "MESH" and not drape.running
                and "stitcher_source" not in obj
            and "stitcher_finished" not in obj and drape.BODY not in obj)

    def execute(self, context):
        """From a script: simulate a number of frames, then stop."""
        try:
            session = Session(context, drape.meant(context))
            session.prepare()
            for _ in range(self.frames):
                session.step()
            session.show(session.points)
            session.wear(session.object(), False)
            session.rest(session.object())
            session.keep_avatar(context)
        except (Stop, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _settle(context, session)
        self.report({"INFO"}, f"Simulated {session.frames} steps with {len(session.light.start)} particles")
        return {"FINISHED"}

    def invoke(self, context, _event):
        cls = STITCHER_OT_simulate
        if cls.active is not None:
            cls.active.ending = "KEEP"
            return {"CANCELLED"}
        if bpy.app.background or context.window is None:
            return self.execute(context)
        try:
            self.session = Session(context, drape.meant(context))
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.ending = self.error = None
        self.shown = 0
        self.grab = None
        self.quit = False
        self.settling, self.since, self.still = self.settle, 0, 0
        self.began = time.time()
        cls.active = self
        jobs.running.append(self.session)
        drape.running.add(self.session.name)
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()
        self.timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        context.window_manager.modal_handler_add(self)
        drawing.tag_dirty()
        if not self.settling:
            drawing.set_status(context, "Simulating:  Drag the cloth to pull it  |  Space: Keep  |  Esc: Put Back")
        return {"RUNNING_MODAL"}

    def _work(self):
        session = self.session

        def progress(share):
            session.share = share
            if self.quit:
                raise Stop

        try:
            session.prepare(progress)
            while not self.quit:
                if session.frames - self.shown > 1:  # let the screen catch up
                    time.sleep(0.002)
                    continue
                session.step()
        except Stop as stop:
            self.error = str(stop) or None
        except Exception as error:
            traceback.print_exc()
            self.error = f"Simulate stopped: {error}"

    def modal(self, context, event):
        session = self.session
        if session.cancelled:
            self.ending = "KEEP"
        if event.type == "TIMER":
            try:
                self._refresh(context)
            except (Stop, ReferenceError) as stop:
                self.error, self.ending = str(stop), "LOST"
        if self.ending or self.error is not None or not self.thread.is_alive():
            return self._finish(context)
        if event.type == "TIMER":
            return {"PASS_THROUGH"}
        if event.type == "Z" and event.ctrl:  # Blender's undo would pull the garment from under it
            if event.value == "PRESS" and reshape.take_back(context.scene) == session.name:
                self.recut(context)
            return {"RUNNING_MODAL"}
        over = self._view(context, event)
        if event.type in {"SPACE", "ESC"} and event.value == "PRESS" and (
                over or event.type == "ESC" and not self.settling):
            self.ending = "KEEP" if event.type == "SPACE" else "BACK"
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS" and over and self._take_hold(over):
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE" and self.grab:
                self.grab = session.drag = None
                return {"RUNNING_MODAL"}
        if event.type == "MOUSEMOVE" and self.grab:
            self._pull(event)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def _refresh(self, context):
        session = self.session
        obj = session.object()
        session.read_settings()
        table = drape.fabric_table(obj)
        if table.shape == session.table.shape and not np.array_equal(table, session.table):
            session.table = table
            session.new_table = table
        if session.frames != self.shown:
            if not self.shown:
                self.began = time.time()
            self.shown = session.frames
            session.show(session.points)
            rate = self.shown / max(time.time() - self.began, 0.05)
            session.share = 1.0
            if self.settling:
                self.still = self.still + 1 if session.cloth.speed < 0.025 else 0
                steps = self.shown - self.since
                if self.grab is None and session.new_cut is None and (steps > 30 and self.still > 8 or steps > 200):
                    self.ending = "KEEP"
            session.text = f"Simulate: step {self.shown}" + (f", {rate:.1f} a second" if self.shown > 3 else "")
            drawing.redraw()
        drawing.refresh_status()

    def recut(self, context):
        """A pattern was given a new shape."""
        obj = self.session.object()
        self.session.recut(self.session._layout(obj))
        self.since, self.still = self.shown, 0

    # -- dragging --------------------------------------------------------

    @staticmethod
    def _view(context, event):
        for area in context.window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for region in area.regions:
                if region.type != "WINDOW" and region.x <= event.mouse_x < region.x + region.width \
                        and region.y <= event.mouse_y < region.y + region.height and region.width > 1:
                    return None  # a panel lies over the view here
            for region in area.regions:
                if region.type == "WINDOW" and region.x <= event.mouse_x < region.x + region.width \
                        and region.y <= event.mouse_y < region.y + region.height:
                    mouse = event.mouse_x - region.x, event.mouse_y - region.y
                    return region, area.spaces.active.region_3d, mouse
        return None

    def _take_hold(self, view):
        session = self.session
        if not session.frames:
            return False
        region, rv3d, mouse = view
        x = session.light_now
        start = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
        way = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
        tree = BVHTree.FromPolygons(x.tolist(), session.light.tris.tolist())
        place, _normal, _index, _far = tree.ray_cast(start, way)
        if place is None:
            return False
        off = x - np.array(place)
        held = np.nonzero((off ** 2).sum(1) < max(GRAB, 1.5 * session.distance) ** 2)[0]
        if not len(held):
            return False
        self.grab = region, rv3d, Vector(place), held, off[held]
        session.drag = held, x[held]
        return True

    def _pull(self, event):
        region, rv3d, place, held, off = self.grab
        mouse = event.mouse_x - region.x, event.mouse_y - region.y
        now = view3d_utils.region_2d_to_location_3d(region, rv3d, mouse, place)
        self.session.drag = held, np.array(now) + off

    # -- ending ----------------------------------------------------------

    def _finish(self, context):
        session = self.session
        self.quit = True
        self.thread.join(20)
        try:
            if self.ending == "BACK":
                session.show(session.before)
            elif self.ending != "LOST" and session.points is not None:
                session.show(session.points)
            if self.ending != "LOST" and (session.points is not None or self.ending == "BACK"):
                session.wear(session.object(), self.ending == "BACK")
                if self.ending != "BACK":
                    session.rest(session.object())
            session.keep_avatar(context)
        except (Stop, ReferenceError) as stop:
            self.error = self.error or str(stop)
        self._leave(context)
        if self.error:
            # After an edit in 2D nobody asked for a simulation, so no pop-up
            self.report({"WARNING" if self.settling else "ERROR"}, self.error)
        elif self.ending == "BACK":
            self.report({"INFO"}, "The garment is back as it was")
        elif session.frames and not self.settling:
            self.report({"INFO"}, f"Simulated {session.frames} steps with {len(session.light.start)} particles")
        return {"FINISHED"}

    def _leave(self, context):
        self.quit = True
        STITCHER_OT_simulate.active = None
        if self.session in jobs.running:
            jobs.running.remove(self.session)
        context.window_manager.event_timer_remove(self.timer)
        if not self.settling:
            drawing.set_status(context, None)
        reshape.history.clear()
        _settle(context, self.session)

    def cancel(self, context):
        self._leave(context)


class STITCHER_OT_load_avatar(bpy.types.Operator):
    """Bring in the avatar the garment was made on, as a plain grey figure to rest the cloth on.
It starts hidden: the eye button shows it"""

    bl_idname = "stitcher.load_avatar"
    bl_label = "Avatar from MD Project"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and bool(obj.stitcher_md_project)

    def execute(self, context):
        obj = context.active_object
        try:
            parts = [p for p in avatar.read(bpy.path.abspath(obj.stitcher_md_project)) if p.solid]
        except (OSError, ValueError, KeyError, IndexError) as error:
            self.report({"ERROR"}, f"Could not read the avatar: {error}")
            return {"CANCELLED"}
        if not parts:
            self.report({"WARNING"}, "This file has no avatar in it (.zpac files never do)")
            return {"CANCELLED"}
        body = drape.add_avatar(context, f"{obj.name} Avatar", parts)
        body.hide_set(True)
        body.hide_render = True
        context.scene.stitcher_body = body
        body[MADE_FOR] = obj.stitcher_md_project
        return {"FINISHED"}


class STITCHER_OT_show_avatar(bpy.types.Operator):
    """Show or hide the avatar. The cloth rests on it either way"""

    bl_idname = "stitcher.show_avatar"
    bl_label = "Show Avatar"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene.stitcher_body is not None

    def execute(self, context):
        body = context.scene.stitcher_body
        if context.view_layer.objects.get(body.name) is None:
            self.report({"WARNING"}, "The avatar is not in this scene")
            return {"CANCELLED"}
        hide = not body.hide_get()
        body.hide_set(hide)
        body.hide_render = hide
        return {"FINISHED"}


class STITCHER_OT_fabric_preset(bpy.types.Operator):
    """Give this fabric the behaviour of a typical cloth. The look stays the same"""

    bl_idname = "stitcher.fabric_preset"
    bl_label = "Fabric Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.EnumProperty(name="Cloth", items=[(n, n, "") for n in drape.PRESETS])

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context):
        obj = context.active_object
        material = obj.active_material
        if material is None:
            material = bpy.data.materials.new(self.preset)
            obj.data.materials.append(material)
        values = drape.physics_of(material)
        values.update(drape.PRESETS[self.preset], preset=self.preset)
        material["md_physics"] = json.dumps(values)
        return {"FINISHED"}


# MD's names, and its own units
_VALUES = (
    ("stretch_weft", "Stretch Weft", 100, 2e6, 1, "Resistance to stretching across the pattern"),
    ("stretch_warp", "Stretch Warp", 100, 2e6, 1, "Resistance to stretching along the pattern"),
    ("shear", "Shear", 10, 2e6, 1, "Resistance to skewing. Low values hang softly on the bias"),
    ("bend_weft", "Bending Weft", 0, 1e6, 1, "Resistance to folding across the pattern"),
    ("bend_warp", "Bending Warp", 0, 1e6, 1, "Resistance to folding along the pattern"),
    ("bend_bias", "Bending Bias", 0, 1e6, 1, "Resistance to folding on the diagonal"),
    ("density", "Weight (g/m2)", 1, 5000, 1e6, "Weight of the cloth"),
    ("thickness", "Thickness (mm)", 0.05, 20, 1, "How far layers and skin are kept apart"),
)


def _property(key, name, low, high, scale, text):
    def get(self):
        return drape.physics_of(self.id_data)[key] * scale

    def write(self, value):
        values = drape.physics_of(self.id_data)
        values[key] = value / scale
        self.id_data["md_physics"] = json.dumps(values)

    return bpy.props.FloatProperty(
        name=name, description=text, min=low, max=high, soft_max=high, get=get, set=write,
        precision=2 if key == "thickness" else 0, step=100)


class STITCHER_Fabric(bpy.types.PropertyGroup):
    """MD's physical properties of a fabric, kept as text on the material."""

    __annotations__ = {v[0]: _property(*v) for v in _VALUES}


class STITCHER_Simulation(bpy.types.PropertyGroup):
    distance: bpy.props.FloatProperty(
        name="Particle Distance (mm)", default=20, min=4, max=100, soft_min=8, soft_max=40,
        description="As in Marvelous Designer: smaller is finer and slower. Your mesh keeps its own density. "
                    "Applies from the next start")
    steps: bpy.props.IntProperty(
        name="Accuracy", default=24, min=6, max=100,
        description="Solving steps per frame. Higher holds tight and heavy cloth better, and is slower")
    keep_folds: bpy.props.BoolProperty(
        name="Keep Fine Folds", default=True,
        description="Garments that come draped keep their small folds and only move where they must. "
                    "Turn off to drape from the flat pattern sizes")
    layers: bpy.props.BoolProperty(
        name="Cloth on Cloth", default=True, description="Layers rest on each other instead of passing through")
    follow: bpy.props.BoolProperty(
        name="3D Follows 2D", default=True,
        description="After a pattern is edited, simulate until the garment has settled into its new shape")
    motion: bpy.props.EnumProperty(
        name="Motion", default="AUTO", description="What Simulate Poses has the avatar do",
        items=(("AUTO", "Automatic", "Its own animation if it has one, otherwise everyday poses"),
               ("ANIMATION", "Its Animation", "Play the avatar's animation over the scene's frame range"),
               ("POSES", "Everyday Poses", "Fourteen poses: arms up, sitting, a step and so on"),
               ("BOTH", "Both", "Its animation, then the everyday poses")))
    fall: bpy.props.BoolProperty(
        name="Allow Falling", default=False, description="Simulate even with no avatar or pins to hold the garment")
    gravity: bpy.props.FloatProperty(name="Gravity", default=1.0, min=-2, max=3)
    friction: bpy.props.FloatProperty(
        name="Grip", default=0.8, min=0, max=2, description="How well cloth holds on to the avatar")


class STITCHER_PT_simulate(bpy.types.Panel):
    bl_label = "Simulation"
    bl_idname = "STITCHER_PT_simulate"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    @classmethod
    def poll(cls, context):
        obj = drape.meant(context)
        return STITCHER_OT_simulate.active is not None or (
            obj is not None and obj.type == "MESH" and "stitcher_source" not in obj
            and "stitcher_finished" not in obj and drape.BODY not in obj)

    def draw(self, context):
        layout, scene = self.layout, context.scene
        settings, going = scene.stitcher_sim, STITCHER_OT_simulate.active is not None
        row = layout.row()
        row.scale_y = 1.8
        row.operator("stitcher.simulate", text="Stop and Keep" if going else "Simulate",
                     icon="PAUSE" if going else "PLAY", depress=going)
        row = layout.row(align=True)
        row.prop(scene, "stitcher_body", text="Avatar")
        if scene.stitcher_body is not None:
            row.operator("stitcher.show_avatar", text="",
                         icon="HIDE_ON" if scene.stitcher_body.hide_get() else "HIDE_OFF")
        else:
            row.operator("stitcher.load_avatar", text="", icon="IMPORT")
        row = layout.row(align=True)
        row.enabled = not going
        row.operator("stitcher.add_mannequin", text="Woman", icon="OUTLINER_OB_ARMATURE").figure = "WOMAN"
        row.operator("stitcher.add_mannequin", text="Man", icon="OUTLINER_OB_ARMATURE").figure = "MAN"
        col = layout.column(align=True)
        sub = col.row()
        sub.enabled = not going
        sub.prop(settings, "distance")
        col.prop(settings, "steps")
        col.prop(settings, "friction")
        col.prop(settings, "gravity")
        sub = layout.column()
        sub.enabled = not going
        sub.prop(settings, "keep_folds")
        layout.prop(settings, "layers")
        if scene.stitcher_body is None:
            layout.prop(settings, "fall")


class STITCHER_PT_fabric(bpy.types.Panel):
    bl_label = "Fabric"
    bl_idname = "STITCHER_PT_fabric"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_parent_id = "STITCHER_PT_simulate"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout, obj = self.layout, context.active_object
        if obj is None or obj.type != "MESH":
            return
        if len(obj.material_slots) > 1:
            layout.template_list("MATERIAL_UL_matslots", "stitcher", obj, "material_slots", obj, "active_material_index", rows=3)
        material = obj.active_material
        name = drape.physics_of(material).get("preset", "Custom") if material and "md_physics" in material else "Cotton (not set)"
        layout.operator_menu_enum("stitcher.fabric_preset", "preset", text=name)
        if material is None:
            return
        col = layout.column(align=True)
        for key, *_rest in _VALUES:
            col.prop(material.stitcher_fabric, key)


classes = (
    STITCHER_Fabric, STITCHER_Simulation, STITCHER_OT_simulate, STITCHER_OT_load_avatar,
    STITCHER_OT_show_avatar, STITCHER_OT_fabric_preset, STITCHER_PT_simulate, STITCHER_PT_fabric,
)


def register():
    safe_register_classes(classes)
    bpy.types.Material.stitcher_fabric = bpy.props.PointerProperty(type=STITCHER_Fabric)
    bpy.types.Scene.stitcher_sim = bpy.props.PointerProperty(type=STITCHER_Simulation)


def unregister():
    active = STITCHER_OT_simulate.active
    if active is not None:
        active.quit = True
        STITCHER_OT_simulate.active = None
    for owner, name in ((bpy.types.Material, "stitcher_fabric"), (bpy.types.Scene, "stitcher_sim")):
        if hasattr(owner, name):
            delattr(owner, name)
    safe_unregister_classes(classes)
