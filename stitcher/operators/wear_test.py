"""Simulate Poses: see what the garment does on a moving body, and plan the retopo by it."""

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, IntProperty
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .. import deform, drape, drawing, jobs
from ..cloth import poses, rig
from ..reg import safe_register_classes, safe_unregister_classes
from .add_mannequin import skeleton_of
from .deform_density import write_need
from .simulate import STITCHER_OT_simulate, Session, Stop


def source_of(obj):
    """The garment itself, also when its retopo is selected."""
    return bpy.data.objects.get(obj.get("stitcher_source", "")) or obj


def _armatures(objects):
    """The rigs that move these meshes."""
    out = []
    for o in objects:
        found = [m.object for m in o.modifiers if m.type == "ARMATURE" and m.object is not None]
        above = o.parent
        while above is not None:
            if above.type == "ARMATURE":
                found.append(above)
            above = above.parent
        out += [a for a in found if a not in out]
    return out


def _animated(thing):
    data = getattr(thing, "animation_data", None)
    return data is not None and (data.action is not None or len(data.nla_tracks) > 0 or len(data.drivers) > 0)


def rigs(scene):
    """Has the avatar a rig or an animation of its own?"""
    objects = drape.body_objects(scene)
    return bool(_armatures(objects)) or has_animation(objects)


def has_animation(objects):
    for o in objects:
        if any(m.type in {"MESH_SEQUENCE_CACHE", "MESH_CACHE"} for m in o.modifiers):
            return True
        if o.data.shape_keys is not None and _animated(o.data.shape_keys):
            return True
        above = o
        while above is not None:
            if _animated(above):
                return True
            above = above.parent
    return any(_animated(a) for a in _armatures(objects))


def _painted(objects, counts):
    """The rig as numbers: weights per point and deforming bone, the bones' names and
    parents, and where they start now, in the world. None without a rig."""
    bones, rows = [], []
    base = 0
    for o, count in zip(objects, counts):
        rig = next((m.object for m in o.modifiers if m.type == "ARMATURE" and m.object is not None), None)
        if rig is not None and count == len(o.data.vertices):
            number = {}
            for group in o.vertex_groups:
                bone = rig.data.bones.get(group.name)
                if bone is not None and bone.use_deform:
                    if (rig, bone.name) not in bones:
                        bones.append((rig, bone.name))
                    number[group.index] = bones.index((rig, bone.name))
            rows += [(base + v.index, number[g.group], g.weight)
                     for v in o.data.vertices for g in v.groups if g.group in number and g.weight > 0]
        base += count
    if not rows:
        return None
    rows = np.array(rows)
    weight = np.zeros((base, len(bones)))
    weight[rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64)] = rows[:, 2]
    parents, heads = [], []
    for rig, name in bones:
        above = rig.data.bones[name].parent
        while above is not None and (rig, above.name) not in bones:
            above = above.parent
        parents.append(-1 if above is None else bones.index((rig, above.name)))
        posed = rig.pose.bones[name] if rig.data.pose_position == "POSE" else None
        head = posed.head if posed is not None else rig.data.bones[name].head_local
        heads.append(rig.matrix_world @ head)
    return weight, [name for _rig, name in bones], parents, np.array(heads, float)


FAR = 0.1  # a garment is worn if some of it, a waistband say, is nearer than this


def _sits(cloth, body):
    """How badly cloth fits on a body: how much of it is sunk into it, or off it. Not how
    far, or a wide skirt would drown out the sleeves. And how near its nearest part is."""
    verts, tris = body
    tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
    pick = cloth[np.random.default_rng(0).choice(len(cloth), min(4000, len(cloth)), replace=False)]
    far = np.empty(len(pick))
    for i, p in enumerate(pick.tolist()):
        place, normal, _row, away = tree.find_nearest(p)
        far[i] = away if (Vector(p) - place).dot(normal) >= 0 else -away
    return (far < -0.004).mean() + 0.3 * (far > 0.03).mean(), float(np.percentile(np.abs(far), 2))


class _Stage:
    """The avatar while the test runs: read frame by frame, and put back afterwards."""

    def __init__(self, scene):
        self.scene = scene
        self.objects = drape.body_objects(scene)
        self.frame = scene.frame_current, scene.frame_subframe
        self.hidden = [o for o in self.objects if o.hide_get()]
        for o in self.hidden:  # Blender does not work out what is hidden
            o.hide_set(False)
        self.preview = None
        self.plain = None
        bpy.context.view_layer.update()

    def read(self, frame=None):
        if frame is not None:
            self.scene.frame_set(int(frame))
        return drape.body_parts(self.scene)

    def worn(self, cloth):
        """The body as the garment was fitted to it: as it stands now, in the rest pose of
        its rig, or either of those where the animation starts, since a character that walks
        leaves its clothes behind. Returns (body, painted rig, how near the cloth is)."""
        best = None

        def judge():
            nonlocal best
            body = self.read()
            off, near = _sits(cloth, body)
            off += near > FAR  # nothing is sunk into a body that has walked away
            if best is None or off < best[3] - 0.001:
                best = body, _painted(self.objects, self._counts()), near, off

        def both():
            judge()
            rigs_ = _armatures(self.objects)
            kept = [a.data.pose_position for a in rigs_]
            try:
                for a in rigs_:
                    a.data.pose_position = "REST"
                bpy.context.view_layer.update()
                if rigs_:
                    judge()
            finally:
                for a, was in zip(rigs_, kept):
                    a.data.pose_position = was
                bpy.context.view_layer.update()

        both()
        if has_animation(self.objects) and self.scene.frame_current != self.scene.frame_start:
            try:
                self.scene.frame_set(self.scene.frame_start)
                both()
            finally:
                self.scene.frame_set(self.frame[0], subframe=self.frame[1])
        return best[:3]

    def _counts(self):
        graph = bpy.context.evaluated_depsgraph_get()
        return [len(o.evaluated_get(graph).data.vertices) for o in self.objects]

    def moves(self):
        """Does the avatar really move in the scene's frame range?"""
        first, last = self.scene.frame_start, self.scene.frame_end
        if last <= first or not has_animation(self.objects):
            return False
        seen = [self.read(f)[0] for f in np.unique(np.linspace(first, last, 7).round())]
        self.scene.frame_set(self.frame[0], subframe=self.frame[1])
        return any(len(v) == len(seen[0]) and np.abs(v - seen[0]).max() > 0.01 for v in seen[1:])

    def show(self, points, tris):
        """A body in a pose of ours. A rig is left alone: a stand-in shows it."""
        if self.plain is None:
            o = self.objects[0]
            self.plain = (len(self.objects) == 1 and o.data.shape_keys is None and not o.modifiers
                          and len(o.data.vertices) == len(points))
            if self.plain:
                self.before = np.empty(len(points) * 3, np.float32)
                o.data.vertices.foreach_get("co", self.before)
            else:
                self.preview = bpy.data.objects.new("Stitcher Preview", drape.body_mesh("Stitcher Preview", points, tris))
                self.preview[drape.BODY] = True
                self.scene.collection.objects.link(self.preview)
                for o in self.objects:
                    o.hide_set(True)
        drape.put_back(self.objects[0] if self.plain else self.preview, points)

    def unshow(self):
        """The avatar itself again."""
        if self.preview is not None:
            mesh = self.preview.data
            bpy.data.objects.remove(self.preview)
            bpy.data.meshes.remove(mesh)
            self.preview = None
            for o in self.objects:
                o.hide_set(False)
        if self.plain:
            data = self.objects[0].data
            data.vertices.foreach_set("co", self.before)
            data.update()
        self.plain = None

    def restore(self):
        self.unshow()
        self.scene.frame_set(self.frame[0], subframe=self.frame[1])
        for o in self.hidden:
            o.hide_set(True)


class STITCHER_OT_simulate_poses(bpy.types.Operator):
    """Play the avatar's animation, or take it through everyday poses, with the garment simulated on it, and
put more quads where the cloth really bends, stretches and bunches. All is put back afterwards"""

    bl_idname = "stitcher.simulate_poses"
    bl_label = "Simulate Poses"
    bl_options = {"REGISTER"}

    distance: FloatProperty(
        name="Particle Distance (mm)", default=25, min=10, max=60, options={"SKIP_SAVE"},
        description="Smaller follows finer folds and takes longer")
    sensitivity: FloatProperty(
        name="Sensitivity", default=0.5, min=0.05, max=1.0,
        description="Higher counts more of the garment as moving a lot")
    most_frames: IntProperty(
        name="Most Frames", default=120, min=10, max=2000, options={"SKIP_SAVE"},
        description="Longer animations are sampled at this many frames")
    combine: EnumProperty(
        name="With existing", default="REPLACE", options={"SKIP_SAVE"},
        items=[("MAX", "Combine", "Keep painted or automatic density where that is higher"),
               ("REPLACE", "Replace", "Overwrite the Density group")])

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and obj is not None and obj.type == "MESH" and drape.BODY not in obj
                and STITCHER_OT_simulate.active is None and not drape.running)

    def execute(self, context):
        garment = source_of(context.active_object)
        if drape.body_parts(context.scene) is None:
            self.report({"ERROR"}, "Poses need a body to move. Under Simulation, press Woman or Man to add a mannequin")
            return {"CANCELLED"}
        if context.active_object is not garment:
            context.view_layer.objects.active = garment
        settings = context.scene.stitcher_sim
        kept, settings["distance"] = settings.distance, self.distance
        try:
            session = Session(context, garment)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            settings.distance = kept
        return jobs.start(context, "Simulate Poses", 
                          self._steps(session, self.sensitivity, self.combine, self.most_frames), self.report)

    @staticmethod
    def _steps(session, sensitivity, combine, most_frames):
        scene, name = session.scene, session.name
        drape.running.add(name)
        bpy.ops.ed.undo_push(message="Before Simulate Poses")
        garment = session.object()
        # A garment that is skinned already would be bent twice
        skinned = [m for m in garment.modifiers if m.type == "ARMATURE" and m.show_viewport]
        stage = None
        try:
            for m in skinned:
                m.show_viewport = False
            stage = _Stage(scene)
            motion = scene.stitcher_sim.motion
            frames = []
            if motion != "POSES" and stage.moves():
                first, last = scene.frame_start, scene.frame_end
                frames = np.unique(np.linspace(first, last, min(most_frames, last - first + 1)).round()).astype(int)
            elif motion == "ANIMATION":
                return {"WARNING"}, (f"The avatar does not move between frame {scene.frame_start} and "
                                     f"{scene.frame_end}. Check the frame range, or set Motion to Everyday Poses")
            everyday = motion in {"POSES", "BOTH"} or not len(frames)

            joints = skeleton_of(scene.stitcher_body) if len(stage.objects) == 1 else None
            painted = None
            if joints is not None:
                place = np.array(scene.stitcher_body.matrix_world.inverted())
            else:
                session.body, painted, near = stage.worn(session.before)
                if near > FAR:
                    return {"WARNING"}, ("The garment is not on the avatar, neither as it stands now nor in its rest pose "
                                         "nor at the first frame. Fit the garment to one of those first")
                place = rig.facing(session.body[0])

            def prepare(progress):
                session.prepare(progress)
                bodies = session.cloth.bodies

                def cloth():
                    out = session.light.cloth(True)
                    out.bodies = list(bodies)
                    out.gravity, out.layers, out.substeps, _grip = session.options
                    return out

                verts, tris = session.body
                skeleton, skin = joints, None
                if skeleton is None:
                    here = verts @ place[:3, :3].T + place[:3, 3]
                    skeleton = deform.fit_humanoid_body(here)
                    if painted is not None:
                        weight, names, parents, heads = painted
                        guess = poses._full(*deform.skin_weights(here, skeleton), len(skeleton.names))
                        skin = rig.adopt(skeleton, guess, weight, names, parents,
                                         heads @ place[:3, :3].T + place[:3, 3], here)
                return poses.WearTest(session.light, skeleton, verts, tris, cloth, place, skin)

            test = yield jobs.Work("getting ready", 0.0, 0.05, prepare)
            chosen = test.poses if everyday else []
            if not chosen and not len(frames):
                return {"WARNING"}, "None of the poses moves this garment, so there is nothing to plan"
            each = poses.MOVE + poses.SETTLE[0]
            whole = (len(frames) + poses.MOVE if len(frames) else 0) + each * len(chosen)
            done = 0

            def dressed():
                points = session.light.dress(test.cloth.particles())
                return np.where(np.isfinite(points), points, session.before)

            def work(label, function):
                return jobs.Work(label, 0.05 + 0.9 * min(done / whole, 1), 0.05 + 0.9 * min((done + 1) / whole, 1),
                                 function)

            if len(frames):
                body, _tris = stage.read(frames[0])
                if len(body) != len(session.body[0]):
                    return {"ERROR"}, "The avatar's mesh changes its number of points while it moves, so it can't be followed"
                more, started = True, False
                while more:
                    def enter(_progress, body=body, started=started):
                        if not started:
                            test.begin("the way into the animation")
                        return test.reach(body), dressed()

                    more, points = yield work(f"into frame {frames[0]}", enter)
                    started, done = True, done + 1
                    session.show(points)
                    stage.show(test.body, session.body[1])
                stage.unshow()
                # Folds change slowly; looking at every fourth frame is enough
                often = max(1, min(4, len(frames) // 3))
                for k, at in enumerate(frames):
                    # Read ahead, but let the avatar wait until its clothes are there
                    body, _tris = stage.read(at)
                    scene.frame_set(int(frames[max(k - 1, 0)]))

                    def follow(_progress, body=body, look=k % often == often - 1 or k == len(frames) - 1, at=at):
                        test.name = f"frame {at}"
                        test.follow(body)
                        if look:
                            test.finish()
                        return dressed()

                    points = yield work(f"frame {at} of {frames[-1]}", follow)
                    done += 1
                    scene.frame_set(int(at))
                    session.show(points)
                scene.frame_set(stage.frame[0], subframe=stage.frame[1])
            for k, pose in enumerate(chosen):
                more, started = True, False
                while more:
                    def frame(_progress, pose=pose, started=started):
                        if not started:
                            test.begin(f"the pose {pose['name']}")
                        going = test.step(pose)
                        if not going:
                            test.finish()
                        return going, dressed()

                    more, points = yield work(f"{pose['name']} ({k + 1} of {len(chosen)})", frame)
                    started = True
                    done = min(done + 1, whole - each * (len(chosen) - k - 1))
                    session.show(points)
                    stage.show(test.body, session.body[1])

            def map_back(_progress):
                light, mesh = session.light, session.mesh
                each = (test.result()[light.on] * light.share).sum(1)
                has = light.carried
                total = np.bincount(mesh.vertex[has], each[has], len(session.before))
                return total / np.maximum(np.bincount(mesh.vertex[has], minlength=len(session.before)), 1)

            need = yield jobs.Work("planning the retopo", 0.95, 1.0, map_back)
            flagged = write_need(session.object(), need, sensitivity=sensitivity, combine=combine)
            share = 100 * float((flagged > 0.5).mean())
            did = " and ".join(filter(None, [f"{len(frames)} frames" if len(frames) else "",
                                             f"{len(chosen)} poses" if chosen else ""]))
            return {"INFO"}, (f"{did} simulated: {share:.0f}% of the garment needs more quads. "
                              "Retopo now follows that; Paint Density shows and changes it")
        finally:
            drape.running.discard(name)
            try:
                if stage is not None:
                    stage.restore()
                for m in skinned:
                    m.show_viewport = True
                session.show(session.before)
            except (Stop, ReferenceError):
                pass
            drawing.tag_dirty()


classes = (STITCHER_OT_simulate_poses,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
