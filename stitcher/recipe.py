"""How the user wants garments made: kept beside Blender's own preferences, so the
one-button import does the same tomorrow, in any file.

``Scene``-free on purpose: these are habits, not a part of one project.
"""

import json
import os

import bpy

_busy = [False]
BUILT_IN = {
    "Quick Look": dict(polycount="GAME", density="NONE", quality="PREVIEW", add_thick=False, export="NONE"),
    "Game Garment": dict(polycount="GAME", density="AUTO", quality="GAME", add_thick=True, edge="SOFT", export="NONE"),
    "Hero Close-up": dict(polycount="HERO", density="POSES", quality="HERO", add_thick=True, edge="HEM",
                          export="NONE"),
}


def path():
    folder = os.environ.get("STITCHER_SETTINGS") or os.path.join(bpy.utils.user_resource("CONFIG"), "stitcher")
    return os.path.join(folder, "game_asset_settings.json")


def _read():
    try:
        with open(path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(data):
    try:
        os.makedirs(os.path.dirname(path()), exist_ok=True)
        with open(path() + ".new", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(path() + ".new", path())
    except OSError as error:
        print("Stitcher could not keep its settings:", error)


def values(settings):
    out = {}
    for name in type(settings).NAMES:
        value = getattr(settings, name)
        out[name] = sorted(value) if isinstance(value, set) else value
    return out


def put(settings, new):
    """Set what is known; a file from another version may hold other things."""
    was, _busy[0] = _busy[0], True
    try:
        for name, value in new.items():
            if name in type(settings).NAMES:
                try:
                    setattr(settings, name, set(value) if isinstance(value, list) else value)
                except (TypeError, ValueError):
                    pass
    finally:
        _busy[0] = was


def current():
    return bpy.context.window_manager.stitcher_recipe


def keep(_self=None, _context=None):
    """Runs on every change in the panel."""
    if _busy[0]:
        return
    data = _read()
    data["now"] = values(current())
    _write(data)


def restore():
    put(current(), _read().get("now", {}))


def saved():
    """Named settings: ours first, then the user's."""
    return {**BUILT_IN, **{k: v for k, v in _read().get("saved", {}).items() if isinstance(v, dict)}}


def save_as(name):
    data = _read()
    data.setdefault("saved", {})[name] = values(current())
    _write(data)


def forget(name):
    data = _read()
    if data.get("saved", {}).pop(name, None) is None:
        return False
    _write(data)
    return True


@bpy.app.handlers.persistent
def _loaded(*_args):
    restore()


def _soon():
    try:
        restore()
    except AttributeError:
        return None
    return None


def register():
    bpy.app.handlers.load_post.append(_loaded)
    if bpy.app.background:
        return
    bpy.app.timers.register(_soon, first_interval=0.1)  # there is no window manager yet while add-ons start


def unregister():
    if bpy.app.timers.is_registered(_soon):
        bpy.app.timers.unregister(_soon)
    for h in [h for h in bpy.app.handlers.load_post if h.__name__ == "_loaded" and h.__module__ == __name__]:
        bpy.app.handlers.load_post.remove(h)
