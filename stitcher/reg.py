"""Class registration that survives half-finished earlier attempts."""

import bpy


def _drop_registered(cls):
    """Unregister whatever class currently holds this class's name."""
    old = getattr(bpy.types, cls.__name__, None)
    for candidate in (old, cls):
        if candidate is None:
            continue
        try:
            bpy.utils.unregister_class(candidate)
        except Exception:
            pass


def safe_register_classes(classes):
    for cls in classes:
        try:
            bpy.utils.register_class(cls)
        except Exception:
            # Left over from an earlier enable: clear it and try once more.
            # A second failure is a real error and must be seen.
            _drop_registered(cls)
            bpy.utils.register_class(cls)


def safe_unregister_classes(classes):
    for cls in reversed(tuple(classes)):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
