"""Cloth simulation: ``pieces`` makes a light copy of the garment, ``solver``
moves it, and ``pieces.Garment.dress`` moves the real mesh along with it.
Nothing in here uses ``bpy``, so it can all run in a background thread."""
