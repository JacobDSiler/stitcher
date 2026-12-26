"""Reader for the tagged tree inside MD/CLO garment files (.pac).

Every map is: a count, the length of each key, the type of each value, the
size of each value, then the keys and values themselves. Everything has a
size, so unknown fields can be stepped over, and nothing is decoded until it
is asked for. Does not use ``bpy``.
"""

import struct

BOOL, INT, UINT, FLOAT = 0x01, 0x04, 0x05, 0x06
BYTES, LIST, ARRAY, MAP = 0x0F, 0x14, 0x15, 0x16
_NUMBERS = {INT: "<i", UINT: "<I", FLOAT: "<f"}


class Map:
    """Read-only and dict-like. ``get`` returns None for missing fields."""

    def __init__(self, data, start):
        self.data, self.start = data, start
        n = data[start]
        lengths = data[start + 1 : start + 1 + n]
        types = data[start + 1 + n : start + 1 + 2 * n]
        sizes = struct.unpack_from(f"<{n}I", data, start + 1 + 2 * n)
        at = start + 1 + 6 * n
        self.fields = {}
        for length, kind, size in zip(lengths, types, sizes):
            key = data[at : at + length].decode("latin1")
            self.fields[key] = (kind, at + length, size)
            at += length + size
        self.end = at
        if at > len(data):
            raise ValueError("field runs past the end of the file")

    def __contains__(self, key):
        return key in self.fields

    def keys(self):
        return self.fields.keys()

    def __getitem__(self, key):
        return decode(self.data, *self.fields[key])

    def get(self, key, default=None):
        return self[key] if key in self.fields else default

    def raw(self, key):
        """(start, size) of a value's bytes."""
        _kind, at, size = self.fields[key]
        return at, size

    def text(self, key):
        """A string field, preferring the UTF-8 copy newer files keep."""
        for name in (key + "UTF8", key):
            if name in self.fields:
                at, size = self.raw(name)
                value = self.data[at : at + size]
                try:
                    return value.decode("utf-8")
                except UnicodeDecodeError:
                    return value.decode("latin1")
        return ""


class List:
    """Items are decoded one at a time, as they are reached."""

    def __init__(self, data, start):
        self.data = data
        self.count = struct.unpack_from("<I", data, start)[0]
        self.items = []
        if not self.count:
            return
        self.kind = data[start + 4]
        sizes = struct.unpack_from(f"<{self.count}I", data, start + 5)
        at = start + 5 + 4 * self.count
        for size in sizes:
            self.items.append((self.kind, at, size))
            at += size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return decode(self.data, *self.items[index])

    def __iter__(self):
        return (decode(self.data, *item) for item in self.items)


def decode(data, kind, at, size):
    if kind == BOOL:
        return bool(data[at])
    if kind in _NUMBERS:
        return struct.unpack_from(_NUMBERS[kind], data, at)[0]
    if kind == BYTES:
        return data[at : at + size]
    if kind == MAP:
        return Map(data, at) if size else None
    if kind == LIST:
        return List(data, at)
    if kind == ARRAY:
        count = struct.unpack_from("<I", data, at)[0]
        inner = data[at + 4] if count else 0
        if inner in _NUMBERS:
            return struct.unpack_from(f"<{count}{_NUMBERS[inner][1]}", data, at + 5)
        return data[at + 5 : at + size]
    if size and size % 4 == 0:  # vectors and matrices
        return struct.unpack_from(f"<{size // 4}f", data, at)
    return data[at : at + size]


def parse(data):
    return Map(data, 0)
