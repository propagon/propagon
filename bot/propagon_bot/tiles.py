"""Buildings from the map tiles of OpenFreeMap: a free service for any number of requests, without a key.

The public Overpass servers often refuse shared cloud addresses, so a bot cannot rely on them. A tile covers one to two
kilometres, so the server does not learn the place either. The buildings come out in the format of an Overpass answer,
which :func:`propagon.from_osm` reads."""
from __future__ import annotations

import gzip
import json
import math
import urllib.request

INDEX = "https://tiles.openfreemap.org/planet"
ZOOM = 14                                                                   # the finest tiles, 0.1 to 0.6 m per unit
UNKNOWN = 5.0                                                               # what the tiles say when no height is mapped


def _get(url: str, limit=20_000_000) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "propagon-bot"}), timeout=25) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("the map tile is too large")
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def _varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 127) << s
        if c < 128:
            return v, i
        s += 7


def _fields(b):
    """(number, value) of a protobuf message; a value is an int or bytes."""
    i = 0
    while i < len(b):
        k, i = _varint(b, i)
        if k & 7 == 0:
            v, i = _varint(b, i)
        else:
            n, i = _varint(b, i) if k & 7 == 2 else ({1: 8, 5: 4}[k & 7], i)
            v, i = b[i:i + n], i + n
        yield k >> 3, v


def _packed(b):
    out, i = [], 0
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def _value(b):
    """A number or flag of a tag; text gives None."""
    import struct
    for n, v in _fields(b):
        if n in (2, 3):
            return struct.unpack("<f" if n == 2 else "<d", v)[0]
        if n in (4, 5, 7):
            return v
        if n == 6:
            return (v >> 1) ^ -(v & 1)
    return None


def _rings(geometry):
    x = y = i = 0
    ring = []
    while i < len(geometry):
        op, n = geometry[i] & 7, geometry[i] >> 3
        i += 1
        if op == 7:
            yield ring
            continue
        for _ in range(n):
            a, b = geometry[i:i + 2]
            x, y, i = x + ((a >> 1) ^ -(a & 1)), y + ((b >> 1) ^ -(b & 1)), i + 2
            ring = [(x, y)] if op == 1 else ring + [(x, y)]


def _area(r):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(r, r[1:] + r[:1])) / 2


def _clip(ring, size):
    """The part of a ring inside its tile; the rest is in the next tile too."""
    for k, edge, sign in ((0, 0, 1), (0, size, -1), (1, 0, 1), (1, size, -1)):
        out = []
        for a, b in zip(ring[-1:] + ring[:-1], ring):
            da, db = sign * (a[k] - edge), sign * (b[k] - edge)
            if (da < 0) != (db < 0):
                t = da / (da - db)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if db >= 0:
                out.append(b)
        ring = out
        if len(ring) < 3:
            return []
    return ring


def buildings(tile: bytes):
    """(outer ring, height, lower edge) of every building in a tile; the ring runs from 0 to 1."""
    for n, layer in _fields(tile):
        if n != 3:
            continue
        name, keys, values, features, size = b"", [], [], [], 4096
        for k, v in _fields(layer):
            if k == 1:
                name = v
            elif k == 2:
                features.append(v)
            elif k == 3:
                keys.append(v.decode())
            elif k == 4:
                values.append(v)
            elif k == 5:
                size = v
        if name != b"building":
            continue
        values = [_value(v) for v in values]
        for f in features:
            got = dict(_fields(f))
            if got.get(3) != 3 or 4 not in got:                             # not a polygon
                continue
            t = _packed(got.get(2, b""))
            tags = {keys[a]: values[b] for a, b in zip(t[::2], t[1::2])}
            if tags.get("hide_3d"):                                         # its parts are in the tile as well
                continue
            for ring in _rings(_packed(got[4])):
                if len(ring) >= 3 and _area(ring) > 0:                      # negative: a courtyard
                    ring = _clip(ring, size)
                    if ring:
                        yield ([(x / size, y / size) for x, y in ring], tags.get("render_height") or UNKNOWN,
                               tags.get("render_min_height") or 0)


def fetch(lat: float, lon: float, radius: float, index: str = INDEX) -> str:
    """The buildings within ``radius`` metres (a square) as the text of an Overpass answer."""
    address = json.loads(_get(index))["tiles"][0]
    if not address.startswith(("https://", index.split("/planet")[0] + "/")):
        raise ValueError("the map index names an unexpected address")
    n = 2 ** ZOOM
    dy = radius / 111_320
    dx = dy / math.cos(math.radians(lat))

    def spot(la, lo):
        return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n

    (x0, y0), (x1, y1) = spot(lat + dy, lon - dx), spot(lat - dy, lon + dx)
    out = []
    for ty in range(max(0, math.floor(y0)), min(n - 1, math.floor(y1)) + 1):
        for tx in range(math.floor(x0), math.floor(x1) + 1):
            url = address.replace("{z}", str(ZOOM)).replace("{x}", str(tx % n)).replace("{y}", str(ty))
            for ring, height, low in buildings(_get(url)):
                xs, ys = [tx + p[0] for p in ring], [ty + p[1] for p in ring]
                if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
                    continue
                tags = {"building": "yes"}
                if height != UNKNOWN:
                    tags["height"] = f"{height:g}"
                if low:
                    tags["min_height"] = f"{low:g}"
                shape = [dict(lat=math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), lon=x / n * 360 - 180)
                         for x, y in zip(xs, ys)]
                out.append(dict(type="way", id=len(out) + 1, nodes=[], tags=tags, geometry=shape + shape[:1]))
    return json.dumps(dict(elements=out))
