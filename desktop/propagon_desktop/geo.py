"""Coverage maps for other software: a KMZ for Google Earth and GeoTIFFs for GIS programs."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, TiffImagePlugin

from propagon.scene import latlon_from_enu

RAMP = np.array([[22, 26, 58], [38, 76, 150], [33, 138, 170], [98, 196, 130], [250, 240, 150]], float)     # as in ui/map.js
LAYERS = {"power": ("Received power", "dBm"), "sinr": ("Signal to interference and noise", "dB")}
NODATA = -9999.0


def colors(t) -> np.ndarray:
    t = np.clip(t, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    return np.round(RAMP[i] + (RAMP[i + 1] - RAMP[i]) * (t - i)[..., None]).astype(np.uint8)


def box(x, y, origin) -> tuple:
    """(south, west, north, east) of the outer edges of the cells in degrees. A map of a few kilometres
    is so small that its cells are rectangles in degrees too, to within centimetres."""
    hx, hy = (x[-1] - x[0]) / (len(x) - 1) / 2, (y[-1] - y[0]) / (len(y) - 1) / 2
    mx, my = (x[0] + x[-1]) / 2, (y[0] + y[-1]) / 2
    lat, _ = latlon_from_enu(np.array([mx, mx]), np.array([y[0] - hy, y[-1] + hy]), origin)
    _, lon = latlon_from_enu(np.array([x[0] - hx, x[-1] + hx]), np.array([my, my]), origin)
    return float(lat[0]), float(lon[0]), float(lat[1]), float(lon[1])


def geotiff(path, z, edges) -> None:
    """``z`` (rows from the south) as 32-bit numbers in latitude and longitude (EPSG:4326)."""
    s, w, n, e = edges
    a = np.where(np.isfinite(z), z, NODATA).astype(np.float32)[::-1]
    t = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, kind, value in ((33550, 12, ((e - w) / a.shape[1], (n - s) / a.shape[0], 0.0)),     # size of a pixel
                             (33922, 12, (0.0, 0.0, 0.0, w, n, 0.0)),                            # its north-west corner
                             (34735, 3, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)),
                             (42113, 2, f"{NODATA:g}")):
        t.tagtype[tag] = kind
        t[tag] = value
    Image.fromarray(a).save(path, "TIFF", tiffinfo=t)


def _png(img) -> bytes:
    f = io.BytesIO()
    img.save(f, "PNG")
    return f.getvalue()


def _legend(lo, hi, unit) -> bytes:
    img = Image.new("RGB", (280, 62), (16, 19, 23))
    d = ImageDraw.Draw(img)
    img.paste(Image.fromarray(np.repeat(colors(np.linspace(0, 1, 256))[None], 14, 0)), (12, 12))
    d.text((12, 34), f"{lo:.0f}", fill=(242, 244, 247))
    right = f"{hi:.0f} {unit}"
    d.text((268 - d.textlength(right), 34), right, fill=(242, 244, 247))
    return _png(img)


def kmz(path, layers: dict, edges, masts, credit="") -> None:
    """``layers``: key -> values (rows from the south); ``masts``: (name, latitude, longitude, height in metres)."""
    s, w, n, e = edges
    files, body = {}, []
    for k, z in layers.items():
        ok = np.isfinite(z)
        if not ok.any():
            continue
        lo, hi = np.percentile(z[ok], [2, 98])
        hi = max(hi, lo + 1)
        rgba = np.dstack([colors(np.where(ok, z - lo, 0) / (hi - lo)), np.where(ok, 200, 0).astype(np.uint8)])[::-1]
        big = max(1, round(1200 / max(rgba.shape[:2])))                  # Google Earth blurs small pictures
        files[f"{k}.png"] = _png(Image.fromarray(np.repeat(np.repeat(rgba, big, 0), big, 1)))
        files[f"{k}_legend.png"] = _legend(lo, hi, LAYERS[k][1])
        on = int(not body)
        body.append(f"""<Folder><name>{LAYERS[k][0]}</name><visibility>{on}</visibility>
<GroundOverlay><name>{LAYERS[k][0]}</name><visibility>{on}</visibility><Icon><href>{k}.png</href></Icon><LatLonBox><north>{n:.9f}</north><south>{s:.9f}</south><east>{e:.9f}</east><west>{w:.9f}</west></LatLonBox></GroundOverlay>
<ScreenOverlay><name>Scale</name><visibility>{on}</visibility><Icon><href>{k}_legend.png</href></Icon><overlayXY x="0" y="0" xunits="fraction" yunits="fraction"/><screenXY x="20" y="40" xunits="pixels" yunits="pixels"/></ScreenOverlay></Folder>""")
    points = "".join(f"<Placemark><name>{escape(name)}</name><Point><extrude>1</extrude><altitudeMode>relativeToGround</altitudeMode>"
                     f"<coordinates>{lon:.9f},{lat:.9f},{h:.1f}</coordinates></Point></Placemark>" for name, lat, lon, h in masts)
    doc = (f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Propagon coverage map</name>'
           f"<description>{escape(credit)}</description><Folder><name>Transmitters</name>{points}</Folder>{''.join(body)}</Document></kml>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("doc.kml", doc)
        for name, data in files.items():
            f.writestr(name, data)


def export(folder, cover, transmitters, origin, credit="") -> list[str]:
    """Write the maps of ``cover`` (a ``propagon.coverage.CoverageMap``) into ``folder``; the names of the files."""
    x, y = np.asarray(cover.x, float), np.asarray(cover.y, float)
    if len(x) < 2 or len(y) < 2:
        return []
    layers = {"power": np.asarray(cover.best_rx_dbm, float), "sinr": np.asarray(cover.sinr_db, float)}
    edges, folder, names = box(x, y, origin), Path(folder), []
    masts = []
    for k, t in enumerate(transmitters):
        a, b, h = t["position"]
        lat, lon = latlon_from_enu(np.array([float(a)]), np.array([float(b)]), origin)
        masts.append((f"TX{k + 1}", float(lat[0]), float(lon[0]), float(h)))
    kmz(folder / "coverage.kmz", layers, edges, masts, credit)
    names.append("coverage.kmz")
    for k, z in layers.items():
        geotiff(folder / f"coverage_{k}.tif", z, edges)
        names.append(f"coverage_{k}.tif")
    return names
