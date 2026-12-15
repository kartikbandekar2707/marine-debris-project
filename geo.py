"""Real world coastlines (Natural Earth 1:10m land polygons, public domain) turned into land/sea masks.
Works offline for any place on Earth: the polygons ship in data/ne_10m_land.geojson."""
import gzip, json, math, os
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ne_10m_land.geojson")
_POLYS = None


def _load():
    global _POLYS
    if _POLYS is None:
        with gzip.open(_PATH + ".gz", "rt", encoding="utf-8") as fh:
            gj = json.load(fh)
        out = []
        for ft in gj["features"]:
            g = ft["geometry"]
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            for rings in polys:
                arrs = [np.asarray(r, dtype=float)[:, :2] for r in rings]
                e = arrs[0]
                out.append(((e[:, 0].min(), e[:, 1].min(), e[:, 0].max(), e[:, 1].max()), arrs))
        _POLYS = out
    return _POLYS


@lru_cache(maxsize=16)
def land_mask(bbox, h, w):
    """Boolean array (h, w): True where the pixel is land. bbox = (west, south, east, north)."""
    W, S, E, N = bbox
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    sx, sy = (w - 1) / (E - W), (h - 1) / (N - S)
    hits = [rings for (x0, y0, x1, y1), rings in _load() if not (x1 < W or x0 > E or y1 < S or y0 > N)]
    for rings in hits:                     # land first
        r = rings[0]
        d.polygon(np.column_stack([(r[:, 0] - W) * sx, (N - r[:, 1]) * sy]).ravel().tolist(), fill=255)
    for rings in hits:                     # then lakes / holes
        for r in rings[1:]:
            d.polygon(np.column_stack([(r[:, 0] - W) * sx, (N - r[:, 1]) * sy]).ravel().tolist(), fill=0)
    m = np.asarray(img) > 0
    m.setflags(write=False)
    return m


class LandGrid:
    """Fast 'is this lat/lon land?' lookup for drifting particles. Outside the grid counts as open water."""
    def __init__(self, bbox, h=800, w=800):
        self.bbox, self.h, self.w = bbox, h, w
        self.m = land_mask(bbox, h, w)

    def __call__(self, lat, lon):
        W, S, E, N = self.bbox
        r = np.floor((N - np.asarray(lat)) / (N - S) * (self.h - 1) + .5).astype(int)
        c = np.floor((np.asarray(lon) - W) / (E - W) * (self.w - 1) + .5).astype(int)
        ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
        out = np.zeros(r.shape, bool)
        out[ok] = self.m[r[ok], c[ok]]
        return out


def bbox_around(lat, lon, span_km):
    """Square-ish ground box of span_km x span_km centred on lat/lon -> (west, south, east, north)."""
    dlat = span_km / 111.0 / 2
    dlon = span_km / (111.0 * max(.2, math.cos(math.radians(lat)))) / 2
    return (max(-180.0, lon - dlon), max(-89.5, lat - dlat), min(180.0, lon + dlon), min(89.5, lat + dlat))


def _nearest_water(self, lat, lon, max_km=8.0):
    """Centre (lat, lon) of the nearest water cell of this grid within max_km, or None."""
    W, S, E, N = self.bbox
    r0 = int(round((N - lat) / (N - S) * (self.h - 1))); c0 = int(round((lon - W) / (E - W) * (self.w - 1)))
    cell_km = min((N - S) * 111.0 / self.h, (E - W) * 111.0 * math.cos(math.radians(lat)) / self.w)
    R = max(1, int(max_km / max(cell_km, 1e-6)))
    r1, r2, c1, c2 = max(0, r0 - R), min(self.h, r0 + R + 1), max(0, c0 - R), min(self.w, c0 + R + 1)
    if r1 >= r2 or c1 >= c2: return None
    sub = ~self.m[r1:r2, c1:c2]
    if not sub.any(): return None
    rr, cc = np.nonzero(sub); d = (rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2; k = int(d.argmin())
    if math.sqrt(d[k]) > R: return None
    row, col = rr[k] + r1, cc[k] + c1
    return (N - (N - S) * row / (self.h - 1), W + (E - W) * col / (self.w - 1))


LandGrid.nearest_water = _nearest_water
