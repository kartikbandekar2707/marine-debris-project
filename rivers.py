"""Rivers: real river lines (OpenStreetMap when online, Natural Earth when offline), river masks for the scene,
downstream routes for drifting debris, river mouths."""
import gzip, json, math, os, unicodedata
from functools import lru_cache
import numpy as np, requests
from PIL import Image, ImageDraw

_NE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ne_10m_rivers.geojson")
UA = {"User-Agent": "FloatingPlasticWatch/2.0 (college project; contact: %s)" % os.environ.get("CONTACT_EMAIL", "set CONTACT_EMAIL")}
WIDTH = {0: 1200, 1: 900, 2: 700, 3: 550, 4: 420, 5: 320, 6: 240, 7: 180, 8: 140, 9: 120, 10: 100, 11: 90, 12: 80}  # assumed channel width (m) by Natural Earth rank
_NE_LINES = None


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower().strip()
    for w in (" river", " nadi", " rio", " fleuve"):
        s = s.replace(w, "")
    return s.strip()


def _load_ne():
    global _NE_LINES
    if _NE_LINES is None:
        out = []
        try:
            with gzip.open(_NE + ".gz", "rt", encoding="utf-8") as fh: gj = json.load(fh)
        except OSError:
            gj = {"features": []}
        for ft in gj["features"]:
            p = ft["properties"]; g = ft["geometry"]
            name = p.get("name") or p.get("name_en"); rank = int(p.get("scalerank") or 8)
            keys = {norm(p.get(k)) for k in ("name", "name_en")} | {norm(x) for x in str(p.get("name_alt") or "").replace(",", ";").split(";")}
            keys.discard("")
            for c in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
                a = np.asarray(c, float)[:, :2]
                if len(a) >= 2: out.append(dict(name=name, key=norm(name), keys=keys, rank=rank, pts=a))   # digitised source -> mouth
        _NE_LINES = out
    return _NE_LINES


def fetch_osm(bbox):
    """River ways from OpenStreetMap (Overpass API). OSM draws rivers in the flow direction. None if offline."""
    W, S, E, N = bbox
    try:
        r = requests.post("https://overpass-api.de/api/interpreter", headers=UA, timeout=20,
                          data={"data": f'[out:json][timeout:15];way["waterway"="river"]({S},{W},{N},{E});out geom tags;'})
        els = r.json()["elements"]
    except Exception:
        return None
    out = []
    for e in els[:500]:
        g = e.get("geometry") or []
        if len(g) < 2: continue
        t = e.get("tags", {}); name = t.get("name:en") or t.get("name")
        try: wd = float(str(t.get("width", "")).split()[0])
        except Exception: wd = 0
        out.append(dict(name=name, key=norm(name), rank=6, width=wd or None, pts=np.array([[q["lon"], q["lat"]] for q in g], float)))
    return out or None


def _clip(lines, bbox, margin):
    """Keep the parts of each line inside the (enlarged) box."""
    W, S, E, N = bbox; mx, my = (E - W) * margin, (N - S) * margin
    res = []
    for l in lines:
        p = l["pts"]
        inside = (p[:, 0] >= W - mx) & (p[:, 0] <= E + mx) & (p[:, 1] >= S - my) & (p[:, 1] <= N + my)
        if not inside.any(): continue
        idx = np.nonzero(inside)[0]; start = idx[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b != a + 1:
                if a - start >= 1: res.append(dict(l, pts=p[start:a + 1]))
                start = b
        if idx[-1] - start >= 1: res.append(dict(l, pts=p[start:idx[-1] + 1]))
    return res


@lru_cache(maxsize=16)
def get_rivers(bbox, use_osm=True):
    """List of river segments in/near bbox: dict(id, name, rank, width_m, pts (lon, lat) downstream)."""
    osm = fetch_osm(bbox) if use_osm else None
    W, S, E, N = bbox
    src = osm if osm else [l for l in _load_ne() if not (l["pts"][:, 0].max() < W - 1 or l["pts"][:, 0].min() > E + 1 or l["pts"][:, 1].max() < S - 1 or l["pts"][:, 1].min() > N + 1)]
    segs = _clip(src, bbox, .5)
    out = []
    for l in segs:
        p = l["pts"]; km = float(np.sum(np.hypot(np.diff(p[:, 1]) * 111, np.diff(p[:, 0]) * 111 * math.cos(math.radians(p[:, 1].mean())))))
        if km < 1.5: continue
        out.append(dict(name=l["name"] or "Unnamed river", key=l["key"], rank=l["rank"], width_m=l.get("width") or WIDTH.get(l["rank"], 120), pts=p, km=km,
                        source="OpenStreetMap" if osm else "Natural Earth"))
    out.sort(key=lambda r: -r["width_m"])
    for i, r in enumerate(out): r["id"] = i
    return out


def river_raster(rivs, bbox, h, w):
    """(mask, id grid) of river channels drawn with their widths; id = index into rivs, -1 elsewhere."""
    W, S, E, N = bbox
    pix = ((N - S) * 111000 / h + (E - W) * 111000 * math.cos(math.radians((N + S) / 2)) / w) / 2
    img = Image.new("I", (w, h), 0); d = ImageDraw.Draw(img)
    for i in sorted(range(len(rivs)), key=lambda i: rivs[i]["width_m"]):     # big rivers drawn last
        p = rivs[i]["pts"]
        xy = np.column_stack([(p[:, 0] - W) / (E - W) * (w - 1), (N - p[:, 1]) / (N - S) * (h - 1)]).ravel().tolist()
        d.line(xy, fill=i + 1, width=max(1, int(round(rivs[i]["width_m"] / pix))))
    rid = np.asarray(img, dtype=np.int32) - 1
    return rid >= 0, rid


def route_down(rivs, ri, lat, lon, tol=.012):
    """Downstream path from (lat, lon) on river ri, following connected segments. -> (lat, lon, cum_m)."""
    r = rivs[ri]; p = r["pts"]; k0 = math.cos(math.radians(lat))
    k = int(np.argmin(((p[:, 0] - lon) * k0) ** 2 + (p[:, 1] - lat) ** 2))
    path = [[lon, lat]] + p[k:].tolist(); seen = {ri}
    while True:
        end = path[-1]; best, bd = None, tol
        for j, q in enumerate(rivs):
            if j in seen or (q["key"] and r["key"] and q["key"] != r["key"]): continue
            d = math.hypot((q["pts"][0, 0] - end[0]) * k0, q["pts"][0, 1] - end[1])
            if d < bd: best, bd = j, d
        if best is None: break
        seen.add(best); path += rivs[best]["pts"].tolist()
    a = np.asarray(path)
    seg = np.hypot(np.diff(a[:, 1]) * 111000, np.diff(a[:, 0]) * 111000 * k0)
    return a[:, 1], a[:, 0], np.concatenate([[0], np.cumsum(seg)])


def mouths(rivs, grid, tol=.012):
    """River systems by name with their mouth: terminal segment ends that touch the sea. -> list of dicts."""
    starts = [(q["pts"][0], q["key"]) for q in rivs]; groups = {}
    for r in rivs:
        e = r["pts"][-1]
        connected = any(math.hypot(s[0] - e[0], s[1] - e[1]) < tol and (not k or not r["key"] or k == r["key"]) for s, k in starts if s is not r["pts"][0])
        g = groups.setdefault(r["name"], dict(name=r["name"], lines=[], width_m=r["width_m"], mouth=None, exit=None, km=0.0))
        g["lines"].append([[round(float(y), 4), round(float(x), 4)] for x, y in r["pts"][::max(1, len(r["pts"]) // 60)]] + [[round(float(r["pts"][-1][1]), 4), round(float(r["pts"][-1][0]), 4)]])
        g["width_m"] = max(g["width_m"], r["width_m"]); g["km"] += r["km"]
        if not connected and g["mouth"] is None:
            wpt = grid.nearest_water(float(e[1]), float(e[0]), 4.0) if grid is not None else None
            if wpt is not None: g["mouth"] = [round(float(e[1]), 4), round(float(e[0]), 4)]; g["exit"] = [round(float(wpt[0]), 4), round(float(wpt[1]), 4)]
    return sorted(groups.values(), key=lambda g: -g["km"])


def find_river(name):
    """Mouth (lat, lng) of a river from the bundled Natural Earth data, or None."""
    from geo import land_mask
    k = norm(name)
    if not k: return None
    segs = [l for l in _load_ne() if k in l["keys"]]
    if not segs: return None
    ends = [l["pts"][-1] for l in segs]; firsts = [l["pts"][0] for l in segs]
    term = [e for e in ends if not any(math.hypot(f[0] - e[0], f[1] - e[1]) < .012 for f in firsts)] or ends
    best, bs = None, -1
    for e in term:
        m = land_mask((e[0] - .15, e[1] - .15, e[0] + .15, e[1] + .15), 24, 24); sc = float((~m).mean())
        if sc > bs: best, bs = e, sc
    return dict(lat=float(best[1]), lng=float(best[0]), name=segs[0]["name"])
