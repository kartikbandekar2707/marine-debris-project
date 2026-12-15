"""Floating marine plastic, anywhere in the world:
 - real coastlines (geo.py) + a Sentinel-2-style scene around the searched place
 - Random Forest pixel classification (6 bands + NDVI + NDWI + FDI)
 - patches split into SMALL and LARGE debris by area
 - Lagrangian drift forecast (current + 3% wind + diffusion) with beaching on the real coast."""
import base64, io, math, time, zlib
from datetime import datetime, timezone
import numpy as np, requests
from scipy import ndimage as ndi
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from PIL import Image
import rivers as RV
from geo import LandGrid, bbox_around, land_mask

CLS = ["water", "plastic", "algae", "foam", "ship", "cloud", "land"]
SIG = {  # mean reflectance: B2, B3, B4, B6, B8, B11
    "water": [.05, .06, .04, .02, .015, .005], "plastic": [.07, .08, .07, .06, .12, .04],
    "algae": [.05, .08, .05, .07, .15, .05], "foam": [.30, .30, .30, .28, .25, .10],
    "ship": [.20, .20, .20, .20, .25, .20], "cloud": [.60, .60, .60, .60, .60, .50],
    "land": [.04, .08, .04, .20, .35, .15]}
RIVER_SPEED = 0.5            # assumed downstream speed of floating debris in rivers (m/s)
DEFAULT_LARGE_HA = 30          # patches of at least this many hectares count as LARGE debris


# ---------- features + model ----------
def features(X):
    b2, b3, b4, b6, b8, b11 = X
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    fdi = b8 - (b6 + (b11 - b6) * ((832.8 - 664.6) / (1613.7 - 664.6)) * 10)  # Floating Debris Index
    return np.stack([b2, b3, b4, b6, b8, b11, ndvi, ndwi, fdi]).reshape(9, -1).T


_MODEL = None
def model():
    """Random Forest trained on spectra of each class (pure + sub-pixel mixtures with water).
    For real work, retrain on labelled data such as MARIDA (see README)."""
    global _MODEL
    if _MODEL is None:
        rng = np.random.default_rng(0); w = np.array(SIG["water"]); M = []; y = []
        for i, c in enumerate(CLS):
            n = 2500; s = np.array(SIG[c])
            f = rng.uniform(.45, 1, (n, 1)) if c in ("plastic", "algae", "foam", "ship") else \
                rng.uniform(.1, 1, (n, 1)) if c == "cloud" else 1  # thin cloud / cloud edges
            M.append(f * s + (1 - f) * w + rng.normal(0, .008, (n, 6))); y += [i] * n
        _MODEL = RandomForestClassifier(60, max_depth=14, n_jobs=-1, random_state=0).fit(features(np.vstack(M).T), y)
    return _MODEL


# ---------- input scenes ----------
def demo_scene(lat, lon, span_km=70, h=330, w=350, river=None):
    """Synthetic Sentinel-2-style scene on the REAL coastline around (lat, lon).
    The land/sea layout is real; the debris, algae, foam, ships and cloud are simulated.
    The same place always gives the same scene."""
    bbox = bbox_around(lat, lon, span_km); W, S, E, N = bbox
    rng = np.random.default_rng(zlib.crc32(f"{lat:.2f},{lon:.2f},{span_km},{river or ''}".encode()))
    land0 = land_mask(bbox, h, w)
    rivs = RV.get_rivers(bbox); rmask, rid = RV.river_raster(rivs, bbox, h, w)
    land = land0 & ~rmask; water = ~land; sea = ~land0           # rivers count as water; "sea" = real sea / estuary water
    if water.mean() < .03 and rmask.sum() < 25:
        raise ValueError("This area is almost all land and has no known river. Search a coastal town, a bay, a sea, an ocean or a river.")
    py = (N - S) / h * 111000; px = (E - W) / w * 111000 * math.cos(math.radians((N + S) / 2)); pix = (py + px) / 2
    dist = ndi.distance_transform_edt(sea) * pix if land0.any() else np.full((h, w), 1e6)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    noise = ndi.gaussian_filter(rng.random((h, w)), 2); noise = (noise - noise.min()) / np.ptp(noise)
    X = np.tile(np.array(SIG["water"])[:, None, None], (1, h, w))

    def paint(sig, f):
        nonlocal X
        X = X * (1 - f) + np.array(sig)[:, None, None] * f

    def blob(cy, cx, ry_m, rx_m, sig, gain=1.4, on_land=False):
        sy, sx = max(1.0, ry_m / pix), max(1.0, rx_m / pix)
        f = np.clip(np.exp(-((yy - cy) / sy) ** 2 - ((xx - cx) / sx) ** 2) * (.55 + .6 * noise) * gain, 0, 1)
        paint(sig, f if on_land else f * water)

    paint(SIG["land"], land.astype(float) * (.85 + .3 * noise))
    cand = np.argwhere(sea & (dist > 3 * pix) & (dist < .45 * span_km * 1000))
    if len(cand) < 20: cand = np.argwhere(sea & (dist > pix))
    if len(cand) < 20: cand = np.argwhere(sea)
    sea_ok = len(cand) >= 20
    centres = cand[rng.choice(len(cand), 5, replace=len(cand) < 5)] if sea_ok else np.zeros((0, 2), int)
    for cy, cx in centres:
        for _ in range(rng.integers(2, 4)):                    # large slicks
            blob(cy + rng.normal(0, 1500) / pix, cx + rng.normal(0, 1500) / pix,
                 rng.uniform(500, 1400), rng.uniform(1500, 3500), SIG["plastic"])
        for _ in range(rng.integers(3, 7)):                    # small scattered debris
            blob(cy + rng.normal(0, 6000) / pix, cx + rng.normal(0, 6000) / pix,
                 rng.uniform(350, 700), rng.uniform(400, 900), SIG["plastic"], 1.5)
    for _ in range(int(rng.integers(4, 7)) if sea_ok else 0):  # ghost fishing nets: long, thin, tangled lines
        cy, cx = cand[rng.integers(len(cand))]
        ang = rng.uniform(0, math.pi); L_m = rng.uniform(700, 2200); W_m = rng.uniform(100, 220)
        sl, sw = max(1.5, L_m / pix), max(.8, W_m / pix)
        u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang); v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        paint(SIG["plastic"], np.clip(np.exp(-(u / sl) ** 2 - (v / sw) ** 2) * (.7 + .5 * noise) * 1.7, 0, 1) * water)
    for cy, cx in (cand[rng.choice(len(cand), 2)] if sea_ok else []):
        blob(cy, cx, 800, 1800, SIG["algae"])
    foam = sea & (dist < 1.6 * pix) & (dist > 0)             # surf line along the real coast
    paint(SIG["foam"], foam * np.clip(.35 + 1.0 * noise, 0, 1) * .8)
    for cy, cx in (cand[rng.choice(len(cand), 3)] if sea_ok else []):
        blob(cy, cx, 700, 1600, SIG["foam"], 1.2)
    far = np.argwhere(sea & (dist > 3000))
    for cy, cx in (far[rng.choice(len(far), 4)] if len(far) else []):
        X[:, cy, cx] = SIG["ship"]
    if len(centres):
        cy, cx = centres[0]                                    # a cloud next to a slick: tests the cloud-edge filter
        blob(cy - 4500 / pix, cx + 3500 / pix, 3500, 4000, SIG["cloud"], 2.2, on_land=True)
    # ---- debris in rivers and in the estuary plume off river mouths ----
    def lblob(cy, cx, L_m, W_m, ang, gain=1.6):
        sl, sw = max(1.2, L_m / pix), max(.8, W_m / pix)
        u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang); v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        paint(SIG["plastic"], np.clip(np.exp(-(u / sl) ** 2 - (v / sw) ** 2) * (.7 + .5 * noise) * gain, 0, 1) * water)
    cnt = np.bincount(rid[rid >= 0], minlength=len(rivs)) if len(rivs) else np.zeros(0, int)
    byname = {}
    for i, r in enumerate(rivs):
        if cnt[i] >= 8: byname[r["name"]] = byname.get(r["name"], 0) + int(cnt[i])
    want = [n for n in byname if river and RV.norm(n) == RV.norm(river)]
    names = want or sorted(byname, key=lambda n: -byname[n])[:2]
    g_scene = LandGrid(bbox, h, w); mouth_info = {m["name"]: m for m in RV.mouths(rivs, g_scene)}
    for nme in names:
        target = nme in want
        for i, r in enumerate(rivs):
            if r["name"] != nme or cnt[i] < 8: continue
            p = r["pts"]; px_ = (p[:, 0] - W) / (E - W) * (w - 1); py_ = (N - p[:, 1]) / (N - S) * (h - 1)
            ins = np.nonzero((px_ >= 0) & (px_ < w - 1) & (py_ >= 0) & (py_ < h - 1))[0]
            ins = ins[ins < len(p) - 1]
            if not len(ins): continue
            for _ in range(int(rng.integers(3, 6)) if target else int(rng.integers(1, 3))):
                k = int(rng.choice(ins)); ang = math.atan2(py_[k + 1] - py_[k], px_[k + 1] - px_[k])
                lblob(py_[k], px_[k], rng.uniform(500, 1400), max(60, .4 * r["width_m"]), ang)
        m = mouth_info.get(nme)
        if m and m.get("exit") and m.get("mouth"):             # plume of plastic leaving the river mouth
            ey, ex = (N - m["exit"][0]) / (N - S) * (h - 1), (m["exit"][1] - W) / (E - W) * (w - 1)
            my_, mx_ = (N - m["mouth"][0]) / (N - S) * (h - 1), (m["mouth"][1] - W) / (E - W) * (w - 1)
            vy, vx = ey - my_, ex - mx_; nrm = math.hypot(vy, vx) or 1.0
            for _ in range(int(rng.integers(2, 4)) + (2 if target else 0)):
                d = rng.uniform(2000, 7000) / pix
                cy, cx = ey + vy / nrm * d + rng.normal(0, 1500) / pix, ex + vx / nrm * d + rng.normal(0, 1500) / pix
                blob(cy, cx, rng.uniform(450, 1100), rng.uniform(1200, 2800), SIG["plastic"])
            for _ in range(int(rng.integers(3, 6))):
                d = rng.uniform(1500, 9000) / pix
                blob(ey + vy / nrm * d + rng.normal(0, 2500) / pix, ex + vx / nrm * d + rng.normal(0, 2500) / pix, rng.uniform(350, 650), rng.uniform(400, 800), SIG["plastic"], 1.5)
    return np.clip(X + rng.normal(0, .008, X.shape), 0, 1).astype("float32"), bbox


def load_geotiff(path):
    """6-band GeoTIFF in order B2,B3,B4,B6,B8,B11 (needs `pip install rasterio`)."""
    import rasterio
    from rasterio.warp import transform_bounds
    with rasterio.open(path) as r:
        if r.count < 6:
            raise ValueError("GeoTIFF needs 6 bands in this order: B2, B3, B4, B6, B8, B11")
        s = max(1, int(math.ceil(math.sqrt(r.height * r.width / 4e6))))
        X = r.read(list(range(1, 7)), out_shape=(6, r.height // s, r.width // s)).astype("float32")
        b = transform_bounds(r.crs, "EPSG:4326", *r.bounds)
    X = np.nan_to_num(X)
    if X.max() > 2: X /= 10000.0
    return X, tuple(b)


# ---------- detection ----------
def _png(a):
    buf = io.BytesIO(); Image.fromarray(a).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def detect(X, bbox, land, large_ha=DEFAULT_LARGE_HA, min_px=2, rid=None, rivs=None):
    _, h, w = X.shape; W, S, E, N = bbox
    proba = model().predict_proba(features(X))
    pred = proba.argmax(1).reshape(h, w); pp = proba[:, CLS.index("plastic")].reshape(h, w)
    near_cloud = ndi.binary_dilation(pred == CLS.index("cloud"), iterations=3)  # cloud edges mimic plastic
    ok = (pred == CLS.index("plastic")) & ~near_cloud & ~land                    # never report plastic on land
    lab, nl = ndi.label(ok, structure=np.ones((3, 3)))
    py = (N - S) / h * 111000; px = (E - W) / w * 111000 * math.cos(math.radians((N + S) / 2))
    dist_km = ndi.distance_transform_edt(~land) * (py + px) / 2 / 1000 if land.any() else np.full((h, w), 999.)
    dist_km = np.where(land, 0, dist_km)
    patches = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        sub = lab[sl] == i; ys, xs = np.nonzero(sub)
        if len(ys) < min_px: continue
        cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
        area = int(len(ys) * py * px)
        if len(ys) > 1:  # real-world size of the patch: major / minor axis lengths (metres) from its pixel shape
            ev = np.linalg.eigvalsh(np.cov(np.vstack([ys * py, xs * px]), bias=True))
        else:
            ev = np.zeros(2)
        pv = (py * px) / 12.0   # variance of a single pixel's own extent
        length_m = 4 * math.sqrt(max(ev[1], 0) + pv); width_m = 4 * math.sqrt(max(ev[0], 0) + pv)
        rkey = None
        if rid is not None and rivs:                         # patch mostly inside a river channel?
            ids = rid[sl][sub]; ids = ids[ids >= 0]
            if len(ids) >= .5 * len(ys): rkey = int(np.bincount(ids).argmax())
        aspect = length_m / max(width_m, 1.0)               # long thin features = possible ghost fishing gear
        is_net = rkey is None and aspect >= 3.2 and length_m >= 4 * (py + px) / 2 and width_m <= 6 * (py + px) / 2   # a river channel makes everything long and thin, so no net guess there
        patches.append(dict(lat=round(N - (N - S) * cy / (h - 1), 5), lng=round(W + (E - W) * cx / (w - 1), 5),
                            area_m2=area, length_m=int(round(length_m)), width_m=int(round(width_m)), aspect=round(aspect, 1),
                            conf=round(float(pp[sl][sub].mean()), 3), px=int(len(ys)), label=i,
                            cls="net" if is_net else ("large" if area >= large_ha * 1e4 else "small"),
                            river=rivs[rkey]["name"] if rkey is not None else None, rkey=rkey,
                            d_km=0.0 if rkey is not None else round(float(dist_km[sl][sub].mean()), 1)))
    patches = sorted(patches, key=lambda p: -p["area_m2"])[:150]
    span_km = (N - S) * 111
    if patches:  # group patches into hotspot zones (DBSCAN)
        c = np.array([[p["lat"] * 111, p["lng"] * 111 * math.cos(math.radians(p["lat"]))] for p in patches])
        g = DBSCAN(eps=max(4, span_km * .14), min_samples=1).fit_predict(c)
        order = sorted(set(g), key=lambda k: -sum(p["area_m2"] for p, q in zip(patches, g) if q == k))
        for p, q in zip(patches, g): p["zone"] = chr(65 + order.index(q) % 26)
    lut = np.zeros(nl + 1, "uint8")                       # 1 = small debris pixel, 2 = large debris pixel
    for p in patches: lut[p["label"]] = {"large": 2, "small": 1, "net": 3}[p["cls"]]
    kind = lut[lab]
    for i, p in enumerate(patches): p["id"] = i; del p["label"]
    rgb = (np.clip(np.stack([X[2], X[1], X[0]], -1) * 3.5, 0, 1) ** .8 * 255).astype("uint8")
    other = np.zeros((h, w, 4), "uint8")
    for k, col in {2: (90, 200, 120, 170), 3: (255, 255, 255, 120), 4: (0, 229, 255, 235)}.items():
        other[(pred == k) & ~land] = col
    small = np.zeros((h, w, 4), "uint8"); small[kind == 1] = (255, 159, 28, 235)
    large = np.zeros((h, w, 4), "uint8"); large[kind == 2] = (255, 45, 120, 225)
    nets = np.zeros((h, w, 4), "uint8"); nets[kind == 3] = (0, 255, 190, 240)
    scene = {c: round(float((pred == i).mean() * 100), 1) for i, c in enumerate(CLS)}
    return patches, scene, dict(rgb=_png(rgb), mask=_png(other), small=_png(small), large=_png(large), nets=_png(nets)), (py, px)


# ---------- drift ----------
def forcing(lat, lon, n, n_past=120):
    """Effective drift velocity (m/s) = current + 3% of wind, hourly.
    Returns (uf, vf, up, vp, source): uf/vf for the next n hours, up/vp for the previous n_past hours
    (index 0 = one hour ago). Open-Meteo if online, otherwise a synthetic field."""
    tt = np.arange(-n_past, n)
    r = np.random.default_rng(zlib.crc32(f"{lat:.1f},{lon:.1f}".encode()))
    a = r.uniform(0, 2 * math.pi); cs = .12 + .12 * r.random(); ws = 3.5 + 3 * r.random(); wa = a + r.normal(0, .6)
    cu, cv = cs * math.sin(a) + .04 * np.sin(tt / 9), cs * math.cos(a) + .04 * np.cos(tt / 13)
    wu, wv = ws * math.sin(wa) + 1.0 * np.sin(tt / 17), ws * math.cos(wa) + .8 * np.cos(tt / 11)
    U, V = cu + .03 * wu, cv + .03 * wv
    src = "synthetic (offline fallback)"
    try:
        q = lambda url, p: requests.get(url, params=p, timeout=6).json()["hourly"]
        pd = (n_past + 23) // 24
        m = q("https://marine-api.open-meteo.com/v1/marine", dict(latitude=lat, longitude=lon, past_days=pd, forecast_days=6, timezone="UTC",
              hourly="ocean_current_velocity,ocean_current_direction"))
        a_ = q("https://api.open-meteo.com/v1/forecast", dict(latitude=lat, longitude=lon, past_days=pd, forecast_days=6, timezone="UTC",
              wind_speed_unit="ms", hourly="wind_speed_10m,wind_direction_10m"))
        o = pd * 24 + datetime.now(timezone.utc).hour                    # index of "now" in the returned series
        sl = slice(o - n_past, o + n)
        sp = np.array(m["ocean_current_velocity"][sl], float) / 3.6      # km/h -> m/s
        d = np.radians(np.array(m["ocean_current_direction"][sl], float))  # direction the water flows towards
        ws_ = np.array(a_["wind_speed_10m"][sl], float)
        wd = np.radians(np.array(a_["wind_direction_10m"][sl], float) + 180)  # wind "from" -> "towards"
        if len(sp) == len(tt) and len(ws_) == len(tt) and not (np.isnan(sp).any() or np.isnan(ws_).any()):
            U = sp * np.sin(d) + .03 * ws_ * np.sin(wd); V = sp * np.cos(d) + .03 * ws_ * np.cos(wd); src = "Open-Meteo (live)"
    except Exception:
        pass
    return U[n_past:], V[n_past:], U[:n_past][::-1], V[:n_past][::-1], src


def simulate(patches, land, uf, vf, src, routes=None, hours=120, step=3, k=12, seed=1):
    """Lagrangian drift. Debris inside rivers flows downstream along the river (RIVER_SPEED), then drifts in the sea."""
    if not patches: return dict(frames=[], pid=[], sites=[], forcing={}, step=step, hours=hours, beached_pct=0)
    routes = routes or {}
    rng = np.random.default_rng(seed); n = len(patches) * k
    pid = np.repeat(np.arange(len(patches)), k)
    la0 = np.array([p["lat"] for p in patches]); lo0 = np.array([p["lng"] for p in patches])
    rad = np.repeat([max(300, math.sqrt(p["area_m2"] / math.pi) * .5) for p in patches], k)
    lat = la0[pid] + rng.normal(0, 1, n) * rad / 111000
    lon = lo0[pid] + rng.normal(0, 1, n) * rad / (111000 * np.cos(np.radians(la0[pid])))
    isriv = np.array([i in routes for i in range(len(patches))])[pid]
    bad = land(lat, lon) & ~isriv; lat = np.where(bad, la0[pid], lat); lon = np.where(bad, lo0[pid], lon)
    inriv = isriv.copy(); stuck = np.zeros(n, bool); sdist = np.zeros(n); rp = {}
    for i, r in routes.items():
        ids = np.nonzero(pid == i)[0]; rp[i] = (ids, r); lat[ids] = r["lat"][0]; lon[ids] = r["lon"][0]
    u, v = uf, vf
    b = np.zeros(n, bool)
    snap = lambda h: dict(h=h, lat=np.round(lat, 4).tolist(), lng=np.round(lon, 4).tolist(), b=b.astype(int).tolist())
    frames = [snap(0)]; sg = math.sqrt(2 * 10 * 3600)  # eddy diffusivity 10 m2/s
    for t in range(hours):
        for i, (ids, r) in rp.items():                # river transport
            act = inriv[ids]
            if not act.any(): continue
            sdist[ids[act]] += RIVER_SPEED * 3600 * (1 + .15 * rng.normal(size=int(act.sum())))
            sa = np.clip(sdist[ids], 0, r["total"])
            lat[ids[act]] = np.interp(sa[act], r["cum"], r["lat"]); lon[ids[act]] = np.interp(sa[act], r["cum"], r["lon"])
            done = act & (sdist[ids] >= r["total"])
            if done.any():
                di = ids[done]; inriv[di] = False
                if r["exit"] is not None:
                    lat[di] = r["exit"][0] + rng.normal(0, 300, len(di)) / 111000; lon[di] = r["exit"][1] + rng.normal(0, 300, len(di)) / 111000
                else:
                    stuck[di] = True
        ocean = ~b & ~inriv & ~stuck
        dx = u[t] * 3600 + rng.normal(0, sg, n); dy = v[t] * 3600 + rng.normal(0, sg, n)
        nl = lat + dy / 111000; nn = lon + dx / (111000 * np.cos(np.radians(lat)))
        hit = ocean & land(nl, nn)                    # touched the real coast -> beached at the last water position
        mv = ocean & ~hit
        lat = np.where(mv, nl, lat); lon = np.where(mv, nn, lon); b = b | hit
        if (t + 1) % step == 0: frames.append(snap(t + 1))
    wt = np.array([p["conf"] * p["area_m2"] for p in patches])[pid]; wt = wt / wt.sum()
    sites = []
    if b.any():  # landfall zones = clusters of beached particles, ranked by debris share
        c = np.column_stack([lat[b] * 111, lon[b] * 111 * np.cos(np.radians(lat[b]))])
        g = DBSCAN(eps=12, min_samples=1).fit_predict(c); bl, bo, bw = lat[b], lon[b], wt[b]
        ranked = sorted(set(g), key=lambda q: -bw[g == q].sum())[:4]
        for j, q in enumerate(ranked, 1):
            sla, slo = float(np.average(bl[g == q], weights=bw[g == q])), float(np.average(bo[g == q], weights=bw[g == q]))
            share = []                                   # share of all debris that has beached within 15 km of this spot
            for f in frames:
                d = np.hypot((np.array(f["lat"]) - sla) * 111, (np.array(f["lng"]) - slo) * 111 * math.cos(math.radians(sla)))
                share.append(float(wt[(d < 15) & (np.array(f["b"]) == 1)].sum()))
            eta = next((f["h"] for f, s in zip(frames, share) if s >= .05), None)
            sites.append(dict(n=f"Landfall {j}", lat=round(sla, 4), lng=round(slo, 4),
                              risk=[round(min(1, s * 3), 3) for s in share], eta=eta))
    shore = [round(float(b[pid == i].mean()) * 100) for i in range(len(patches))]
    return dict(frames=frames, pid=pid.tolist(), sites=sites, step=step, hours=hours, beached_pct=round(float(wt[b].sum()) * 100, 1),
                shore=shore, forcing=dict(source=src, u=round(float(u.mean()), 3), v=round(float(v.mean()), 3)))


def _bearing(lat1, lon1, lat2, lon2):
    y = math.sin(math.radians(lon2 - lon1)) * math.cos(math.radians(lat2))
    x = math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(math.radians(lon2 - lon1))
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def backtrack(patches, land, up, vp, mouth_list=(), hours=120, k=8, seed=7):
    """Source tracking: run the drift BACKWARDS in time (hindcast) from every detected patch.
    A particle that runs into the coast backwards points to a shore origin (matched to the nearest river mouth);
    debris already inside a river is traced to that river. The rest ends at sea."""
    if not patches: return dict(clusters=[], tracks=[], hours=hours, coast_pct=0, centre=None, river_share={})
    rng = np.random.default_rng(seed); n = len(patches) * k
    pid = np.repeat(np.arange(len(patches)), k)
    la0 = np.array([p["lat"] for p in patches]); lo0 = np.array([p["lng"] for p in patches])
    rad = np.repeat([max(300, math.sqrt(p["area_m2"] / math.pi) * .5) for p in patches], k)
    lat = la0[pid] + rng.normal(0, 1, n) * rad / 111000
    lon = lo0[pid] + rng.normal(0, 1, n) * rad / (111000 * np.cos(np.radians(la0[pid])))
    isriv = np.array([bool(p.get("river")) for p in patches])[pid]
    rname = np.array([p.get("river") or "" for p in patches])[pid]
    bad = land(lat, lon) & ~isriv; lat = np.where(bad, la0[pid], lat); lon = np.where(bad, lo0[pid], lon)
    slat, slon = lat.copy(), lon.copy()
    wt = np.array([p["conf"] * p["area_m2"] for p in patches])[pid]; wt = wt / wt.sum()
    alive = ~isriv; hit = np.zeros(n, bool); hh = np.full(n, float(hours)); hh[isriv] = 0; sg = math.sqrt(2 * 10 * 3600)
    pick = rng.choice(n, size=min(70, n), replace=False, p=wt)
    tracks = [[[round(float(lat[i]), 3), round(float(lon[i]), 3)]] for i in pick]
    for j in range(hours):
        if not alive.any(): break
        dx = -up[j] * 3600 + rng.normal(0, sg, n); dy = -vp[j] * 3600 + rng.normal(0, sg, n)
        nl = lat + dy / 111000; nn = lon + dx / (111000 * np.cos(np.radians(lat)))
        h = alive & land(nl, nn); mv = alive & ~h
        lat = np.where(mv, nl, lat); lon = np.where(mv, nn, lon)
        hit |= h; hh[h] = j + 1; alive &= ~h
        if (j + 1) % 6 == 0:
            for t, i in zip(tracks, pick): t.append([round(float(lat[i]), 3), round(float(lon[i]), 3)])
    clat, clon = float(np.average(slat, weights=wt)), float(np.average(slon, weights=wt))
    sea = ~isriv; clusters = []
    if sea.any():
        c = np.column_stack([lat[sea] * 111, lon[sea] * 111 * np.cos(np.radians(lat[sea]))])
        g = DBSCAN(eps=25, min_samples=1).fit_predict(c); idx = np.nonzero(sea)[0]
        for q in set(g):
            m = idx[g == q]; w_ = wt[m]
            la, lo = float(np.average(lat[m], weights=w_)), float(np.average(lon[m], weights=w_))
            dist = float(np.average(np.hypot((lat[m] - slat[m]) * 111, (lon[m] - slon[m]) * 111 * np.cos(np.radians(slat[m]))), weights=w_))
            cl = dict(lat=round(la, 4), lng=round(lo, 4), share=round(float(w_.sum()) * 100, 1),
                      kind="coast" if float(np.average(hit[m], weights=w_)) >= .5 else "sea",
                      hours=round(float(np.average(hh[m], weights=w_))), dist_km=round(dist), bearing=round(_bearing(clat, clon, la, lo)))
            if cl["kind"] == "coast" and mouth_list:      # which river mouth is closest to this shoreline origin?
                dm = [(math.hypot((mm["mouth"][0] - la) * 111, (mm["mouth"][1] - lo) * 111 * math.cos(math.radians(la))), mm["name"]) for mm in mouth_list]
                d_, nme = min(dm)
                if d_ <= 20: cl["river"], cl["river_km"] = nme, round(d_)
            clusters.append(cl)
    for nme in sorted({x for x in rname if x}):            # debris already inside a river: traced to that river
        m = rname == nme; w_ = wt[m]
        clusters.append(dict(lat=round(float(np.average(slat[m], weights=w_)), 4), lng=round(float(np.average(slon[m], weights=w_)), 4),
                             share=round(float(w_.sum()) * 100, 1), kind="river", hours=0, dist_km=0, bearing=0, river=str(nme)))
    clusters = sorted(clusters, key=lambda c: -c["share"])[:6]
    river_share = {}
    for mm in mouth_list:                                   # share of all debris attributed to each river
        sh = float(wt[isriv & (rname == mm["name"])].sum())
        near = hit & sea & (np.hypot((lat - mm["mouth"][0]) * 111, (lon - mm["mouth"][1]) * 111 * np.cos(np.radians(mm["mouth"][0]))) < 12)
        river_share[mm["name"]] = round((sh + float(wt[near].sum())) * 100, 1)
    for nme in {x for x in rname if x} - set(river_share): river_share[nme] = round(float(wt[isriv & (rname == nme)].sum()) * 100, 1)
    return dict(clusters=clusters, tracks=tracks, hours=hours, coast_pct=round(float(wt[hit].sum()) * 100, 1), centre=[round(clat, 4), round(clon, 4)], river_share=river_share)


def run(X, bbox, source, large_ha=DEFAULT_LARGE_HA):
    t0 = time.time(); _, h, w = X.shape
    land0 = land_mask(tuple(bbox), h, w)
    rivs = RV.get_rivers(tuple(bbox)); rmask, rid = RV.river_raster(rivs, tuple(bbox), h, w)
    land = land0 & ~rmask                                         # river channels are water, not land
    patches, scene, imgs, pix = detect(X, bbox, land, large_ha, rid=rid, rivs=rivs)
    W, S, E, N = bbox; mx, my = 1.6, 1.6                           # drift area: scene + ~1.6 degrees around it
    grid = LandGrid((W - mx, S - my, E + mx, N + my), 800, 800)
    la = float(np.mean([p["lat"] for p in patches])) if patches else (N + S) / 2
    lo = float(np.mean([p["lng"] for p in patches])) if patches else (E + W) / 2
    uf, vf, up, vp, src = forcing(la, lo, 121)
    routes = {}
    for i, p in enumerate(patches):                               # river debris: downstream path to the river mouth
        if p.get("rkey") is None: continue
        rla, rlo, cum = RV.route_down(rivs, p["rkey"], p["lat"], p["lng"])
        ex = grid.nearest_water(float(rla[-1]), float(rlo[-1]), 4.0)
        routes[i] = dict(lat=rla, lon=rlo, cum=cum, total=float(cum[-1]), exit=ex)
        p["to_mouth_km"] = round(float(cum[-1]) / 1000, 1); p["sea_h"] = round(float(cum[-1]) / (RIVER_SPEED * 3600)) if ex else None
    for p in patches: p.pop("rkey", None)
    sim = simulate(patches, grid, uf, vf, src, routes)
    for p, sp in zip(patches, sim.get("shore", [])): p["shore_pct"] = sp   # chance (%) of reaching shore within 5 days
    systems = RV.mouths(rivs, grid)
    mouth_list = [m for m in systems if m["mouth"]]
    source_track = backtrack(patches, grid, up, vp, mouth_list)
    rows = []
    for m in systems[:25]:
        rp = [p for p in patches if p.get("river") == m["name"]]
        rows.append(dict(name=m["name"], lines=m["lines"], mouth=m["mouth"], width_m=round(m["width_m"]), km=round(m["km"]),
                         n_patches=len(rp), ha=round(sum(p["area_m2"] for p in rp) / 1e4, 1),
                         sea_h=min([p["sea_h"] for p in rp if p.get("sea_h") is not None] or [None], key=lambda x: (x is None, x)),
                         share=source_track.get("river_share", {}).get(m["name"], 0)))
    g = land_mask(tuple(bbox), 96, 96)            # tiny land grid for the dashboard (flow lines, distance to coast)
    return dict(source=source, bbox=list(bbox), patches=patches, scene=scene, large_ha=large_ha,
                pixel_m=[round(pix[0]), round(pix[1])], land=dict(rows=["".join("1" if c else "0" for c in r) for r in g]),
                counts=dict(large=sum(p["cls"] == "large" for p in patches), small=sum(p["cls"] == "small" for p in patches),
                            net=sum(p["cls"] == "net" for p in patches), river=sum(bool(p.get("river")) for p in patches)),
                rivers=rows, river_source=(rivs[0]["source"] if rivs else None),
                trace=source_track, elapsed=round(time.time() - t0, 1), **imgs, **sim)
