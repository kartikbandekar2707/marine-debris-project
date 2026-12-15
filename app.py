import collections, json, os, tempfile, threading, time, uuid
import requests
from flask import Flask, Response, jsonify, request
import pipeline as P
import report as R
import rivers as RV

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024      # largest GeoTIFF upload
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
os.makedirs(RUNS, exist_ok=True)
UA = {"User-Agent": "FloatingPlasticWatch/2.0 (college project; contact: %s)" % os.environ.get("CONTACT_EMAIL", "set CONTACT_EMAIL")}
_nom_lock, _nom_last, _rev_cache = threading.Lock(), [0.0], {}


def nominatim(path, params):
    """OpenStreetMap Nominatim allows at most 1 request per second, so calls are spaced out."""
    with _nom_lock:
        time.sleep(max(0, 1.1 - (time.time() - _nom_last[0])))
        try:
            return requests.get("https://nominatim.openstreetmap.org/" + path, params=dict(params, format="jsonv2"), headers=UA, timeout=8).json()
        finally:
            _nom_last[0] = time.time()


_hits = collections.defaultdict(collections.deque)


def limited(kind, per_min):
    """Tiny per-visitor rate limit so one person cannot use up the free server."""
    ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "?").split(",")[0].strip()
    q = _hits[(kind, ip)]; now = time.time()
    while q and now - q[0] > 60: q.popleft()
    if len(q) >= per_min: return True
    q.append(now); return False


def keep_recent_runs(n=200):
    """The report needs the saved run; keep only the newest n files so the disk never fills up."""
    files = sorted((os.path.join(RUNS, f) for f in os.listdir(RUNS) if f.endswith(".json")), key=os.path.getmtime)
    for f in files[:-n]:
        try: os.remove(f)
        except OSError: pass


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/search")
def search():
    """Places and rivers. Rivers found in the bundled river data come first (they work offline), then OpenStreetMap results."""
    q = (request.args.get("q") or "").strip()
    if not q: return jsonify([])
    out = []
    local = RV.find_river(q)
    if local:
        out.append(dict(name=f"{local['name']} (river, lower course and mouth)", lat=local["lat"], lng=local["lng"], kind="river", river=local["name"]))
    try:
        for x in nominatim("search", dict(q=q, limit=6)):
            is_river = x.get("category") == "waterway" and x.get("type") in ("river", "stream", "canal")
            item = dict(name=x["display_name"], lat=float(x["lat"]), lng=float(x["lon"]), kind="river" if is_river else "place")
            if is_river:
                nm = x.get("name") or q; item["river"] = nm
                loc = RV.find_river(nm)                      # jump to the mouth when we know it
                if loc:
                    if local and RV.norm(loc["name"]) == RV.norm(local["name"]): continue
                    item["lat"], item["lng"] = loc["lat"], loc["lng"]
            out.append(item)
    except Exception:
        if not out: return jsonify(error="Place search needs internet. Check your connection."), 502
    return jsonify(out)


@app.get("/api/reverse")
def reverse():
    lat, lng = request.args.get("lat", type=float), request.args.get("lng", type=float)
    if lat is None or lng is None: return jsonify(name=None)
    key = (round(lat, 2), round(lng, 2))
    if key not in _rev_cache:
        try:
            a = nominatim("reverse", dict(lat=lat, lon=lng, zoom=10)).get("address", {})
            nm = next((a[k] for k in ("city", "town", "village", "suburb", "county", "state_district", "state") if a.get(k)), None)
            _rev_cache[key] = (nm + (", " + a["country"] if a.get("country") else "")) if nm else a.get("country")
        except Exception:
            _rev_cache[key] = None
    return jsonify(name=_rev_cache[key])


@app.post("/api/analyze")
def analyze():
    """Fields (JSON or form): lat, lng, name, span_km, large_ha. With a file -> analyse that 6-band GeoTIFF instead."""
    if limited("analyze", 12): return jsonify(error="Too many analyses in a minute. Please wait a little and try again."), 429
    d = request.get_json(silent=True) or request.form
    f = request.files.get("file")
    try:
        large_ha = max(1.0, float(d.get("large_ha") or P.DEFAULT_LARGE_HA))
        if f:
            tmp = os.path.join(tempfile.gettempdir(), uuid.uuid4().hex + ".tif"); f.save(tmp)
            try: X, bbox = P.load_geotiff(tmp)
            finally: os.remove(tmp)
            source = f.filename
        else:
            lat, lng = float(d["lat"]), float(d["lng"]); span = min(250.0, max(20.0, float(d.get("span_km") or 70)))
            if not (-85 <= lat <= 85 and -180 <= lng <= 180): raise ValueError("Latitude/longitude out of range.")
            X, bbox = P.demo_scene(lat, lng, span, river=(d.get("river") or None))
            source = "Simulated debris · " + (d.get("name") or f"{lat:.2f}, {lng:.2f}")
        res = P.run(X, bbox, source, large_ha)
    except (KeyError, TypeError):
        return jsonify(error="Please choose a location first."), 400
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)), 400
    res["id"] = uuid.uuid4().hex[:16]; res["created"] = time.strftime("%d %b %Y, %H:%M")
    with open(os.path.join(RUNS, res["id"] + ".json"), "w") as fh: json.dump(res, fh)
    keep_recent_runs()
    return jsonify(res)


@app.post("/api/report")
def report():
    """PDF report of a saved run. JSON: id (from /api/analyze), plan (cleanup plan summary), names (place names for sites/origins)."""
    if limited("report", 8): return jsonify(error="Too many reports in a minute. Please wait a little."), 429
    d = request.get_json(silent=True) or {}
    p = os.path.join(RUNS, os.path.basename(str(d.get("id", ""))) + ".json")
    if not os.path.exists(p): return jsonify(error="Analyse a place first, then download its report."), 404
    with open(p) as fh: run = json.load(fh)
    try:
        pdf = R.build_pdf(run, d.get("plan"), d.get("names"))
    except Exception as e:
        return jsonify(error=f"Could not build the report: {e}"), 500
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": "attachment; filename=debris_report.pdf"})


P.model()  # train once when the server starts (also under gunicorn)

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
