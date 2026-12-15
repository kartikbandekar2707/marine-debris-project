# Floating Plastic Watch v2: world-wide AI detection of small and large floating plastic

## Run it
    pip install -r requirements.txt
    python app.py
    # open http://127.0.0.1:5000

## How to use
1. Type any place in **Search any location** (Goa, Lagos, Honolulu, Bay of Bengal ...) and pick a result.
2. The map flies there and analyses a square area around it (choose 40 / 70 / 120 / 200 km).
3. Detected plastic is split into **Large debris** (pink) and **Small debris** (orange). Large means a patch of at least
   N hectares; change N in "Large debris >=" (default 30 ha) and the scene is re-analysed.
4. Tick or untick Large / Small to show only one kind. Popups show category, area and confidence.
5. Use the time slider for the 120 h drift forecast; **Landfall watch** names the coasts where debris arrives.
6. "Analyze the map centre" analyses wherever the map is pointing. Inland places give a "no sea here" message.

## What is real and what is simulated
- REAL: coastlines (Natural Earth 1:10m, in `data/`), place search and place names (OpenStreetMap Nominatim),
  ocean current and wind (Open-Meteo, needs internet; otherwise a synthetic field is used and the dashboard says so).
- SIMULATED: the satellite scene and the debris in it (Sentinel-2-style spectra), generated on the real coast.
  The Random Forest is trained on spectral signatures defined in `pipeline.py`, not on real labelled data.
- For real detections upload a 6-band GeoTIFF (B2, B3, B4, B6, B8, B11; `pip install rasterio`), or retrain `model()`
  on the MARIDA dataset using Sentinel-2 scenes from the Copernicus Data Space.

## Pipeline
scene -> features (6 bands + NDVI + NDWI + FDI) -> Random Forest -> plastic patches (cloud edges and land removed)
-> small / large by area -> DBSCAN hotspot zones -> drift (current + 3% wind + diffusion, beaching on the real coast)
-> landfall zones -> dashboard. Every run is saved in `runs/`.

## Files
- `app.py` Flask API: `/api/search`, `/api/reverse`, `/api/analyze`, `/api/runs`
- `geo.py` land/sea masks from real coastlines
- `pipeline.py` scene, model, detection, small/large split, drift
- `static/index.html` dashboard
- `data/ne_10m_land.geojson` Natural Earth land polygons (public domain)

## Notes for your report
- Real Sentinel-2 pixels are 10 m; nurdles are smaller than a pixel, so you detect slicks and aggregations.
- Small vs large is by patch area, so it depends on pixel size; the threshold is adjustable.
- Optical sensors cannot see through cloud; Sentinel-1 SAR is the natural extension.
- Verify the Open-Meteo current direction convention, or swap in INCOIS / CMEMS data.

## World overview (v4)
The dashboard opens on a world map showing approximate ocean-plastic hotspots (the five subtropical gyres, East Asian seas,
Bay of Bengal, Mediterranean, Arabian Sea). They are static, from published modelling and survey studies (for example
Lebreton et al. 2012, Eriksen et al. 2014, Cozar et al. 2015); check the papers before citing exact positions.
Search or click a hotspot to analyse that place; "Back to world debris map" returns to the overview.

## Debris size (v5)
Every patch now has a measured real-world size: length x width in metres (from the patch shape on the satellite grid),
area in hectares and a football-pitch equivalent. The **Size** tab shows a size histogram (small vs large), a minimum-size
filter (10 / 30 / 100 / 300 ha) and the 8 largest patches (click one to zoom to it). Marker size on the map is the patch area,
popups show length x width, and the GeoJSON export includes length_m and width_m.

## v7: four new sections
- **Nets (ghost gear):** long, thin floating objects (length/width >= 3.2) are flagged as net-like candidates, shown as teal diamonds, with
  length, width, shore chance and a "likely to wash ashore / drifting offshore" label. Colour alone cannot separate nets from other plastic,
  so they are candidates to confirm, not proof.
- **Source:** the drift is run backwards for 5 days (hindcast). The tab lists likely origin zones (shoreline or open sea) with share, time and
  direction, and draws the backward tracks on the map. It is a probability map, not proof of one source.
- **Cleanup:** a planner for 1-4 vessels. It uses the drift forecast to send each vessel to where a patch WILL BE on arrival, ranks targets by
  size, nets and chance of reaching the coast, limits each visit to one working-day pass, and lists patches that will reach the shore first
  (for beach crews). Speed, sweep rate and hours are your assumptions.
- **Report:** `POST /api/report` builds a PDF (fpdf2) with the map, size chart, tables, nets, landfall, source tracking and your cleanup plan.
  Install the extra package with `pip install -r requirements.txt` (adds fpdf2).

## v8: rivers
- **Rivers on the map:** blue lines with "M" markers at river mouths. River lines come from OpenStreetMap (Overpass API) when you are online
  (small rivers included) and from the bundled Natural Earth data (major rivers only) when offline. Layers tab: "Rivers and river mouths".
- **Search a river:** type a river name (Krishna, Thames, Ganges, Mississippi ...). The map jumps to its lower course and mouth.
- **Debris inside rivers and estuaries:** river channels are treated as water, so debris is detected and measured there too (blue ring on the
  map). It flows downstream (0.5 m/s assumed) to the mouth and then drifts with the sea currents. The Rivers tab shows the time to reach the sea.
- **Source tracking to river mouths:** shoreline origins are matched to the nearest river mouth (within 20 km); debris already inside a river is
  traced to that river; each river gets a share of the total.
- **Cleanup:** sea vessels cannot reach river debris, so the planner leaves it out and recommends a barrier or crew at the river mouth.
- Limits: river width is an assumption (by river size); rivers narrower than a pixel are hard to see, so search rivers with the 40 km area.
