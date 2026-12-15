"""PDF report for one analysis run (uses fpdf2)."""
import base64, io, math, time
from fpdf import FPDF
from PIL import Image, ImageDraw

PINK, ORANGE, TEAL, INK, MUTE = (255, 45, 120), (255, 159, 28), (0, 190, 150), (7, 38, 59), (96, 116, 132)
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
HA_PER_PITCH = 7140 / 1e4


def T(x):
    """fpdf2's built-in fonts are Latin-1 only: swap the few symbols the dashboard uses."""
    for a, b in {"×": "x", "≈": "~", "≥": ">=", "≤": "<=", "–": "-", "—": "-", "·": "-", "²": "2", "→": "->", "’": "'", "“": '"', "”": '"'}.items():
        x = str(x).replace(a, b)
    return x.encode("latin-1", "replace").decode("latin-1")


def fm(m):
    return f"{m/1000:.1f} km" if m >= 1000 else f"{round(m)} m"


def _img(uri):
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))).convert("RGBA")


def map_figure(run):
    """Scene + coloured debris overlays (small orange, large pink, nets teal) as one image."""
    base = _img(run["rgb"]); base = Image.eval(base.convert("RGB"), lambda v: min(255, int(v * 1.15))).convert("RGBA")
    for k in ("mask", "small", "large", "nets"):
        if run.get(k): base.alpha_composite(_img(run[k]))
    base = base.resize((base.width * 2, base.height * 2), Image.NEAREST).convert("RGB")
    return base


def compass(b):
    return COMPASS[int((b + 22.5) // 45) % 8]


class PDF(FPDF):
    def footer(self):
        self.set_y(-12); self.set_font("Helvetica", "I", 8); self.set_text_color(*MUTE)
        self.cell(0, 6, T(f"Floating Plastic Watch - page {self.page_no()}"), align="C")


def h2(pdf, text):
    pdf.ln(3); pdf.set_font("Helvetica", "B", 13); pdf.set_text_color(*INK); pdf.cell(0, 8, T(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*PINK); pdf.set_line_width(.6); y = pdf.get_y(); pdf.line(pdf.l_margin, y, pdf.l_margin + 30, y); pdf.ln(2)


def para(pdf, text, size=10, color=INK, style=""):
    pdf.set_font("Helvetica", style, size); pdf.set_text_color(*color); pdf.multi_cell(0, 5, T(text), new_x="LMARGIN", new_y="NEXT")


def table(pdf, head, rows, widths, align=None):
    align = align or ["L"] * len(head)
    pdf.set_font("Helvetica", "B", 9); pdf.set_fill_color(*INK); pdf.set_text_color(255, 255, 255)
    for h, w, a in zip(head, widths, align): pdf.cell(w, 7, T(h), border=0, align=a, fill=True)
    pdf.ln(7); pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*INK)
    for i, r in enumerate(rows):
        pdf.set_fill_color(*((242, 247, 250) if i % 2 == 0 else (255, 255, 255)))
        for c, w, a in zip(r, widths, align): pdf.cell(w, 6.5, T(c), border=0, align=a, fill=True)
        pdf.ln(6.5)


def kpi(pdf, items):
    w = (pdf.w - pdf.l_margin - pdf.r_margin) / len(items); x0, y0 = pdf.l_margin, pdf.get_y()
    for i, (lab, val, col) in enumerate(items):
        x = x0 + i * w
        pdf.set_fill_color(244, 248, 251); pdf.rect(x + 1, y0, w - 2, 20, style="F")
        pdf.set_fill_color(*col); pdf.rect(x + 1, y0, w - 2, 1.6, style="F")
        pdf.set_xy(x + 3, y0 + 3.5); pdf.set_font("Helvetica", "", 8); pdf.set_text_color(*MUTE); pdf.cell(w - 6, 4, T(lab))
        pdf.set_xy(x + 3, y0 + 9); pdf.set_font("Helvetica", "B", 14); pdf.set_text_color(*INK); pdf.cell(w - 6, 8, T(val))
    pdf.set_y(y0 + 24)


def build_pdf(run, plan=None, names=None):
    names = names or {}; plan = plan or {}
    P = run["patches"]; plastic = [p for p in P if p["cls"] != "net"]; nets = [p for p in P if p["cls"] == "net"]
    big = max(plastic, key=lambda p: p["area_m2"], default=None)
    tot_ha = sum(p["area_m2"] for p in plastic) / 1e4
    title = run["source"].replace("Simulated debris · ", "")
    pdf = PDF(format="A4"); pdf.set_auto_page_break(True, 16); pdf.set_margins(14, 14, 14); pdf.add_page()

    # header band
    pdf.set_fill_color(*INK); pdf.rect(0, 0, 210, 30, style="F")
    pdf.set_xy(14, 8); pdf.set_font("Helvetica", "B", 20); pdf.set_text_color(255, 255, 255); pdf.cell(0, 9, T("Floating Plastic Watch"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14); pdf.set_font("Helvetica", "", 10.5); pdf.set_text_color(170, 225, 240)
    pdf.cell(0, 6, T(f"Debris report - {title}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(36); pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*MUTE)
    W, S, E, N = run["bbox"]
    pdf.cell(0, 5, T(f"Generated {time.strftime('%d %b %Y, %H:%M')}  |  Area {S:.2f} to {N:.2f} N, {W:.2f} to {E:.2f} E  |  pixel ~{run['pixel_m'][0]} m  |  large debris >= {run['large_ha']:g} ha"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    kpi(pdf, [("Large debris", str(sum(p["cls"] == "large" for p in P)), PINK), ("Small debris", str(sum(p["cls"] == "small" for p in P)), ORANGE),
              ("Net-like objects", str(len(nets)), TEAL), ("Plastic area", f"{tot_ha:,.0f} ha", (34, 140, 200)),
              ("Biggest patch", fm(big["length_m"]) if big else "-", (120, 90, 220))])
    fig = map_figure(run); wmm = 182; hmm = wmm * fig.height / fig.width
    if hmm > 120: hmm = 120; wmm = hmm * fig.width / fig.height
    y = pdf.get_y(); pdf.image(fig, x=14, y=y, w=wmm, h=hmm); pdf.set_y(y + hmm + 2)
    pdf.set_font("Helvetica", "", 8); pdf.set_text_color(*MUTE)
    pdf.cell(0, 4, T("Orange = small debris, pink = large debris, teal = net-like (possible ghost gear), green/white/cyan = algae/foam/ships."), new_x="LMARGIN", new_y="NEXT")
    para(pdf, f"{'This report analyses simulated debris on the real coastline of the searched place. ' if str(run['source']).startswith('Simulated') else ''}"
              f"{len(plastic)} plastic patches and {len(nets)} net-like objects were detected. "
              + (f"The biggest patch is {fm(big['length_m'])} x {fm(big['width_m'])} ({big['area_m2']/1e4:,.0f} ha, about {round(big['area_m2']/7140):,} football pitches). " if big else "")
              + f"Together the plastic patches cover about {tot_ha:,.0f} ha.", 9.5)

    # size
    pdf.add_page(); h2(pdf, "1. Debris size")
    bins = [(0, 10, "<10"), (10, 30, "10-30"), (30, 100, "30-100"), (100, 300, "100-300"), (300, 1000, "300-1k"), (1000, 1e12, ">1k")]
    cnt = [[sum(1 for p in plastic if a <= p["area_m2"] / 1e4 < b and p["cls"] == c) for c in ("small", "large")] for a, b, _ in bins]
    mx = max(1, max(s + l for s, l in cnt)); x0, y0, bw, bh = 20, pdf.get_y() + 4, 24, 38
    for i, ((s, l), (_, _, lab)) in enumerate(zip(cnt, bins)):
        x = x0 + i * 29; hs, hl = bh * s / mx, bh * l / mx
        pdf.set_fill_color(*ORANGE); pdf.rect(x, y0 + bh - hs, bw, hs, style="F")
        pdf.set_fill_color(*PINK); pdf.rect(x, y0 + bh - hs - hl, bw, hl, style="F")
        pdf.set_xy(x, y0 + bh + 1); pdf.set_font("Helvetica", "", 8); pdf.set_text_color(*INK); pdf.cell(bw, 4, T(lab + " ha"), align="C")
        pdf.set_xy(x, y0 + bh + 5); pdf.set_font("Helvetica", "B", 8); pdf.cell(bw, 4, str(s + l), align="C")
    pdf.set_y(y0 + bh + 12)
    para(pdf, "Orange = small debris, pink = large debris. 1 ha = 10,000 m2 (about 1.4 football pitches). Length x width is measured from each patch's shape on the satellite grid: it is the size of the slick or cluster, not of single items.", 8.5, MUTE)
    pdf.ln(2)
    top = sorted(plastic, key=lambda p: -p["area_m2"])[:10]
    table(pdf, ["#", "Class", "Length x width", "Area (ha)", "Pitches", "Zone", "Shore chance"],
          [[i + 1, p["cls"], f"{fm(p['length_m'])} x {fm(p['width_m'])}", f"{p['area_m2']/1e4:,.1f}", f"{round(p['area_m2']/7140):,}", p["zone"], f"{p.get('shore_pct', 0)}%"] for i, p in enumerate(top)],
          [10, 22, 48, 28, 24, 16, 34], ["C", "L", "L", "R", "R", "C", "R"])

    # nets
    h2(pdf, "2. Fishing nets (ghost gear candidates)")
    para(pdf, "Long, thin floating objects (length/width >= 3.2) are flagged as possible abandoned fishing gear. Satellite colour alone cannot tell nets from other plastic, so these are candidates that need confirmation by a patrol or drone.", 9, MUTE)
    if nets:
        pdf.ln(1)
        table(pdf, ["#", "Length", "Width", "Aspect", "Confidence", "Distance to shore", "Shore chance"],
              [[i + 1, fm(p["length_m"]), fm(p["width_m"]), f"{p['aspect']:g}", f"{round(p['conf']*100)}%", f"{p['d_km']:g} km", f"{p.get('shore_pct', 0)}%"]
               for i, p in enumerate(sorted(nets, key=lambda p: -p["length_m"]))],
              [10, 28, 26, 24, 30, 36, 28], ["C", "R", "R", "R", "R", "R", "R"])
    else:
        para(pdf, "No net-like objects found in this scene.", 9.5)

    # landfall + source
    pdf.add_page(); h2(pdf, "3. Rivers")
    rv = [x for x in run.get("rivers", []) if x["n_patches"] or x["share"]]
    para(pdf, f"{len(run.get('rivers', []))} river(s) in the area ({run.get('river_source') or 'no river data'}). Rivers carry plastic to the sea; the share below is the part of the debris traced back to each river (inside the river or at its mouth).", 9, MUTE)
    if rv:
        pdf.ln(1)
        table(pdf, ["River", "Patches in river", "Area (ha)", "Share of debris", "Reaches sea"],
              [[x["name"], x["n_patches"], f"{x['ha']:,.1f}", f"{x['share']:g}%", "-" if x["sea_h"] is None else f"~{x['sea_h']} h"] for x in rv[:10]],
              [62, 32, 26, 34, 24], ["L", "R", "R", "R", "R"])
    else:
        para(pdf, "No river debris or river mouths with traced debris in this area.", 9.5)

    h2(pdf, "4. Where the debris is heading (5-day forecast)")
    para(pdf, f"Drift: current + 3% of wind + diffusion ({run.get('forcing', {}).get('source', 'n/a')}). {run.get('beached_pct', 0)}% of the debris reaches the coast within {run.get('hours', 120)} h.", 9.5)
    sites = run.get("sites", []); sn = names.get("sites") or []
    if sites:
        pdf.ln(1)
        table(pdf, ["Landfall", "Position", "Debris arrives (T + h)"],
              [[T(sn[i]) if i < len(sn) and sn[i] else s["n"], f"{s['lat']:.3f}, {s['lng']:.3f}", "not within 5 days" if s["eta"] is None else f"{s['eta']} h"] for i, s in enumerate(sites)],
              [70, 52, 56])
    else:
        para(pdf, "The debris stays offshore for the next 5 days.", 9.5)

    h2(pdf, "5. Where did it come from? (backward drift)")
    tr = run.get("trace") or {}; cn = names.get("clusters") or []
    para(pdf, f"The drift was run backwards for {tr.get('hours', 120)} h. {tr.get('coast_pct', 0)}% of the debris traces back to a shoreline, the rest to open sea. This is a probability map of likely origins, not proof of a specific source.", 9.5)
    if tr.get("clusters"):
        pdf.ln(1)
        table(pdf, ["Origin zone", "Type", "Share", "Time before", "Distance", "Direction"],
              [[(f"{c['river']} (inside river)" if c["kind"] == "river" else (f"{c['river']} river mouth" if c.get("river") else (T(cn[i]) if i < len(cn) and cn[i] else f"{c['lat']:.2f}, {c['lng']:.2f}"))),
                {"coast": "Shoreline", "sea": "Open sea", "river": "River"}[c["kind"]], f"{c['share']:g}%",
                f"{c['hours']} h", f"{c['dist_km']} km", compass(c["bearing"])] for i, c in enumerate(tr["clusters"])],
              [66, 26, 18, 26, 24, 18], ["L", "L", "R", "R", "R", "C"])

    # cleanup
    if plan and plan.get("stops"):
        h2(pdf, "6. Cleanup plan")
        pdf.set_font("Helvetica", "", 9.5); pdf.set_text_color(*INK)
        para(pdf, f"{plan['vessels']} vessel(s), {plan['speed_kn']} kn, sweep rate {plan['sweep_ha_h']} ha/h, {plan['workday_h']} working h/day. "
                  f"Plan finishes after {plan['finish_h']:.0f} h and covers {plan['covered_ha']:,.0f} ha ({plan['covered_pct']:.0f}% of detected debris area) "
                  f"and {plan['nets_done']} of {plan['nets_total']} net-like objects. Base: {plan.get('base', 'nearest coast')}.", 9.5)
        pdf.ln(1)
        table(pdf, ["Vessel", "Stop", "Target", "Arrive (T + h)", "Work (h)", "Position"],
              [[f"V{s['v']}", s["order"], s["label"], f"{s['eta_h']:.0f}", f"{s['work_h']:.1f}", f"{s['lat']:.3f}, {s['lng']:.3f}"] for s in plan["stops"][:30]],
              [18, 14, 58, 32, 24, 36], ["C", "C", "L", "R", "R", "R"])
        if plan.get("shore"):
            pdf.ln(2); para(pdf, f"{len(plan['shore'])} patch(es) reach the shore before a vessel can: they need a beach-cleanup crew instead (first at T + {min(s['t'] for s in plan['shore'])} h).", 9, MUTE)

    h2(pdf, "Method and limitations")
    for t in ["Scene: Sentinel-2-style 6 bands (B2, B3, B4, B6, B8, B11) + NDVI, NDWI and the Floating Debris Index; Random Forest pixel classifier.",
              "Coastlines: Natural Earth 1:10m. Currents and wind: Open-Meteo (or a synthetic field when offline).",
              "In this demo the satellite scene and the debris in it are SIMULATED; only the coastline, place names and ocean forcing are real. Upload a real 6-band GeoTIFF for real detections.",
              "Size classes depend on pixel size; nets are shape-based candidates; forecasts and origin zones are probabilistic and carry the uncertainty of the current and wind data."]:
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*INK); pdf.multi_cell(0, 4.8, T("- " + t), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
