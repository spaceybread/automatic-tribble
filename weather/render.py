"""Pictures without a browser: maps, charts and Skew-T diagrams as PNG."""
import base64, io
import numpy as np
from .engine import ROOT

_lines = {}


def _figure(w, h):
    from matplotlib.figure import Figure
    f = Figure((w / 100, h / 100), dpi=100, facecolor="#14181b"); return f


def _png(f): b = io.BytesIO(); f.savefig(b, format="png", facecolor=f.get_facecolor()); return b.getvalue()


def _dress(ax):
    ax.set_facecolor("#0b0d0f"); ax.tick_params(colors="#c8d0d4", labelsize=8)
    for s in ax.spines.values(): s.set_color("#4a5258")
    ax.xaxis.label.set_color("#c8d0d4"); ax.yaxis.label.set_color("#c8d0d4"); ax.title.set_color("#fff")


def _cmap(rgb):
    from matplotlib.colors import ListedColormap
    return ListedColormap(np.frombuffer(base64.b64decode(rgb), "u1").reshape(256, 3) / 255)


def view(field, lat=None, lon=None, radius_km=None):
    """South, north, west, east to draw: around a place, or everything the field covers. West can be greater than 180 off; east is always larger."""
    if lat is not None and lon is not None:
        r = (radius_km or 300) / 111.2; k = max(0.2, np.cos(np.radians(lat))); return max(-89, lat - r), min(89, lat + r), lon - r / k, lon + r / k
    la, lo = field.lat, field.lon; ok = np.isfinite(la) & np.isfinite(lo) & np.isfinite(field.values)
    if not ok.any(): raise ValueError("There is nothing to draw: every value is missing")
    la, lo = la[ok], lo[ok]
    # start from the widest gap in longitude, so data across the date line stays in one piece
    h = np.histogram(lo % 360, 360, (0, 360))[0] > 0
    if h.all(): w, e = -180.0, 180.0
    else:
        d = np.r_[h, h]; best = run = at = 0
        for i, x in enumerate(d):
            run = 0 if x else run + 1
            if run > best: best, at = run, i + 1
        w = float(at % 360); x = (lo - w) % 360; w, e = w + float(x.min()), w + float(x.max()); w, e = (w - 360, e - 360) if w > 180 else (w, e)
    return float(la.min()), float(la.max()), w, e


def to_grid(field, area, width=1000):
    """The field on an even grid covering an area, by nearest pixel. Empty where the field has none close by."""
    from scipy.spatial import cKDTree
    s, n, w, e = area; mid, c = np.cos(np.radians((s + n) / 2)), (w + e) / 2; mid = max(mid, 0.2); aspect = (n - s) / max(1e-6, (e - w) * mid); width = int(min(width, 900 / max(aspect, 1e-3))) if aspect > 0.9 else width
    step = (e - w) / width; h = max(2, int(round((n - s) / (step * mid)))); x, y = w + (np.arange(width) + .5) * step, n - (np.arange(h) + .5) * (n - s) / h
    la, lo = field.lat, (field.lon - c + 180) % 360 - 180; m = 2 * (n - s) / h + 0.2; ok = np.isfinite(la) & np.isfinite(lo) & (np.isfinite(field.values) if field.scan else True) & (la > s - m) & (la < n + m) & (np.abs(lo) < (e - w) / 2 + m / mid)
    if not ok.any(): raise ValueError("This data does not cover that area")
    k = mid; t = cKDTree(np.c_[la[ok], lo[ok] * k]); pick = np.random.default_rng(0).integers(0, ok.sum(), 1500); near = t.query(t.data[pick], k=2)[0][:, 1]; reach = max(1.5 * (n - s) / h, 2.5 * float(np.percentile(near, 97)))
    X, Y = np.meshgrid((x - c) * k, y); d, i = t.query(np.c_[Y.ravel(), X.ravel()], distance_upper_bound=reach, workers=-1); return np.append(field.values[ok], np.nan)[i].reshape(h, width)


def _outlines(ax, area, states=True):
    if not _lines: z = np.load(ROOT / "studio" / "data" / "outlines.npz"); _lines.update(world=z["world"], states=z["states"])
    s, n, w, e = area
    for k, lw, a in (("states", .8, .7), ("world", .9, .9)):
        if k == "states" and e - w > 110: continue
        for shift in (-360, 0, 360): ax.plot(_lines[k][:, 0] + shift, _lines[k][:, 1], color="#fff", lw=lw, alpha=a, scalex=False, scaley=False)


def map_png(field, title, cmap=None, range=None, hide=None, lat=None, lon=None, radius_km=None, contours=None, marks=(), reports=None, width=1000):
    """A map of a field with outlines, a scale and optional contour lines, marked places and station reports."""
    from .session import _style, _table
    area = view(field, lat, lon, radius_km); v = to_grid(field, area, width); s, n, w, e = area
    if hide is not None: v = np.where(v < hide, np.nan, v)
    c, r = _style(field, cmap, range); cm = _cmap(_table(c)[1]); h, wd = v.shape; f = _figure(wd + 104, h + 110); ax = f.add_axes([64 / (wd + 104), 70 / (h + 110), wd / (wd + 104), h / (h + 110)]); _dress(ax)
    im = ax.imshow(v, cmap=cm, vmin=r[0], vmax=r[1], extent=(w, e, s, n), aspect="auto", interpolation="nearest"); ax.set_xlim(w, e); ax.set_ylim(s, n); _outlines(ax, area)
    if contours is not None:
        g = to_grid(contours, area, 260); q = ax.contour(np.linspace(w, e, g.shape[1]), np.linspace(n, s, g.shape[0]), g, 10, colors="#fff", linewidths=1); ax.clabel(q, fontsize=8)
    for m in marks: x = m["lon"] + 360 * round(((w + e) / 2 - m["lon"]) / 360); ax.plot(x, m["lat"], "o", mfc="none", mec="#ff2673", mew=2, ms=10, clip_on=True); ax.annotate(m.get("name", ""), (x, m["lat"]), (8, 6), textcoords="offset points", color="#fff", fontsize=9, weight="bold", annotation_clip=True)
    if reports is not None:
        for q in reports: ax.annotate(q["text"], (q["lon"], q["lat"]), color="#ffe27a", fontsize=8, weight="bold", ha="center", annotation_clip=True)
    ax.xaxis.set_major_formatter(lambda x, _: f"{abs((x + 180) % 360 - 180):g}°{'W' if (x + 180) % 360 < 180 else 'E'}"); ax.yaxis.set_major_formatter(lambda y, _: f"{abs(y):g}°{'S' if y < 0 else 'N'}"); ax.set_title(title, fontsize=11, loc="left", color="#fff")
    b = f.add_axes([64 / (wd + 104), 28 / (h + 110), min(.5, 360 / (wd + 104)), 10 / (h + 110)]); cb = f.colorbar(im, cax=b, orientation="horizontal"); _dress(b); cb.set_label(field.unit or "", color="#c8d0d4", fontsize=8, labelpad=-2); b.xaxis.set_label_coords(1.08, 1)
    return _png(f)


def rgb_png(fields, title, lat=None, lon=None, radius_km=None, width=1000):
    """A map of three fields from 0 to 1 as red, green and blue."""
    area = view(fields[0], lat, lon, radius_km); v = np.stack([to_grid(f, area, width) for f in fields], -1); v = np.clip(np.nan_to_num(v), 0, 1); s, n, w, e = area; h, wd = v.shape[:2]
    f = _figure(wd + 80, h + 70); ax = f.add_axes([64 / (wd + 80), 30 / (h + 70), wd / (wd + 80), h / (h + 70)]); _dress(ax); ax.imshow(v, extent=(w, e, s, n), aspect="auto"); ax.set_xlim(w, e); ax.set_ylim(s, n); _outlines(ax, area); ax.set_title(title, fontsize=11, loc="left", color="#fff"); return _png(f)


def chart_png(spec):
    """Any chart the notebook can draw, from the same description."""
    if spec["kind"] == "skewt": return _skewt(spec)
    f = _figure(900, 460); ax = f.add_axes([.085, .13, .83 if spec["kind"] == "image" else .89, .77]); _dress(ax); num = lambda a: np.array([np.nan if x is None else x for x in a], float)
    if spec["kind"] == "image":
        v = num(spec["values"]).reshape(spec["ny"], spec["nx"]); im = ax.imshow(v, origin="lower", aspect="auto", extent=(*spec["xr"], *spec["yr"]), cmap=_cmap(spec["rgb"]), vmin=spec["range"][0], vmax=spec["range"][1], interpolation="nearest")
        for l in spec.get("lines", []): q = np.array(l["xy"]); ax.plot(q[:, 0], q[:, 1], color="#fff", lw=1); len(q) > 40 and ax.text(*q[len(q) // 2], f"{l['z']:g}", color="#fff", fontsize=8, ha="center")
        ax.set_xlim(*spec["xr"]); ax.set_ylim(*spec["yr"])
        for k, a in (("xt", ax.xaxis), ("yt", ax.yaxis)):
            if spec.get(k): a.set_ticks([t for t, _ in spec[k]], [n for _, n in spec[k]])
        b = f.add_axes([.93, .13, .015, .77]); f.colorbar(im, cax=b); _dress(b); b.set_title(spec.get("unit") or "", fontsize=8, color="#c8d0d4")
    elif spec["kind"] == "line":
        for l in spec["lines"]: ax.plot(num(l["x"]), num(l["y"]), lw=l.get("w", 1.4), color=l.get("color"), label=l["name"] or "_")
        if spec.get("xt"): ax.set_xticks([t for t, _ in spec["xt"]], [n for _, n in spec["xt"]])
        ax.grid(color="#2c3338"); len(spec["lines"]) > 1 and ax.legend(fontsize=8, facecolor="#14181b", labelcolor="#fff")
    ax.set_xlabel(spec.get("x", ""), fontsize=9); ax.set_ylabel(spec.get("y", ""), fontsize=9); ax.set_title(spec.get("title", ""), fontsize=11, loc="left", color="#fff"); return _png(f)


def _skewt(s):
    num = lambda a: np.array([np.nan if x is None else x for x in a], float); p, t, td, par = (num(s[k]) for k in ("p", "t", "td", "parcel")); f = _figure(1000, 760); ax = f.add_axes([.06, .07, .62, .87]); _dress(ax)
    Y = lambda q: np.log(1050 / np.asarray(q)); top = Y(100); X = lambda T, q: np.asarray(T) + 80 * Y(q) / top; g = np.geomspace(1050, 100, 60)
    for T in range(-120, 60, 10): ax.plot(X([T, T], [1050, 100]), Y([1050, 100]), color="#5a646b" if T == 0 else "#2f363b", lw=.8)
    for th in range(-30, 160, 20): ax.plot(X((th + 273.15) * (g / 1000) ** .2857 - 273.15, g), Y(g), color="#8a5f38", lw=.6)
    for m in s["moist"]: ax.plot(X(num(m["t"]), num(m["p"])), Y(num(m["p"])), color="#2f7a5c", lw=.6, ls="--")
    ok = np.isfinite(par) & np.isfinite(t); ax.fill_betweenx(Y(p[ok]), X(t[ok], p[ok]), X(par[ok], p[ok]), where=par[ok] > t[ok], color="#ff5050", alpha=.25)
    for v, c, l in ((par, "#e0b83a", "--"), (td, "#3fc46b", "-"), (t, "#ff5d5d", "-")): ax.plot(X(v, p), Y(p), color=c, lw=1.8, ls=l)
    ax.set_xlim(-40, 50); ax.set_ylim(0, top); q = [1000, 850, 700, 500, 400, 300, 200, 150, 100]; ax.set_yticks(Y(q), q); ax.set_xlabel("Temperature (°C)", fontsize=9); ax.set_ylabel("Pressure (hPa)", fontsize=9); ax.set_title(s["title"], fontsize=11, loc="left", color="#fff")
    if s["barbs"]: b = np.array(s["barbs"], float); b = b[b[:, 0] >= 100]; ax.barbs(np.full(len(b), 47), Y(b[:, 0]), b[:, 1], b[:, 2], length=6, color="#fff", lw=.8)
    for i, (k, v) in enumerate(s["table"]): f.text(.71, .9 - i * .035, k, color="#c8d0d4", fontsize=9); f.text(.985, .9 - i * .035, str(v), color="#fff", fontsize=9, ha="right", weight="bold")
    return _png(f)


def _shape(ax, c, near, area, width, height, alpha):
    """One front or drawn shape, with the same symbols as the page. Teeth sit to the left of the way the line runs."""
    s, n, w, e = area; sx, sy = width / (e - w), height / (n - s); q = np.array(c["xy"], float); q[:, 0] += 360 * np.round(((w + e) / 2 - q[0, 0]) / 360); k, col = c["k"], c["color"]; sh = dict(clip_on=True, zorder=6)
    from matplotlib import patheffects as pe
    dark = [pe.withStroke(linewidth=3, foreground="#000000")]
    if k in ("high", "low", "text", "mark"):
        x, y = q[0]
        if not (w < x < e and s < y < n): return
        if k == "mark": ax.plot(x, y, "o", mfc="none", mec=col, ms=10, mew=2, **sh); c["t"] and ax.annotate(c["t"], (x, y), (0, 9), textcoords="offset points", color="#fff", ha="center", fontsize=9, weight="bold", path_effects=dark)
        else: ax.text(x, y, {"high": "H", "low": "L"}.get(k, c["t"]), color=col, fontsize=11 if k == "text" else 19, weight="bold", ha="center", va="center", path_effects=dark, **sh); k != "text" and c["t"] and ax.annotate(c["t"], (x, y), (0, -17), textcoords="offset points", color="#fff", ha="center", fontsize=9, weight="bold", path_effects=dark)
        return
    if k == "area": ax.fill(q[:, 0], q[:, 1], color=col, alpha=.22 * alpha, lw=0)
    p = np.c_[q[:, 0] * sx, q[:, 1] * sy]; d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < 1: return
    def at(t): return np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])
    def sign(t, round_, color, side=1, r=7, fill=True):
        x, y = at(t); a, b = at(min(d[-1], t + 2)), at(max(0, t - 2)); th = np.arctan2(a[1] - b[1], a[0] - b[0]); g = np.linspace(0, np.pi, 14); m = np.c_[np.cos(g), np.sin(g)] * r if round_ else np.array([[-r, 0], [0, r * 1.45], [r, 0]]); m = m * [1, side]; X, Y = x + m[:, 0] * np.cos(th) - m[:, 1] * np.sin(th), y + m[:, 0] * np.sin(th) + m[:, 1] * np.cos(th)
        if fill: ax.fill(X / sx, Y / sy, color=color, alpha=alpha, lw=0, **sh)
        else: ax.plot(X / sx, Y / sy, color=color, lw=1.4, alpha=alpha, **sh)
    if k == "stationary":
        for i, t in enumerate(np.arange(0, d[-1], 26)): u = np.linspace(t, min(d[-1], t + 26), 12); x, y = at(u); ax.plot(x / sx, y / sy, color="#ff3b30" if i % 2 else "#3d7bff", lw=c["w"], alpha=alpha, **sh)
        for i, t in enumerate(np.arange(13, d[-1], 26)): sign(t, i % 2, "#ff3b30" if i % 2 else "#3d7bff", -1 if i % 2 else 1)
        return
    ax.plot(q[:, 0], q[:, 1], color=col, lw=c["w"] * .8, alpha=alpha, ls={"trough": (0, (4, 3)), "squall": (0, (5, 2, 1, 2, 1, 2))}.get(k, "-"), **sh)
    gap = {"cold": 26, "warm": 26, "occluded": 20, "dryline": 15}.get(k)
    if gap:
        for i, t in enumerate(np.arange(gap / 2, d[-1], gap)): sign(t, k in ("warm", "dryline") or k == "occluded" and i % 2, col, 1, 6 if k == "dryline" else 7, k != "dryline")
    if k == "arrow": a, b = q[-1], np.array(at(max(0, d[-1] - 12))) / [sx, sy]; ax.annotate("", a, b, arrowprops=dict(arrowstyle="-|>", color=col, lw=c["w"] * .8, mutation_scale=18), zorder=6)
    if c["t"]: x, y = at(d[-1] / 2); ax.annotate(c["t"], (x / sx, y / sy), (0, 10), textcoords="offset points", color="#fff", ha="center", fontsize=9, weight="bold", path_effects=dark)


def scene(layers, area, width, height, index=0, labels=(), notes=(), outlines=True, scale=None, background="#000000", tilt=None, turn=None, stretch=None):
    """One map as a picture, drawn from its layers: images, color pictures, contours, points, wind and 3-D. Returns a PIL image.

    tilt, turn and stretch are for 3-D layers, which are seen from the side on a flat map.
    """
    import json
    from PIL import Image
    from . import render3d
    from .session import BLOBS
    solid = None
    if any(l._s["kind"] in render3d.DEEP and l._s["visible"] and l._s["opacity"] for l in layers):
        wide = max((area[3] - area[2]) * np.cos(np.radians((area[0] + area[1]) / 2)), area[1] - area[0]) > 18; k = (area[1] - area[0]) / max(1e-6, (area[3] - area[2]) * max(.2, np.cos(np.radians((area[0] + area[1]) / 2)))); gw = int(min(2400, 1.6 * max(width, height)) / max(1, k)); ground = scene([l for l in layers if l._s["kind"] not in render3d.DEEP], area, max(64, gw), max(64, int(gw * k)), index, notes=[q for q in notes if q["lat"] is not None], outlines=outlines, background="#20272d" if background == "#0b0d0f" else background)
        solid = render3d.draw(layers, area, width, height, ground, index, tilt if tilt is not None else 42 if wide else 55, turn if turn is not None else 0 if wide else -18, stretch, background); layers, outlines, notes = (), False, [q for q in notes if q["lat"] is None]
    s, n, w, e = area; f = _figure(width, height); f.set_facecolor(background); ax = f.add_axes([0, 0, 1, 1]); ax.set_facecolor(background); ax.axis("off"); blob = lambda h: json.loads((BLOBS / h).read_bytes()); mid = (w + e) / 2; near = lambda x: x + 360 * np.round((mid - x) / 360)
    if solid is not None: ax.imshow(np.asarray(solid), extent=(w, e, s, n), aspect="auto", interpolation="nearest")
    for l in layers:
        d = l._s
        if not d["visible"]: continue
        k = d["kind"]; fr = d["frames"][min(index, len(d["frames"]) - 1)]; a = d["opacity"]
        if k in ("image", "rgb"):
            sets = l.fields
            try:
                if k == "image":
                    v = to_grid(sets[min(index, len(sets) - 1)], (s, n, w, e), width); h = d.get("hide"); v = v if h is None else np.where(v < h, np.nan, v); lo, hi = d["range"]; lut = np.frombuffer(base64.b64decode(d["rgb"]), "u1").reshape(256, 3); p = np.zeros((*v.shape, 4), "u1"); p[..., :3] = lut[np.clip(np.nan_to_num((v - lo) / (hi - lo)) * 256, 0, 255).astype(int)]; p[..., 3] = np.isfinite(v) * 255
                else:
                    base = sets[min(index, len(sets) - 1)]; c = [np.fromfile(BLOBS / h, "<f4").reshape(fr["ny"], fr["nx"]) for h in fr["values"]]; q = fr["step"]; from .field import Field
                    g = [to_grid(Field(np.where(x < -1e29, np.nan, x), base.lat[::q, ::q], base.lon[::q, ::q]), (s, n, w, e), width) for x in c]; p = np.zeros((*g[0].shape, 4), "u1")
                    for i, (x, (lo, hi)) in enumerate(zip(g, d["ranges"])): p[..., i] = np.nan_to_num(np.clip((x - lo) / (hi - lo), 0, 1) ** (1 / d.get("gamma", 1))) * 255
                    p[..., 3] = np.isfinite(np.stack(g)).all(0) * 255
                ax.imshow(p, extent=(w, e, s, n), aspect="auto", interpolation="nearest", alpha=a)
            except ValueError as x:
                if "cover" not in str(x): raise
        elif k == "contour":
            lut = np.frombuffer(base64.b64decode(d["rgb"]), "u1").reshape(256, 3) / 255 if d.get("rgb") else None
            for c in blob(fr["lines"]):
                q = np.array(c["xy"], float); q[:, 0] += 360 * np.round((mid - q[:, 0].mean()) / 360); col = d["color"] or (lut[int(np.clip((c["z"] - d["range"][0]) / (d["range"][1] - d["range"][0]) * 255, 0, 255))] if lut is not None else "#fff")
                for turn in (-360, 0, 360):                                  # a line right round the world shows on both sides
                    if q[:, 0].max() + turn > w and q[:, 0].min() + turn < e: ax.plot(q[:, 0] + turn, q[:, 1], color=col, lw=d["width"], alpha=a, scalex=False, scaley=False)
                if d.get("labels") and len(q) > 50 and w < q[len(q) // 2, 0] < e and s < q[len(q) // 2, 1] < n: ax.text(*q[len(q) // 2], f"{c['z']:g}", color=col, fontsize=8, ha="center", clip_on=True)
        elif k == "points":
            lut = np.frombuffer(base64.b64decode(d["rgb"]), "u1").reshape(256, 3) / 255 if d.get("rgb") else None
            for c in blob(fr["points"]):
                x, y = near(c["p"][0]), c["p"][1]; col = d["color"] or (lut[int(np.clip((c["v"] - d["range"][0]) / (d["range"][1] - d["range"][0]) * 255, 0, 255))] if lut is not None and c["v"] is not None else "#ffd23f")
                if s < y < n and w < x < e: ax.plot(x, y, "o", color=col, ms=c.get("s", d["size"]), alpha=a); c["t"] and ax.annotate(c["t"], (x, y), (0, 6), textcoords="offset points", color="#fff", fontsize=9, ha="center")
        elif k == "drawing":
            for c in blob(fr["shapes"]): _shape(ax, c, near, (s, n, w, e), width, height, a)
        elif k == "stations":
            used = set()
            for c in blob(fr["points"]):
                x, y = near(c["p"][0]), c["p"][1]; q = int((x - w) / (e - w) * width / 44), int((y - s) / (n - s) * height / 34)
                if not (s < y < n and w < x < e) or q in used: continue
                used.add(q); ax.plot(x, y, "o", mfc="none", mec="#fff", ms=5); c["t"] is not None and ax.annotate(str(c["t"]), (x, y), (-6, 4), textcoords="offset points", color="#ff9a8a", fontsize=8, ha="right"); c["d"] is not None and ax.annotate(str(c["d"]), (x, y), (-6, -10), textcoords="offset points", color="#7fe08f", fontsize=8, ha="right")
                if c.get("g"): from metpy.plots.wx_symbols import wx_symbol_font; ax.text(x, y, c["g"], fontproperties=wx_symbol_font, fontsize=14, color="#ffd76a", ha="left", va="center", clip_on=True)
        elif k == "wind":
            uv = np.fromfile(BLOBS / fr["uv"], "<f4").reshape(fr["h"], fr["w"], 2); X, Y = near(np.linspace(fr["west"], fr["east"], fr["w"])), np.linspace(fr["north"], fr["south"], fr["h"]); X, Y = np.meshgrid(X, Y); m = (X > w) & (X < e) & (Y > s) & (Y < n) & (uv[..., 0] > -1e29); q = max(1, int(np.sqrt(m.sum() / 500))); g = np.zeros_like(m); g[::q, ::q] = True; m &= g; c = 1 if "kt" in str(d["unit"]) or "knot" in str(d["unit"]) else 1.943844; ax.barbs(X[m], Y[m], uv[..., 0][m] * c, uv[..., 1][m] * c, length=5, lw=.7, color=d["color"] or "#fff")
    if outlines: _outlines(ax, area)
    ax.set_xlim(w, e); ax.set_ylim(s, n)
    for q in notes:
        kw = dict(color=q["color"], fontsize=q["size"] * .75, weight="bold" if q["bold"] else "normal", ha="center", va="center", bbox=dict(facecolor=q["back"], edgecolor="none", pad=2) if q["back"] else None)
        if q["lat"] is not None: ax.text(near(q["lon"]), q["lat"], q["text"], clip_on=True, **kw)
        else: f.text(q["element"] / width, 1 - q["line"] / height, q["text"], **kw)
    for i, q in enumerate(reversed(list(labels))): f.text(.5, (6 + i * 18) / height, q["text"], color=q["color"], fontsize=q["size"] * .8, ha="center", va="bottom")
    if scale:
        l = scale["layer"]; lo, hi = l.range; up = str(scale.get("placement", "Top")).lower(); pos = {"top": [.2, .95, .6, .025], "bottom": [.2, .09, .6, .025], "left": [.02, .2, .02, .6], "right": [.9, .2, .02, .6]}.get(up, [.2, .95, .6, .025]); b = f.add_axes(pos); side = up in ("left", "right"); g = np.linspace(0, 1, 256); b.imshow(g[:, None] if side else g[None], cmap=_cmap(l._s["rgb"]), aspect="auto", origin="lower", extent=(0, 1, lo, hi) if side else (lo, hi, 0, 1)); col = scale.get("color") or "#fff"; b.tick_params(colors=col, labelsize=(scale.get("size") or 10) * .75, length=3); (b.set_xticks if side else b.set_yticks)([]); side and b.yaxis.tick_right()
        if scale.get("unit") and l.field is not None and l.field.unit: b.set_title(l.field.unit, fontsize=8, color=col, pad=2)
    b = io.BytesIO(); f.savefig(b, format="png", facecolor=background); b.seek(0); return Image.open(b).convert("RGB")


def frame_area(panel, width, height):
    """South, north, west, east to draw for a panel: where look() points it, or else what is on it."""
    v, b = panel.view or {}, None
    if v.get("box"): w, e, s, n = v["box"]; b = s, n, w, e
    elif "zoom" in v: d = 1000 / (512 * 2 ** v["zoom"]) * 360; k = max(.1, np.cos(np.radians(v["lat"]))); b = v["lat"] - d * k * height / width / 2, v["lat"] + d * k * height / width / 2, v["lon"] - d / 2, v["lon"] + d / 2
    else:
        got = []
        for l in panel.layers:
            q = l._s.get("box") or l._s.get("bounds") or (l._s["frames"][0].get("mesh") or {}).get("bounds")
            if l._s["visible"] and q: got.append((q[2], q[3], q[0], q[1]))
        deep = [(l._s["box"][2], l._s["box"][3], l._s["box"][0], l._s["box"][1]) for l in panel.layers if l._s["visible"] and l._s.get("box")]; b = (deep or got or [(-85, 85, -180, 180)])[0]
        if deep: s, n = min(q[0] for q in deep), max(q[1] for q in deep); w, e = min(q[2] for q in deep), max(q[3] for q in deep); my, mx = (n - s) * .08, (e - w) * .08; return max(-85, s - my), min(85, n + my), w - mx, e + mx
    s, n, w, e = b; k = max(.1, np.cos(np.radians((s + n) / 2))); hw, hh, a = (e - w) / 2 * k, (n - s) / 2, width / height; hw, hh = max(hw, hh * a), max(hh, hw / a); y, x = (s + n) / 2, (w + e) / 2; return max(-89.0, y - hh), min(89.0, y + hh), x - min(180, hw / k), x + min(180, hw / k)


def save_picture(path, width=1200, height=800, frame=None, panel=None, tilt=None, turn=None, title=None):
    """Saves a map as a picture without needing the page, 3-D layers included: png, jpg, or gif for a loop.

    It shows what look() points at, or everything on the map. frame picks one time of a loop, counting from 0. tilt and turn lean 3-D views. title replaces the layer's name.
    """
    from pathlib import Path
    from .session import S
    p, q = Path(path).expanduser(), panel or S["active"]; end = p.suffix.lower()
    if q is None or not q.layers: raise ValueError("There is nothing on the map to save")
    if end not in (".png", ".jpg", ".jpeg", ".gif"): raise ValueError("The name needs to end in .png, .jpg or .gif")
    if not (50 <= width <= 6000 and 50 <= height <= 6000): raise ValueError("width and height can be 50 to 6000")
    n = max(len(l._s["frames"]) for l in q.layers); area = frame_area(q, width, height); v = q.view or {}; lean = bool(v.get("tilt"))
    def one(i):
        top = next((l for l in reversed(q.layers) if l._s["visible"] and l._s["kind"] in ("image", "mist", "paths3d", "wall") or l._s["visible"] and l._s["kind"] == "solid" and not l._s.get("color")), None); t = next((l._s["frames"][min(i, len(l._s["frames"]) - 1)].get("time") for l in reversed(q.layers) if l._s["visible"] and l._s["frames"][0].get("time")), None); on = [l for l in reversed(q.layers) if l._s["visible"]]; name = title or next((l.name for l in on if l._s["kind"] not in ("drawing", "points", "contour", "stations", "wind")), on[0].name if on else "")
        return scene(q.layers, area, width, height, i, labels=[dict(text=f"{name}{'  ' + t[:16].replace('T', ' ') + ' UTC' if t else ''}", color="#ffffff", size=14)], scale=dict(layer=top, placement="Top", unit=True) if top is not None else None, background="#0b0d0f", tilt=tilt if tilt is not None else v["tilt"] if lean else None, turn=turn if turn is not None else v.get("turn") if lean else None, stretch=q.stretch)
    if end == ".gif" and n > 1 and frame is None:
        fs = [one(i) for i in range(n)]; fs[0].save(p, save_all=True, append_images=fs[1:], duration=250, loop=0)
    else: one(n - 1 if frame is None else range(n)[frame]).save(p)
    return str(p.resolve())
