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
    la, lo = field.lat, (field.lon - c + 180) % 360 - 180; m = 2 * (n - s) / h + 0.2; ok = np.isfinite(la) & np.isfinite(lo) & (la > s - m) & (la < n + m) & (np.abs(lo) < (e - w) / 2 + m / mid)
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
        for l in spec["lines"]: ax.plot(num(l["x"]), num(l["y"]), lw=1.4, label=l["name"])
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
