"""What is on screen. show() puts fields on the map; layers can be changed afterwards and the map follows."""
import base64, hashlib, json, os
from pathlib import Path
import numpy as np
from .engine import RUN, ROOT
from .field import Field
from .nexrad import PRODUCTS, RadarVolume

MIME = "application/vnd.weather.session+json"
CHART = "application/vnd.weather.chart+json"
_cat = json.loads((ROOT / "studio" / "data" / "catalog.json").read_text())
TABLES = {}
for _t in _cat["tables"]: TABLES.setdefault(_t["name"], _t)
BLOBS = RUN / "blobs"
MAX = 4096          # larger images are thinned for display; the Field keeps every pixel


def _blob(a):
    b = np.ascontiguousarray(a).tobytes()
    h = hashlib.blake2b(b, digest_size=12).hexdigest()
    p = BLOBS / h
    if not p.exists():
        BLOBS.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}"); tmp.write_bytes(b); tmp.rename(p)
    return h


def color_table(name, colors):
    """Adds a color table under a name, from a list of colors such as '#ff8800' or (r, g, b) rows. Use the name as cmap afterwards."""
    from matplotlib.colors import to_rgb
    a = np.array([to_rgb(c) if isinstance(c, str) else np.asarray(c, float)[:3] for c in colors]); a = a / 255 if a.max() > 1 else a
    if len(a) < 2: raise ValueError("A color table needs at least two colors")
    i = (np.arange(256) * len(a)) // 256 if len(a) <= 64 else np.linspace(0, len(a) - 1, 256).round().astype(int)
    TABLES[name] = {"name": name, "cat": "Yours", "rgb": base64.b64encode((a[i] * 255).round().astype("u1").tobytes()).decode()}; return name


def cmaps(search=""):
    """Names of the color tables, built in and matplotlib's."""
    import matplotlib
    return [n for n in [*TABLES, *matplotlib.colormaps] if search.lower() in n.lower()]


def _table(cmap):
    """256 RGB bytes for a table name, a matplotlib colormap, or an (n, 3) array."""
    if isinstance(cmap, str) and cmap in TABLES: return cmap, TABLES[cmap]["rgb"]
    if isinstance(cmap, (list, np.ndarray)):
        a = np.asarray(cmap, float); a = a / 255 if a.max() > 1 else a
        i = np.linspace(0, len(a) - 1, 256)
        rgb = np.stack([np.interp(i, np.arange(len(a)), a[:, c]) for c in range(3)], 1); name = "custom"
    else:
        import matplotlib
        try: m = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
        except KeyError:
            near = cmaps(cmap.split()[0])[:5]
            raise ValueError(f"No color table called {cmap!r}." + (f" Similar: {', '.join(near)}" if near else " Use cmaps('word') to search.")) from None
        rgb = m(np.linspace(0, 1, 256))[:, :3]; name = m.name
    return name, base64.b64encode((rgb * 255).round().astype("u1").tobytes()).decode()


def _snap(la, lo, rows, cols, mla, mlo, uv):
    """Moves mesh corners that fall off the earth back to its edge, so the edge is smooth and not a staircase."""
    ok = np.isfinite(la) & np.isfinite(lo); ny, nx = la.shape; good = ok[np.ix_(rows, cols)]
    if good.all() or not good.any(): return
    for i, j in np.argwhere(~good):
        best = None
        for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b = i + di, j + dj
            if not (0 <= a < len(rows) and 0 <= b < len(cols)) or not good[a, b]: continue
            n = max(abs(rows[a] - rows[i]), abs(cols[b] - cols[j])) + 1
            r, c = np.linspace(rows[i], rows[a], n).round().astype(int), np.linspace(cols[j], cols[b], n).round().astype(int)
            k = int(np.argmax(ok[r, c]))
            if best is None or k / n < best[0]: best = k / n, r[k], c[k]
        if best: _, r, c = best; mla[i, j], mlo[i, j] = la[r, c], lo[r, c]; uv[i, j] = (c + 0.5) / nx, (r + 0.5) / ny


def _mesh(f):
    """A coarse grid of pixel locations. Scanning instruments get one strip per scan, so overlapping scans stay correct."""
    if "mesh" in f._nav.__dict__: return f._nav.mesh
    la, lo = f.lat, f.lon; ny, nx = f.shape
    cols = np.unique(np.linspace(0, nx - 1, min(nx, 193)).round().astype(int))
    if f.scan and ny >= 2 * f.scan:
        top = np.arange(0, ny - f.scan + 1, f.scan); a, b = top, top + f.scan - 1
        def edge(z):
            # reach half a pixel past the scan so neighbouring scans meet
            s = (z[b][:, cols] - z[a][:, cols]) / (f.scan - 1) / 2
            return np.stack([z[a][:, cols] - s, z[b][:, cols] + s], 1).reshape(-1, len(cols))
        mla, mlo = edge(la), edge(lo); v = np.stack([a, b + 1], 1).ravel() / ny; strips = True
    else:
        rows = np.unique(np.linspace(0, ny - 1, min(ny, 193)).round().astype(int))
        mla, mlo, v, strips = la[np.ix_(rows, cols)], lo[np.ix_(rows, cols)], (rows + 0.5) / ny, False
    uv = np.stack(np.broadcast_arrays(((cols + 0.5) / nx)[None], v[:, None]), -1).astype("<f4")
    if not strips: _snap(la, lo, rows, cols, mla, mlo, uv)
    m = np.stack([mlo, mla], -1).astype("<f4"); m[~np.isfinite(m).all(-1)] = 9999
    f._nav.mesh = {"ll": _blob(m), "w": len(cols), "h": len(v), "uv": _blob(uv), "strips": strips}
    ok = np.isfinite(la) & np.isfinite(lo)
    f._nav.mesh["bounds"] = [float(np.percentile(lo[ok], q)) for q in (0.5, 99.5)] + [float(np.percentile(la[ok], q)) for q in (0.5, 99.5)] if ok.any() else None
    return f._nav.mesh


def _frame(f):
    k = max(1, int(np.ceil(max(f.shape) / MAX)))
    v = f.values[::k, ::k]
    v = np.where(np.isfinite(v), v, np.float32(-1e30)).astype("<f4")
    return {"time": f.time, "values": _blob(v), "nx": v.shape[1], "ny": v.shape[0], "step": k, "mesh": _mesh(f)}


def _auto(f, lo=2, hi=98):
    v = f.values[:: max(1, f.shape[0] // 400), :: max(1, f.shape[1] // 400)]; v = v[np.isfinite(v)]
    if not len(v): return [0.0, 1.0]
    a, b = np.percentile(v, [lo, hi]); b = b if b > a else a + 1
    return [float(f"{a:.4g}"), float(f"{b:.4g}")]


def _style(f, cmap, range):
    n = f.name.lower(); p = f.meta.get("product") or f.meta.get("style")
    if p: return cmap or PRODUCTS[p][3], [float(x) for x in range or PRODUCTS[p][4]]
    if cmap is None:
        if " - " in f.name: cmap = "RdBu_r"
        elif f.unit == "K": cmap = "ABI_WV_8-10" if "water vapor" in n else "ABI IR Temperature"
        elif f.unit == "%" or "reflect" in n or (f.meta.get("granule") is not None and f.unit is None): cmap = "Gray scale"
        else: cmap = "viridis"
    if range is None:
        if cmap in ("ABI IR Temperature", "ABI_WV_8-10"): range = [163, 330]
        elif " - " in f.name: m = max(map(abs, _auto(f))); range = [-m, m]
        else: range = _auto(f)
    return cmap, [float(x) for x in range]


class Layer:
    """One thing on a map. Set .cmap, .range, .opacity, .visible or .name and the map changes."""
    _n = 0
    def __init__(self, panel, spec, fields=None):
        Layer._n += 1
        self.id, self.panel, self._s, self.fields = f"l{Layer._n}", panel, spec, fields
    def _set(self, k, v): self._s[k] = v; _publish()
    name = property(lambda s: s._s["name"], lambda s, v: s._set("name", str(v)))
    opacity = property(lambda s: s._s["opacity"], lambda s, v: s._set("opacity", float(min(1, max(0, v)))))
    visible = property(lambda s: s._s["visible"], lambda s, v: s._set("visible", bool(v)))
    @property
    def range(self): return tuple(self._s["range"]) if self._s.get("range") else None
    @range.setter
    def range(self, r):
        a, b = r
        if not b > a: raise ValueError("range needs (low, high)")
        self._set("range", [float(a), float(b)])
    @property
    def cmap(self): return self._s.get("cmap")
    @cmap.setter
    def cmap(self, c): self._s["cmap"], self._s["rgb"] = _table(c); _publish()
    @property
    def gamma(self): return self._s.get("gamma")
    @gamma.setter
    def gamma(self, g): self._set("gamma", float(g))
    @property
    def hide_below(self):
        """Values under this are left empty, so weak radar echoes do not cover the map. None shows everything."""
        return self._s.get("hide")
    @hide_below.setter
    def hide_below(self, v): self._set("hide", None if v is None else float(v))
    def _sweep(self, product=None, tilt=None):
        m = self.field.meta if self.field is not None else {}
        if "radar" not in m: raise ValueError("This layer is not a radar sweep")
        old = m["product"]; product = product or old; vs = [f.meta["radar"] for f in self.fields]; p = vs[-1]._product(product)
        if tilt is None: at = vs[-1].tilts(old)[m["tilt"]]; tilt = min(range(len(vs[-1].tilts(p))), key=lambda i: abs(vs[-1].tilts(p)[i] - at))
        fs = [v.get(p, int(tilt)) for v in vs]; self.fields = fs; self._s.update(name=fs[-1].name, unit=fs[-1].unit, frames=[_frame(f) for f in fs])
        if p != old:
            c, r = _style(fs[-1], None, None); self._s["cmap"], self._s["rgb"] = _table(c); self._s.update(range=r, hide=PRODUCTS[p][5])
        _publish()
    @property
    def tilt(self):
        """For radar: which sweep is shown, counting up from 0, the lowest."""
        return self.field.meta.get("tilt") if self.field is not None else None
    @tilt.setter
    def tilt(self, t): self._sweep(tilt=t)
    @property
    def product(self):
        """For radar: reflectivity, velocity, width, zdr, correlation or phase."""
        return self.field.meta.get("product") if self.field is not None else None
    @product.setter
    def product(self, p): self._sweep(product=p)
    @property
    def field(self): return self.fields[-1] if self.fields else None
    @property
    def channel(self):
        """For granules: the band or wavenumber on display. Set it to change channel."""
        g = self.field.meta.get("granule") if self.field is not None else None
        return g.label(self.field.meta["channel"]) if g else None
    @channel.setter
    def channel(self, k):
        g = self.field.meta.get("granule")
        if g is None: raise ValueError("This layer does not come from a granule")
        f = g[k]; same = f.unit == self._s["unit"]
        self.fields = [f]; self._s.update(name=f.name, unit=f.unit, frames=[_frame(f)], channel=f.meta["channel"])
        if not same:
            c, r = _style(f, None, None); self._s["cmap"], self._s["rgb"] = _table(c); self._s["range"] = r
        _publish()
    @property
    def stretch(self):
        """For 3-D layers: how many times taller than real life this map draws them. None picks a good value."""
        return self.panel.stretch
    @stretch.setter
    def stretch(self, v): self.panel.stretch = None if v is None else float(v); _publish()
    @property
    def density(self): return self._s.get("density")
    @density.setter
    def density(self, v): self._set("density", float(max(0, v)))
    @property
    def color(self): return self._s.get("color")
    @color.setter
    def color(self, c):
        from .solid import _hex
        self._set("color", None if c is None else _hex(c))
    @property
    def shapes(self):
        """For drawings: every shape, as dicts. The k is its kind and c its (lon, lat) points."""
        if self._s["kind"] != "drawing": raise ValueError("This layer is not a drawing")
        return json.loads((BLOBS / self._s["frames"][-1]["shapes"]).read_bytes())
    def _shapes(self, l):
        from .drawing import _store
        self._s["frames"] = [*self._s["frames"][:-1], {**self._s["frames"][-1], "shapes": _store(l)}]
    def _pick(self, i):
        l = self.shapes
        if not 0 <= i < len(l): raise IndexError(f"This drawing has {len(l)} shapes, counted from 0")
        return l, l[i]
    def flip(self, i):
        """For drawings: points the teeth of a front the other way."""
        l, s = self._pick(i); s["c"].reverse(); s["xy"].reverse(); self._shapes(l); _publish()
    def move(self, i, points):
        """For drawings: gives a shape new (lat, lon) points."""
        from .drawing import _shape
        l, s = self._pick(i); l[i] = _shape(s["k"], points, s["t"], s["color"], s["w"], s["s"]); self._shapes(l); _publish()
    def erase(self, i):
        """For drawings: takes out one shape."""
        l, _ = self._pick(i); del l[i]
        if l: self._shapes(l); _publish()
        else: self.remove()
    def save(self, path):
        """Writes this layer to a file: .kmz for Google Earth (loops keep their times), or .nc for the data itself."""
        from .export import save
        if self._s["kind"] != "image" or not self.fields: raise ValueError("Only images from data can be saved this way. Export image saves the whole map as a picture")
        return save(path, self.fields, self._s["rgb"], self._s["range"], self._s.get("hide"), self.name)
    def remove(self):
        if self in self.panel.layers: self.panel.layers.remove(self)
        _publish()
    def __repr__(self): return f"<Layer {self.name!r}>"


class Panel:
    _n = 0
    def __init__(self): Panel._n += 1; self.id, self.layers, self.view, self.stretch, self.flight = f"p{Panel._n}", [], None, None, None
    def __getitem__(self, name):
        for l in reversed(self.layers):
            if l.name == name or l.id == name: return l
        raise KeyError(f"No layer called {name!r}. Layers: {', '.join(l.name for l in self.layers)}")
    def close(self):
        if self in panels: panels.remove(self)
        if S["active"] is self: S["active"] = panels[-1] if panels else None
        _publish()
    def __repr__(self): return f"<Panel {self.id}: {', '.join(l.name for l in self.layers) or 'empty'}>"


panels = []
S = {"active": None, "hold": 0}


def layer(name):
    """Finds a layer by name or id on any map."""
    for p in [S["active"], *panels]:
        for l in reversed(p.layers if p else []):
            if name in (l.id, l.name): return l
    raise KeyError(f"No layer called {name!r}")


def _granule(l):
    f = l.field
    g = f.meta.get("granule") if f is not None else None
    if g is None: return None
    if not hasattr(g, "_desc"):
        g._id_ = f"g{id(g):x}"
        g._desc = {"id": g._id_, "name": g.name, "axis": g.axis, "coords": [round(float(x), 4) for x in g.coords], "bands": g.bands, **({"labels": [g.label(i) for i in range(len(g.coords))]} if g.axis == "channel" else {})}
    GRANULES[g._id_] = g
    return g._desc


GRANULES = {}


def state():
    gs, out = {}, []
    for p in panels:
        ls = []
        for l in p.layers:
            d = {"id": l.id, **l._s}; g = _granule(l)
            if g: gs[g["id"]] = g; d["granule"] = g["id"]; d["channel"] = l.field.meta["channel"]
            r = l.field.meta.get("radar") if l.field is not None else None
            if r is not None: d["radar"] = {"site": r.site, "products": r.products, "tilts": r.tilts(l.product), "product": l.product, "tilt": l.tilt}
            if l.field is not None and "grid" in l.field.meta: d["grid"] = len(l.field.meta["grid"].variables[l.field.meta["variable"]]["levels"]) > 1
            ls.append(d)
        out.append({"id": p.id, "layers": ls, "view": p.view, "stretch": p.stretch, "flight": p.flight})
    return {"panels": out, "active": S["active"].id if S["active"] else None, "granules": gs, "project": S.get("project")}


def _publish():
    if S["hold"]: return
    try:
        from IPython.display import publish_display_data
        from IPython import get_ipython
    except ImportError: return
    if get_ipython() is not None and os.environ.get("STUDIO_KERNEL"): publish_display_data({MIME: state()})


def new_map():
    """Starts an empty map and makes it the active one."""
    p = Panel(); panels.append(p); S["active"] = p; _publish(); return p


def clear():
    """Removes every map."""
    panels.clear(); S["active"] = None; _publish()


def look_box(south, north, west, east):
    """Points the active map at an area."""
    if not (-90 <= south < north <= 90): raise ValueError("south needs to be less than north, both from -90 to 90")
    if east <= west: east += 360
    p = _target(False); p.view = {"n": (p.view or {"n": 0})["n"] + 1, "box": [float(west), float(east), float(south), float(north)]}; _publish()


def outlines(shapes, color=None, values=None, cmap="turbo", range=None, width=2, name="Shapes", unit=None, new=False):
    """Draws shapes from GeoJSON: a file, a web address, or the parsed dict. values names a property to color them by."""
    if not isinstance(shapes, dict):
        s = str(shapes)
        if "://" in s:
            from .obs import _get
            t = _get(s).decode("utf-8", "replace")
        else: t = Path(s).expanduser().read_text(errors="replace")
        shapes = json.loads(t)
    out, vs = [], []
    def rings(g):
        t, c = (g or {}).get("type"), (g or {}).get("coordinates") or []
        return [c] if t == "LineString" else c if t in ("Polygon", "MultiLineString") else [r for q in c for r in q] if t == "MultiPolygon" else [r for q in g.get("geometries", []) for r in rings(q)] if t == "GeometryCollection" else []
    def prop(f):
        for k in (f.get("properties") or {}, *((m for m in (f.get("models") or {}).values() if isinstance(m, dict)))):
            for a, b in k.items():
                if a.lower() == str(values).lower():
                    try: return float(str(b).rstrip("% "))
                    except ValueError: pass
        return None
    for f in shapes.get("features", [shapes]):
        v = prop(f) if values else None
        for r in rings(f.get("geometry", f)):
            q = np.asarray([p[:2] for p in r], float)
            if len(q) > 1:
                for part in _cut(q[:, 1], q[:, 0]): out.append({**part, "z": v if v is not None else 0})
                vs.append(v)
    if not out: raise ValueError("There are no shapes in that file")
    ok = [v for v in vs if v is not None]; xy = np.concatenate([p["xy"] for p in out]); s = {"kind": "contour", "name": name, "unit": unit, "color": color or (None if ok else "#ffd23f"), "width": float(width), "labels": False, "bounds": _bounds(xy[:, 1], xy[:, 0]), "frames": [{"time": None, "lines": _blob(np.frombuffer(json.dumps(out).encode(), "u1"))}]}
    if s["color"] is None: s["cmap"], s["rgb"] = _table(cmap); r = range or (min(ok), max(ok)); s["range"] = [float(r[0]), float(r[1]) if r[1] > r[0] else float(r[0]) + 1]
    return _add(s, None, new, name)


def look(lat, lon, zoom=4, tilt=0, turn=0):
    """Points the active map at a place. zoom runs from 1 (whole globe) to about 10 (a city), tilt leans the view up to 75 degrees, turn is the compass direction at the top."""
    if not (-90 <= lat <= 90 and -360 <= lon <= 360): raise ValueError("lat runs from -90 to 90 and lon from -180 to 180")
    p = _target(False); n = (p.view or {"n": 0})["n"] + 1; p.view = {"n": n, "lat": float(lat), "lon": float(lon), "zoom": float(min(14, max(0, zoom))), "tilt": float(min(75, max(0, tilt))), "turn": float(turn)}; _publish()


def _target(new): return new_map() if new or S["active"] is None else S["active"]


def _add(spec, fields, new, name=None):
    S["hold"] += 1
    try:
        p = _target(new)
        if name: spec["name"] = name
        l = Layer(p, {"opacity": 1.0, "visible": True, **spec}, fields); p.layers.append(l)
    finally: S["hold"] -= 1
    _publish(); return l


def show(field, cmap=None, range=None, name=None, opacity=1.0, new=False):
    """Draws a Field or a radar scan on the map, or a list of them as an animation. Returns a Layer.

    cmap: a color table name (see cmaps()).  range: (low, high).  new=True opens another map.
    """
    from .data import Granule, Collection
    if isinstance(field, Granule): field = field[field._key(list(field.bands)[-1]) if field.bands else float(field.coords[len(field.coords) // 2])]
    if isinstance(field, Collection): raise TypeError(f"This file has several fields. Pick one, for example show(file[{field.keys()[0]!r}])")
    fs = [f[f.products[0]] if isinstance(f, RadarVolume) else f for f in (field if isinstance(field, (list, tuple)) else [field])]
    if not fs or not all(isinstance(f, Field) for f in fs): raise TypeError("show() needs a Field, or a list of Fields for an animation")
    if range is not None and not range[1] > range[0]: raise ValueError("range needs (low, high)")
    p = fs[-1].meta.get("product") or fs[-1].meta.get("style"); hide = PRODUCTS[p][5] if p else None
    c, r = _style(fs[-1], cmap, range); c, rgb = _table(c)
    return _add({"kind": "image", "name": fs[-1].name, "unit": fs[-1].unit, "cmap": c, "rgb": rgb, "range": r, "opacity": float(opacity), "hide": hide, "frames": [_frame(f) for f in fs]}, fs, new, name)


def rgb(red, green, blue, ranges=None, gamma=1.0, name="RGB", new=False):
    """Combines three Fields into a color image. ranges is three (low, high) pairs; reversed pairs are fine. Three lists of the same length make a loop."""
    if isinstance(red, (list, tuple)):
        if not len(red) == len(green) == len(blue) > 0: raise ValueError("The three lists need the same length")
        sets = [_line_up(*x) for x in zip(red, green, blue)]
    else: sets = [_line_up(red, green, blue)]
    last = sets[-1]; rs = [[float(a) for a in r] for r in (ranges or [_auto(f) for f in last])]; frames = []
    for fs in sets: fr = [_frame(f) for f in fs]; frames.append({**fr[0], "values": [x["values"] for x in fr]})
    return _add({"kind": "rgb", "name": name, "unit": None, "ranges": rs, "gamma": float(gamma), "labels": [f.name for f in last], "frames": frames}, [s[0] for s in sets], new, name)


def _line_up(*fs):
    """Brings three fields to the size of the smallest by averaging."""
    if len({f.shape for f in fs}) > 1:
        n = min(f.shape[0] for f in fs); small = next(f for f in fs if f.shape[0] == n); out = []
        for f in fs:
            k = f.shape[0] / n
            if abs(k - round(k)) > 0.02 or abs(f.shape[1] / small.shape[1] - k) > 0.05: raise ValueError(f"These fields do not line up: {', '.join(str(f.shape) for f in fs)}. Load them at the same detail.")
            k = round(k); out.append(f if k == 1 else small.like(f.values[: n * k, : small.shape[1] * k].reshape(n, k, small.shape[1], k).mean((1, 3)), f.name, f.unit))
        fs = out
    return fs


def contour(field, levels=10, color=None, cmap=None, width=1.4, name=None, labels=True, new=False):
    """Contour lines. levels is a count, or a list of values. A list of Fields makes a loop."""
    import contourpy
    if isinstance(field, (list, tuple)):
        if not field: raise ValueError("contour() needs a Field, or a list of them")
        if not np.iterable(levels): from matplotlib.ticker import MaxNLocator; levels = MaxNLocator(int(levels)).tick_values(*np.nanpercentile(np.concatenate([f.values[::4, ::4].ravel() for f in field]), [1, 99]))
        S["hold"] += 1
        try: ls = [contour(f, levels, color, cmap, width, name, labels, new and not i) for i, f in enumerate(field)]; l = ls[0]; l._s["frames"] = [x._s["frames"][0] for x in ls]; l.fields = list(field); p = l.panel; p.layers = [x for x in p.layers if x not in ls[1:]]
        finally: S["hold"] -= 1
        _publish(); return l
    f = field; k = max(1, int(np.ceil(max(f.shape) / 700))); v = f.values[::k, ::k]
    lv = np.asarray(levels, float) if np.iterable(levels) else None
    if lv is None:
        from matplotlib.ticker import MaxNLocator
        lv = MaxNLocator(int(levels)).tick_values(*np.nanpercentile(v, [1, 99]))
    gen = contourpy.contour_generator(z=np.ma.masked_invalid(v)); la, lo = f.lat[::k, ::k], f.lon[::k, ::k]; ok = np.isfinite(lo); lo = np.where(ok, np.degrees(np.unwrap(np.radians(np.where(ok, lo, 0)), axis=1)), np.nan) if ok.all() else lo     # no jump where longitudes start again
    from scipy.ndimage import map_coordinates
    feats = []
    for z in lv:
        for ln in gen.lines(float(z)):
            if len(ln) < 6: continue
            c = [ln[:, 1], ln[:, 0]]; y = map_coordinates(la, c, order=1, mode="nearest"); x = map_coordinates(lo, c, order=1, mode="nearest"); ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 1: feats += [{**p, "z": float(z)} for p in _cut(y[ok], x[ok])]
    s = {"kind": "contour", "name": name or f"{f.name} contours", "unit": f.unit, "range": [float(lv.min()), float(lv.max())], "color": color, "width": float(width), "labels": bool(labels), "frames": [{"time": f.time, "lines": _blob(np.frombuffer(json.dumps(feats).encode(), "u1"))}]}
    if color is None: s["cmap"], s["rgb"] = _table(cmap or "viridis"); s["range"] = s["range"] if lv.max() > lv.min() else [lv.min() - 1, lv.max() + 1]
    return _add(s, [f], new, name)


def points(lat, lon=None, values=None, text=None, cmap="viridis", range=None, size=6, color=None, name="Points", unit=None, new=False, _move=True):
    """Dots or labels at locations. size can be one number or one per dot. Also accepts a pandas table that has lat and lon columns."""
    if hasattr(lat, "columns"):
        t = lat; col = {c.lower(): c for c in t.columns}
        def pick(*n): return next((t[col[x]] for x in n if x in col), None)
        v = values; lat, lon = pick("lat", "latitude"), pick("lon", "long", "longitude")
        if lat is None or lon is None: raise ValueError("The table needs lat and lon columns")
        if isinstance(v, str): name, values = (v if name == "Points" else name), t[v]
        if isinstance(text, str) and text in t.columns: text = t[text]
    la, lo = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float)); n = len(la)
    v = None if values is None else np.atleast_1d(np.asarray(values, float))
    tx = None if text is None else [text] * n if isinstance(text, str) else [str(x) for x in text]
    ok = np.isfinite(la) & np.isfinite(lo)
    big = np.broadcast_to(np.asarray(size, float), (n,)) if np.ndim(size) else None
    d = [{**({"s": round(float(big[i]), 1)} if big is not None else {}), "p": [round(float(lo[i]), 5), round(float(la[i]), 5)], "v": None if v is None or not np.isfinite(v[i]) else float(v[i]), "t": tx[i] if tx else None} for i in np.where(ok)[0]]
    s = {"kind": "points", "name": name, "unit": unit, "size": float(np.nanmedian(size)) if np.ndim(size) else float(size), "color": color, "bounds": _bounds(la, lo) if _move else None, "frames": [{"time": None, "points": _blob(np.frombuffer(json.dumps(d).encode(), "u1"))}]}
    if v is not None and color is None:
        s["cmap"], s["rgb"] = _table(cmap); r = range or np.nanpercentile(v, [2, 98]); s["range"] = [float(r[0]), float(r[1]) if r[1] > r[0] else float(r[0]) + 1]
    return _add(s, None, new, name)


def _cut(lat, lon):
    """A path as pieces that never cross the date line."""
    la, lo = np.asarray(lat, float), np.asarray(lon, float); ok = np.isfinite(la) & np.isfinite(lo); la, lo = la[ok], (lo[ok] + 180) % 360 - 180
    if len(la) < 2: raise ValueError("A line needs at least two points")
    far = np.degrees(np.unwrap(np.radians(lo))); world = np.round((far - lo) / 360); parts = []                    # cut where it crosses the date line
    for w in np.unique(world):
        for i in np.split(np.where(world == w)[0], np.where(np.diff(np.where(world == w)[0]) > 1)[0] + 1):
            a, b = max(0, i[0] - 1), min(len(la), i[-1] + 2); parts.append({"z": 0, "xy": np.round(np.c_[far[a:b] - 360 * w, la[a:b]], 5).tolist()})
    return parts


def _bounds(la, lo):
    """West, east, south, north of some places, so the map can move to them. Handles places either side of the date line."""
    la, lo = np.asarray(la, float), np.asarray(lo, float); ok = np.isfinite(la) & np.isfinite(lo); la, lo = la[ok], lo[ok]
    if not len(la): return None
    if np.ptp(lo) > 180 and np.ptp(lo % 360) < np.ptp(lo): lo = lo % 360
    w, e, s, n = np.percentile(lo, 1), np.percentile(lo, 99), np.percentile(la, 1), np.percentile(la, 99); return [float(x) for x in (w - 0.5, e + 0.5, max(-85, s - 0.5), min(85, n + 0.5))]


def line(lat, lon, color="#ffd23f", width=2.5, name="Line", new=False):
    """A path, such as a storm track or a satellite's orbit."""
    parts = _cut(lat, lon)
    return _add({"kind": "contour", "name": name, "unit": None, "color": color, "width": float(width), "labels": False, "bounds": _bounds(lat, lon), "frames": [{"time": None, "lines": _blob(np.frombuffer(json.dumps(parts).encode(), "u1"))}]}, None, new, name)


def wind(u, v, style="flow", name="Wind", color=None, new=False):
    """Wind from eastward and northward parts. style is "flow" (moving particles) or "barbs". Two lists of the same length make a loop."""
    if isinstance(u, (list, tuple)):
        if not (isinstance(v, (list, tuple)) and len(u) == len(v) > 0): raise ValueError("u and v need the same number of times")
        S["hold"] += 1
        try: ls = [wind(a, b, style, name, color, new and not i) for i, (a, b) in enumerate(zip(u, v))]; l = ls[0]; l._s["frames"] = [x._s["frames"][0] for x in ls]; p = l.panel; p.layers = [x for x in p.layers if x not in ls[1:]]
        finally: S["hold"] -= 1
        _publish(); return l
    if u.shape != v.shape: raise ValueError("u and v need the same size")
    if style not in ("flow", "barbs"): raise ValueError('style can be "flow" or "barbs"')
    la, lo = u.lat, u.lon
    step = max(0.25, float(np.nanmax(la) - np.nanmin(la)) / 180)
    if np.allclose(la[:, 0], la[:, -1], atol=1e-3) and np.allclose(lo[0], lo[-1], atol=1e-3):
        k = max(1, round(step / max(1e-6, abs(float(la[1, 0] - la[0, 0]))))); s = np.s_[::k, ::k]
        o = np.unique(lo[0, ::k], return_index=True)[1]; y, x = la[::k, 0], lo[0, ::k][o]; uu, vv = u.values[s][:, o], v.values[s][:, o]
        if y[0] < y[-1]: y, uu, vv = y[::-1], uu[::-1], vv[::-1]
    else:
        a, b = u.regrid(step), v.regrid(step); y, x, uu, vv = a.lat[:, 0], a.lon[0], a.values, b.values
    g = np.stack([uu, vv], -1).astype("<f4"); g[~np.isfinite(g).all(-1)] = -1e30; h, w = uu.shape
    return _add({"kind": "wind", "name": name, "unit": u.unit or "m/s", "style": style, "color": color, "frames": [{"time": u.time, "uv": _blob(g), "w": w, "h": h, "west": float(x[0]), "east": float(x[-1]), "north": float(y[0]), "south": float(y[-1])}]}, None, new, name)


# ---------- charts
def _chart(spec):
    from IPython.display import publish_display_data
    publish_display_data({CHART: spec, "text/plain": f"<{spec['kind']} chart: {spec.get('title', '')}>"})


def _n(a): return [None if not np.isfinite(x) else float(f"{x:.6g}") for x in np.asarray(a, float)]


def plot_spectrum(granule, *places, pixel=None):
    """The spectrum at one or more (lat, lon) places."""
    ls = []
    for p in ([None] if pixel is not None else places):
        x, y = granule.spectrum(pixel=pixel) if p is None else granule.spectrum(*p)
        o = np.argsort(x); ls.append({"name": "pixel {}, {}".format(*pixel) if p is None else f"{p[0]:.2f}, {p[1]:.2f}", "x": _n(x[o]), "y": _n(y[o])})
    _chart({"kind": "line", "title": f"{granule.name} spectrum", "x": {"wavenumber": "Wavenumber (cm⁻¹)", "channel": "Channel"}.get(granule.axis, "Wavelength (µm)"), "y": "Brightness temperature (K)" if granule.axis != "wavelength" else "Value", "lines": ls})


def histogram(field, bins=80):
    """How many pixels have each value."""
    n, e = np.histogram(field.values[np.isfinite(field.values)], bins)
    _chart({"kind": "bar", "title": field.name, "x": f"{field.unit or 'Value'}", "y": "Pixels", "edges": _n(e), "counts": n.tolist()})


def scatter(a, b, bins=160):
    """Density plot of one field against another, with their correlation."""
    if a.shape != b.shape: raise ValueError("Both fields need the same size")
    ok = np.isfinite(a.values) & np.isfinite(b.values); x, y = a.values[ok], b.values[ok]
    if len(x) < 2: raise ValueError("These fields have no pixels in common")
    h, ex, ey = np.histogram2d(x, y, bins, [np.percentile(x, [0.1, 99.9]), np.percentile(y, [0.1, 99.9])])
    _chart({"kind": "density", "title": f"Correlation {np.corrcoef(x, y)[0, 1]:.3f}", "x": f"{a.name} {a.unit or ''}", "y": f"{b.name} {b.unit or ''}", "counts": h.T.astype(int).ravel().tolist(), "nx": bins, "ny": bins, "xr": [float(ex[0]), float(ex[-1])], "yr": [float(ey[0]), float(ey[-1])]})


def sample_line(field, start, end, n=250):
    """(distance in km, values) along a straight map line between two (lat, lon) points."""
    from scipy.spatial import cKDTree
    la, lo = np.linspace(start[0], end[0], n), np.linspace(start[1], end[1], n); k = np.cos(np.radians(la.mean()))
    ok = np.isfinite(field.lat) & np.isfinite(field.lon)
    d, i = cKDTree(np.c_[field.lat[ok], field.lon[ok] * k]).query(np.c_[la, lo * k]); v = field.values[ok][i].astype(float); v[d > 0.5] = np.nan
    step = np.hypot(np.diff(la), np.diff(lo) * np.cos(np.radians((la[1:] + la[:-1]) / 2))) * 111.195
    return np.r_[0, np.cumsum(step)], v


def transect(start, end, *fields):
    """Values along a line between two (lat, lon) points."""
    ls = [{"name": f.name, **dict(zip("xy", map(_n, sample_line(f, start, end))))} for f in fields]
    _chart({"kind": "line", "title": "Transect", "x": "Distance (km)", "y": fields[0].unit or "Value", "lines": ls})


def _slice_spec(volume, start, end, product="reflectivity", top=18.0):
    p = volume._product(product); x, z, v = volume.slice(start, end, p, top); _, title, unit, cmap, r, hide = PRODUCTS[p]
    if hide is not None: v = np.where(v < hide, np.nan, v)
    v = np.round(v.astype(float), 1 if p in ("reflectivity", "velocity", "width", "phase") else 3)
    return {"kind": "image", "title": f"{volume.site} {title.lower()}, {volume.time[:16].replace('T', ' ')} UTC", "x": "Distance (km)", "y": "Height (km)", "unit": unit, "rgb": _table(cmap)[1], "range": list(r),
            "xr": [0.0, float(x[-1])], "yr": [0.0, float(top)], "nx": len(x), "ny": len(z), "values": [None if n else float(a) for a, n in zip(v.ravel(), np.isnan(v).ravel())]}


def plot_slice(volume, start, end, product="reflectivity", top=18.0):
    """A vertical slice through a radar scan, between two (lat, lon) points. top is in km."""
    if not isinstance(volume, RadarVolume): raise TypeError("plot_slice() needs a radar scan, such as radar('KTLX')")
    _chart(_slice_spec(volume, start, end, product, top))
