"""Weather in three dimensions: isosurfaces, see-through volumes, air trajectories and flights over them."""
import copy, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .field import Field
from .nexrad import PRODUCTS, RadarVolume, _when

R = 6371008.8


def standard_height(p):
    """Height (km) of a pressure (hPa) in the standard atmosphere."""
    p = np.asarray(p, float); return np.where(p > 226.32, 44.3308 * (1 - (p / 1013.25) ** 0.190263), 11 + 6.3416 * np.log(226.32 / np.maximum(p, 1e-3)))


class Volume(np.lib.mixins.NDArrayOperatorsMixin):
    """Values on a grid of heights, rows and columns. It behaves like a numpy array, so ``np.hypot(u, v)`` gives a new Volume.

    height is in km above sea level: one per level, or one for every point. lat and lon are one per row and column, or 2-D.
    """
    __array_priority__ = 90

    def __init__(self, values, height, lat, lon, name="volume", unit=None, time=None, meta=None, pressure=None):
        v, h, la, lo = np.asarray(values, "f4"), np.asarray(height, "f4"), np.asarray(lat, "f8"), np.asarray(lon, "f8")
        if v.ndim != 3: raise ValueError("A Volume needs a 3-D array (levels, rows, columns)")
        if min(v.shape) < 2: raise ValueError(f"A Volume needs at least 2 levels, rows and columns, not {v.shape}")
        if h.shape not in ((v.shape[0],), v.shape): raise ValueError(f"height is {h.shape} but the values are {v.shape}")
        if la.ndim == 1: lo, la = np.meshgrid(lo, la)
        if la.shape != v.shape[1:] or lo.shape != v.shape[1:]: raise ValueError(f"Latitude and longitude do not fit values of shape {v.shape}")
        p = None if pressure is None else np.asarray(pressure, "f4"); up = h if h.ndim == 1 else np.nanmean(h, (1, 2))
        if up[-1] < up[0]: v, h, p = v[::-1], h[::-1], None if p is None else p[::-1]
        self.values, self.height, self.lat, self.lon, self.pressure, self.name, self.unit, self.time, self.meta = v, h, la, np.degrees(np.unwrap(np.radians(lo), axis=1)), p, name, unit, time, dict(meta or {})

    shape = property(lambda s: s.values.shape)
    def __array__(self, dtype=None, copy=None): return self.values.astype(dtype) if dtype is not None else self.values
    def __getitem__(self, k): return self.values[k]
    def like(self, values, name=None, unit=...):
        v = copy.copy(self); v.values = np.asarray(values, "f4"); v.meta = {}
        if v.values.shape != self.shape: raise ValueError(f"Expected shape {self.shape}, got {v.values.shape}")
        if name: v.name = name
        if unit is not ...: v.unit = unit
        return v
    def __array_ufunc__(self, f, method, *a, **k):
        if method != "__call__" or k.get("out"): return NotImplemented
        vs = [x for x in a if isinstance(x, Volume)]
        if any(x.shape != vs[0].shape for x in vs): raise ValueError(f"These volumes have different sizes: {', '.join(str(x.shape) for x in vs)}")
        with np.errstate(all="ignore"): out = f(*[x.values if isinstance(x, Volume) else x for x in a], **k)
        if out.dtype == bool: return out
        keep = f.__name__ in ("add", "subtract", "hypot", "maximum", "minimum", "absolute", "negative") and len({x.unit for x in vs}) == 1
        name = "Wind speed" if f.__name__ == "hypot" and all("wind" in x.name.lower() for x in vs) else f"{f.__name__}({', '.join(x.name if isinstance(x, Volume) else str(x) for x in a)})"; return vs[0].like(out, name, vs[0].unit if keep else None)
    def where(self, mask, other=np.nan): return self.like(np.where(np.asarray(mask), self.values, other), self.name, self.unit)
    def to(self, unit):
        """The same volume in another unit."""
        from .field import convert
        return self.like(convert(self.values, self.unit, unit), self.name, unit)
    def apply(self, fn, *a, **k): return self.like(np.asarray(fn(self.values, *a, **k)), self.name, self.unit)
    def min(self): return float(np.nanmin(self.values))
    def max(self): return float(np.nanmax(self.values))
    def mean(self): return float(np.nanmean(self.values))

    def heights(self):
        """Height (km) of every point."""
        return np.broadcast_to(self.height[:, None, None], self.shape) if self.height.ndim == 1 else self.height

    def _at_heights(self, want):
        """Values on flat levels (km), by column. Empty below the lowest and above the highest level."""
        h, v = self.heights(), self.values; out = np.full((len(want), *self.shape[1:]), np.nan, "f4")
        for i, z in enumerate(want):
            k = np.clip((h <= z).sum(0) - 1, 0, self.shape[0] - 2)[None]; h0, h1 = np.take_along_axis(h, k, 0)[0], np.take_along_axis(h, k + 1, 0)[0]
            with np.errstate(all="ignore"): t = (z - h0) / (h1 - h0)
            a, b = np.take_along_axis(v, k, 0)[0], np.take_along_axis(v, k + 1, 0)[0]
            with np.errstate(all="ignore"): m = a * (1 - t) + b * t
            out[i] = np.where((t >= -1e-6) & (t <= 1 + 1e-6), m, np.nan)
        return out

    def level(self, km):
        """The slice at one height, as a Field."""
        return Field(self._at_heights([float(km)])[0], self.lat, self.lon, f"{self.name} at {km:g} km", self.unit, self.time)

    def regular(self, most=160, levels=64):
        """(values, west, east, south, north, bottom, top) on an even grid of latitude, longitude and height, for drawing."""
        h = self.heights(); lo, hi = float(np.nanmin(h)), float(np.nanmax(h)); v = self._at_heights(np.linspace(lo, hi, min(levels, max(self.shape[0], 24)))); la, lon = self.lat, self.lon; w, e, s, n = lon.min(), lon.max(), la.min(), la.max()
        ny, nx = (min(most, int(x)) for x in self.shape[1:]); LA, LO = np.linspace(s, n, ny), np.linspace(w, e, nx)
        even = np.allclose(la, la[:, :1], atol=1e-4) and np.allclose(lon, lon[:1], atol=1e-4)
        if even: r, c = np.interp(LA, *_up(la[:, 0])), np.interp(LO, lon[0], np.arange(lon.shape[1])); r, c = np.meshgrid(r, c, indexing="ij"); far = np.zeros(r.shape, bool)
        else:
            from scipy.interpolate import griddata
            pts = np.c_[la.ravel(), lon.ravel()]; G = np.meshgrid(LA, LO, indexing="ij"); rr, cc = np.indices(la.shape); r, c = (griddata(pts, q.ravel().astype(float), (G[0], G[1]), "linear") for q in (rr, cc)); far = np.isnan(r); r, c = np.nan_to_num(r), np.nan_to_num(c)
        from scipy.ndimage import map_coordinates
        ok = np.isfinite(v); f = np.where(ok, v, 0); out = np.empty((len(v), ny, nx), "f4")
        for i in range(len(v)):
            g = map_coordinates(ok[i].astype("f4"), [r, c], order=1); q = map_coordinates(f[i], [r, c], order=1)
            with np.errstate(all="ignore"): out[i] = np.where((g > .5) & ~far, q / g, np.nan)
        return out, float(w), float(e), float(s), float(n), lo, hi

    def __repr__(self):
        ok = np.isfinite(self.values); h = self.heights()
        return f"<Volume {self.name!r}, {self.shape[2]} x {self.shape[1]} x {self.shape[0]} levels, {np.nanmin(h):.1f} to {np.nanmax(h):.1f} km, {f'{self.min():.4g} to {self.max():.4g}' if ok.any() else 'no valid values'}{' ' + self.unit if self.unit else ''}{', ' + self.time if self.time else ''}>"


def _up(x): i = np.arange(len(x)); return (x, i) if x[-1] > x[0] else (x[::-1], i[::-1])


def grid_volume(grid, variable, time=None, south=None, north=None, west=None, east=None, top=100, every=1):
    """A block of a forecast, with real heights where the file has them. top is in hPa."""
    from .data import engine, read
    v = grid.variables.get(variable)
    if v is None: raise KeyError(f"No field called {variable}")
    z, is_p = grid.heights(variable); la, lo, even = grid._axes(variable); t = grid._time(v, time); when = v["times"][t] if v["times"] else None; ny, nx = v["ny"], v["nx"]; seam = False
    box = [x is not None for x in (south, north, west, east)]
    if any(box) and not all(box): raise ValueError("Give all of south, north, west and east, or none")
    if all(box):
        if not south < north: raise ValueError("south needs to be less than north")
        e = east if east > west else east + 360
        if even:
            r = np.where((la >= south - 1e-6) & (la <= north + 1e-6))[0]; dx = (lo[-1] - lo[0]) / (len(lo) - 1); around = abs(dx) * len(lo) > 359; c0 = (west - lo[0]) % 360 / dx; c1 = c0 + (e - west) / dx; c0, c1 = int(np.ceil(c0 - 1e-6)), int(np.floor(c1 + 1e-6))
            if not around: c0, c1 = max(c0, 0), min(c1, nx - 1)
            if len(r) < 2 or c1 - c0 < 1: raise ValueError("That box holds fewer than 2 x 2 grid points")
            y0, y1 = int(r[0]), int(r[-1]); spans = [(c0, c1)] if c1 < nx else [(c0, nx - 1), (0, c1 - nx)]
        else:
            m = (la >= south) & (la <= north) & ((lo - west) % 360 <= e - west)
            if m.sum() < 4: raise ValueError("That box is outside this grid")
            r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]; y0, y1, spans = int(r[0]), int(r[-1]), [(int(c[0]), int(c[-1]))]
    else: y0, y1, spans = 0, ny - 1, [(0, nx - 1)]; seam = even and abs((lo[-1] - lo[0]) / (len(lo) - 1)) * len(lo) > 359
    keep = np.where(z >= top)[0] if is_p else np.arange(len(z))
    if len(keep) < 2: raise ValueError(f"Fewer than two levels lie below {top:g} hPa")
    def cube(name, tt, zz):
        out = []
        for a, b in spans: q = engine("grid_cube", id=grid._id, variable=name, t=[tt, tt], z=list(zz), y=[y0, y1], x=[a, b]); out.append(read(q["values"], q["shape"])[0])
        a = np.concatenate(out, -1); return np.concatenate([a, a[..., :1]], -1) if seam else a
    a = cube(variable, t, (int(keep[0]), int(keep[-1]))); zz = z[keep]
    if even: LA = la[y0:y1 + 1]; LO = np.concatenate([lo[p:q + 1] for p, q in spans]); LO = np.r_[LO, LO[0] + 360] if seam else LO; LO = np.degrees(np.unwrap(np.radians(LO))); LO = LO - 360 * np.round(np.mean(LO) / 360)
    else: (p, q), = spans; LA, LO = la[y0:y1 + 1, p:q + 1], lo[y0:y1 + 1, p:q + 1]
    h = None; ps = None
    if is_p:
        n = next((k for k, x in grid.variables.items() if k.lower() in ("geopotential_height_isobaric", "geopotential_height", "z", "hgt") and x["levels"] == v["levels"] and (x["ny"], x["nx"]) == (ny, nx)), None)
        if n:
            h = cube(n, grid._time(grid.variables[n], when), (int(keep[0]), int(keep[-1]))) / 1000
            if not np.isfinite(h).all(): h = None
        if h is None: h = standard_height(zz)
        n = next((k for k, x in grid.variables.items() if k.lower() in ("pressure_surface", "surface_pressure", "sp") and (x["ny"], x["nx"]) == (ny, nx) and len(x["levels"]) < 2), None)
        if n:
            ps = cube(n, grid._time(grid.variables[n], when), (0, 0))[0]; ps = ps / 100 if (grid.variables[n].get("unit") or "").lower() == "pa" else ps; a = np.where(zz[:, None, None] > ps[None] + 1, np.nan, a)        # nothing below the ground
    else:
        u = (v.get("levelUnit") or "").lower(); k = {"m": .001, "meter": .001, "meters": .001, "metre": .001, "gpm": .001, "km": 1, "kilometer": 1, "kilometers": 1}.get(u)
        if k is None: raise ValueError(f"{variable} uses levels in {u or 'an unknown unit'}, which cannot be turned into heights. Pick a field on pressure or height levels")
        h = zz * k
    s = max(1, int(every)); sl = np.s_[..., ::s, ::s]; name = (v["description"] or variable).split(" @")[0]
    return Volume(a[sl], h[sl] if np.ndim(h) == 3 else h, LA[::s] if np.ndim(LA) == 1 else LA[sl], LO[::s] if np.ndim(LO) == 1 else LO[sl], name, v.get("unit"), when, {"grid": grid, "variable": variable}, zz if is_p else None)


def radar_volume(scan, product="reflectivity", size=120, step=1.0, top=18.0, dz=0.5):
    """A radar scan on an even 3-D grid around the radar: size and step in km across the ground, top and dz in height."""
    from .nexrad import _between
    p = scan._product(product); az, s, _ = scan._grid(size, step); V, H = scan._columns(p, az.ravel(), s.ravel()); z = np.arange(0.5, top + dz / 2, dz); v = _between(V, H, s.ravel(), z).reshape(len(z), *s.shape); v[:, s > size] = np.nan; la, lo = scan._place(az, s)
    return Volume(v, z, la, lo, f"{scan.site} {PRODUCTS[p][1].lower()}", PRODUCTS[p][2], scan.time, {"style": p, "radar": scan})


def _volume(x, **k):
    if isinstance(x, RadarVolume): return radar_volume(x, **k)
    if isinstance(x, Volume): return x
    raise TypeError("This needs a Volume, such as gfs().volume('Temperature_isobaric'), or a radar scan")


# ---------- drawing
def _hull(points):
    """The box round some surfaces, with a little room."""
    q = np.concatenate([p[:, :3] for p in points if len(p)]) if any(len(p) for p in points) else np.zeros((1, 3)); lo, hi = q.min(0).astype(float), q.max(0).astype(float); m = np.maximum((hi - lo) * .06, [.02, .02, 0])
    return [lo[0] - m[0], hi[0] + m[0], max(-89.0, lo[1] - m[1]), min(89.0, hi[1] + m[1]), 0.0, max(1.0, hi[2] / 1000 * 1.05)]


def _soften(a, fill, cells):
    """Blurs a volume a little, so a surface through it loses the steps between radar beams or grid points."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.where(np.isfinite(a), a, fill), cells)


def surface_of(v, value, color_by=None, finest=700_000, smooth=0.0):
    """The surface where a volume has a value: corners as (lon, lat, height in m), normals (east, north, up), triangles, and colors to look up."""
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes
    a = v.values; ok = np.isfinite(a)
    if not ok.any() or not a[ok].min() < value < a[ok].max(): raise ValueError(f"{v.name} never crosses {value:g}. It runs from {v.min():.4g} to {v.max():.4g}{' ' + v.unit if v.unit else ''}" if ok.any() else f"{v.name} has no valid values")
    # outside the data counts as just under the value, so shells close there when the inside is higher
    radar = v.meta.get("style") == "reflectivity"; f = np.where(ok, a, min(value - 20, a[ok].min()) if radar else np.nan); mask = None if radar else ok
    if mask is not None: f = np.where(ok, a, value)
    if smooth: g = _soften(f, value if not radar else value - 20, smooth); f = g if g[ok].min() < value < g[ok].max() else f        # a core too small to blur stays sharp
    step = 1
    while True:
        p, tri, _, _ = marching_cubes(f, value, step_size=step, mask=mask, allow_degenerate=False)
        if len(tri) <= finest or step > 5: break
        step += 1
    if not len(tri): raise ValueError(f"{v.name} never crosses {value:g} inside this block")
    at = lambda g, cs: map_coordinates(g, cs, order=1, mode="nearest"); c3, c2 = p.T, p.T[1:]; la, lo, h = at(v.lat, c2), at(v.lon, c2), at(np.asarray(v.heights(), "f8"), c3)
    # which way the surface faces, in metres and not in grid steps
    g = [at(np.nan_to_num(x), c3) for x in np.gradient(np.where(ok, f, np.nan) if not radar else f)]; mean = lambda q: np.maximum(np.abs(q), 1e-6)
    dz = at(np.gradient(np.asarray(v.heights(), "f8"), axis=0), c3) * 1000; dy = at(np.gradient(v.lat, axis=0), c2) * 111195; dx = at(np.gradient(v.lon, axis=1), c2) * 111195 * np.cos(np.radians(la)); s = lambda d: np.where(d < 0, -1, 1) * mean(d)
    n = -np.stack([g[2] / s(dx), g[1] / s(dy), g[0] / s(dz)], 1); k = np.linalg.norm(n, axis=1, keepdims=True); n = np.where(k > 0, n / np.maximum(k, 1e-30), [0, 0, 1]); c = np.zeros(len(p))
    if color_by is not None:
        if color_by.shape != v.shape: raise ValueError("color_by needs a Volume of the same size")
        q = color_by.values; good = np.isfinite(q)
        if not good.all():
            from scipy.ndimage import distance_transform_edt
            q = q[tuple(distance_transform_edt(~good, return_distances=False, return_indices=True))]
        c = at(q, c3)
    # every triangle turns the same way seen from outside, so the two sides can be told apart
    e = np.stack([lo * np.cos(np.radians(la)) * 111.195, la * 111.195, h * 30], 1); a, b, d = (e[tri[:, i]] for i in range(3)); flip = (np.cross(b - a, d - a) * n[tri].sum(1) * [1, 1, 1 / 30]).sum(1) < 0; tri = tri.copy(); tri[flip] = tri[flip][:, ::-1]
    return np.c_[lo, la, h * 1000, n, c].astype("<f4"), tri.astype("<u4")


def isosurface(volume, value, color=None, color_by=None, cmap=None, range=None, opacity=1.0, smooth=None, name=None, new=False):
    """Draws the 3-D surface where a forecast field or radar scan has one value, such as the 50 m/s edge of the jet stream.

    volume is a Volume, a radar scan, or a list of them for a loop. color paints it one color; color_by colors it by another Volume.
    smooth blurs by that many grid steps first; left out, radar gets a little and forecasts none.
    """
    from .session import _add, _auto, _blob, _table
    many = isinstance(volume, (list, tuple)); vs = [_volume(x) for x in (volume if many else [volume])]; cs = (list(color_by) if many else [color_by]) if color_by is not None else [None] * len(vs)
    if not vs or len(cs) != len(vs): raise ValueError("color_by needs one Volume for each volume")
    fr, shapes = [], []
    for v, c in zip(vs, cs):
        k = smooth if smooth is not None else 1.0 if v.meta.get("radar") else 0.0
        if many:
            try: p, t = surface_of(v, value, c, smooth=k)
            except ValueError: p, t = np.zeros((0, 7), "<f4"), np.zeros((0, 3), "<u4")       # nothing at this time
        else: p, t = surface_of(v, value, c, smooth=k)
        shapes.append(p)
        fr.append({"time": v.time, "points": _blob(p), "faces": _blob(t)})
    v, c = vs[-1], cs[-1]; s = {"kind": "solid", "name": name or f"{v.name} {value:g}{' ' + v.unit if v.unit else ''}", "unit": c.unit if c is not None else v.unit, "value": float(value), "box": [float(x) for x in _hull(shapes)], "color": None, "opacity": float(opacity), "frames": fr}
    if c is not None:
        t, b = _table(cmap or ("RdYlBu_r" if c.unit == "K" else "turbo")); ok = c.values[np.isfinite(c.values)]; s.update(cmap=t, rgb=b, range=[float(x) for x in (range or np.percentile(ok, [2, 98]))])
    else:
        if color is None:
            if v.meta.get("style") in PRODUCTS: q = PRODUCTS[v.meta["style"]]; import base64; lut = np.frombuffer(base64.b64decode(_table(q[3])[1]), "u1").reshape(256, 3); color = "#%02x%02x%02x" % tuple(lut[int(np.clip((value - q[4][0]) / (q[4][1] - q[4][0]) * 255, 0, 255))])
            else: color = "#6fb7ff"
        s["color"] = _hex(color)
    return _add(s, None, new, name)


def _hex(c):
    from matplotlib.colors import to_hex
    try: return to_hex(c)
    except ValueError: raise ValueError(f"{c!r} is not a color. Use a name such as 'orange', or a code such as '#ff8800'") from None


def volume_render(volume, cmap=None, range=None, density=1.0, solid="high", name=None, opacity=1.0, new=False):
    """Draws a whole 3-D field as colored, see-through mist, so you can look inside a storm.

    solid says which values are hardest to see through: "high", "low", "both" ends (good for hot and cold) or "all". density thickens or thins it.
    """
    from .session import _add, _blob, _style, _table
    if solid not in ("high", "low", "both", "all"): raise ValueError('solid can be "high", "low", "both" or "all"')
    vs = [_volume(x) for x in (volume if isinstance(volume, (list, tuple)) else [volume])]; v = vs[-1]
    if v.meta.get("style") in PRODUCTS: q = PRODUCTS[v.meta["style"]]; cmap, r = cmap or q[3], range or ((-32, 94.5) if v.meta["style"] == "reflectivity" else q[4]); show = (15, 65) if v.meta["style"] == "reflectivity" else r
    else: ok = v.values[np.isfinite(v.values)]; r = range or tuple(float(x) for x in np.percentile(ok, [1, 99])); cmap = cmap or ("RdYlBu_r" if v.unit == "K" else "turbo"); show = r
    if not r[1] > r[0]: raise ValueError("range needs (low, high)")
    fr = []; box = None
    for x in vs:
        a, w, e, s, n, lo, hi = x.regular(); ok = np.isfinite(a); seen = ok & ({"high": a >= show[0], "low": a <= show[1]}.get(solid, ok)) if solid in ("high", "low") else ok
        if solid == "high" and show != r and seen.any():                  # keep to the part with something in it
            core = ok & (a >= show[0] + .35 * (show[1] - show[0])); core = core if core.any() else seen; y, q = np.where(core.any((0, 2)))[0], np.where(core.any((0, 1)))[0]; m = 10; y0, y1, q0, q1 = max(0, y[0] - m), min(a.shape[1], y[-1] + m + 1), max(0, q[0] - m), min(a.shape[2], q[-1] + m + 1)
            if y1 - y0 > 2 and q1 - q0 > 2: LA, LO = np.linspace(s, n, a.shape[1]), np.linspace(w, e, a.shape[2]); a, ok = a[:, y0:y1, q0:q1], ok[:, y0:y1, q0:q1]; s, n, w, e = float(LA[y0]), float(LA[y1 - 1]), float(LO[q0]), float(LO[q1 - 1])
        b = [w, e, s, n, 0.0, max(hi, 1.0)]; box = b if box is None else [min(box[0], b[0]), max(box[1], b[1]), min(box[2], b[2]), max(box[3], b[3]), 0.0, max(box[5], b[5])]; t = np.zeros((*a.shape, 2), "u1"); t[..., 0] = np.clip(np.nan_to_num((a - r[0]) / (r[1] - r[0])) * 255, 0, 255); t[..., 1] = ok * 255
        fr.append({"time": x.time, "grid": _blob(t), "nx": a.shape[2], "ny": a.shape[1], "nz": a.shape[0], "cube": [w, e, s, n, lo, hi]})
    c, b = _table(cmap); k = lambda q: (q - r[0]) / (r[1] - r[0])
    return _add({"kind": "mist", "name": name or v.name, "unit": v.unit, "cmap": c, "rgb": b, "range": [float(x) for x in r], "ramp": [float(k(show[0])), float(k(show[1]))], "solid": solid, "density": float(density), "box": [float(x) for x in box], "opacity": float(opacity), "frames": fr}, None, new, name)


# ---------- where the air goes
class Paths:
    """Trajectories: arrays (path, time) of lat, lon, height (km) and pressure (hPa), with hours from the start."""
    def __init__(self, lat, lon, height, pressure, hours, start, name="Trajectories"): self.lat, self.lon, self.height, self.pressure, self.hours, self.start, self.name = lat, lon, height, pressure, hours, start, name
    def __len__(self): return len(self.lat)
    def to_pandas(self):
        import pandas as pd
        n, m = self.lat.shape; return pd.DataFrame({"path": np.repeat(np.arange(n), m), "hours": np.tile(self.hours, n), "lat": self.lat.ravel(), "lon": ((self.lon + 180) % 360 - 180).ravel(), "height_km": self.height.ravel(), "pressure_hPa": self.pressure.ravel()})
    def __repr__(self): return f"<Paths {self.name}: {len(self)} paths, {self.hours[0]:g} to {self.hours[-1]:g} hours from {self.start}>"


def _winds(grid):
    """Names of the eastward, northward and vertical wind on pressure levels."""
    def pick(*w): return next((k for x in w for k in grid.variables if k.lower().startswith(x) and len(grid.variables[k]["levels"]) > 3 and grid.heights(k)[1]), None)
    u, v, w = pick("u-component_of_wind_iso", "u-component", "u_wind", "u"), pick("v-component_of_wind_iso", "v-component", "v_wind", "v"), pick("vertical_velocity_pressure_iso", "vertical_velocity_pressure", "omega")
    if not (u and v): raise ValueError("Trajectories need u and v winds on pressure levels")
    return u, v, w


def trajectories(grid, places, level=700, hours=48, start=None, minutes=15, spread=0):
    """Follows air through a forecast in 3-D: forward, or backward when hours is negative.

    places is one or more (lat, lon) points; level is the starting pressure in hPa, or a list of them. spread adds a ring of points that many km around each place.
    Air moves with the wind in all three directions, so it rises and sinks as well.
    """
    from pyproj import Geod
    from .data import engine, read
    P = np.atleast_2d(np.asarray(places, float))
    if P.shape[1] != 2: raise ValueError("places needs (lat, lon) points")
    if not 0 < abs(hours) <= 240: raise ValueError("hours can be up to 240 either way")
    geo = Geod(ellps="WGS84")
    if spread:
        ring = [P]
        for la, lo in P: x, y, _ = geo.fwd(np.full(8, lo), np.full(8, la), np.arange(0, 360, 45), np.full(8, spread * 1000.0)); ring.append(np.c_[y, x])
        P = np.concatenate(ring)
    L = np.atleast_1d(np.asarray(level, float)); lat, lon, p = np.tile(P[:, 0], len(L)), np.tile(P[:, 1], len(L)), np.repeat(L, len(P)); names = _winds(grid); V = [grid.variables[n] if n else None for n in names]; ts = [_when(t) for t in V[0]["times"]]
    if any(x is not None and x["times"] != V[0]["times"] for x in V[1:]): raise ValueError("The winds in this file use different times")
    i0 = grid._time(V[0], start); t0 = ts[i0]; back = hours < 0; end = t0 + dt.timedelta(hours=float(hours))
    if not ts[0] <= end <= ts[-1]: raise ValueError(f"This forecast runs from {ts[0]:%Y-%m-%d %H:%M} to {ts[-1]:%Y-%m-%d %H:%M} UTC, which is too short for {abs(hours):g} hours {'before' if back else 'after'} {t0:%Y-%m-%d %H:%M}")
    la, lo, even = grid._axes(names[0])
    if not even: raise ValueError("Trajectories need a grid that is even in latitude and longitude")
    z, _ = grid.heights(names[0]); o = np.argsort(z); Z = z[o]; lz = np.log(Z); y_up, yi = _up(la); dx = (lo[-1] - lo[0]) / (len(lo) - 1); nx, ny = len(lo), len(la); around = abs(dx) * nx > 359; z_w = None if V[2] is None else grid.heights(names[2])[0]
    def block(j):
        """Winds at times j and j + 1 around where the air is now."""
        fast = 110.0 * abs((ts[j + 1] - ts[j]).total_seconds()) / 111195; r = np.interp(np.clip(lat, y_up[0], y_up[-1]), y_up, yi); dy = abs(la[1] - la[0]); m = int(np.ceil(fast / dy)) + 2; y0, y1 = max(0, int(r.min()) - m), min(ny - 1, int(r.max()) + m + 1); c = (lon - lo[0]) / dx; mx = int(np.ceil(fast / np.cos(np.radians(min(80, np.abs(lat).max() + fast))) / abs(dx))) + 2; x0, x1 = int(np.floor(c.min())) - mx, int(np.ceil(c.max())) + mx
        if not around: x0, x1 = max(0, x0), min(nx - 1, x1)
        elif x1 - x0 >= nx: x0, x1 = 0, nx - 1
        a, b = x0 % nx, x1 % nx; spans = [(a, b)] if a <= b and x1 - x0 < nx else [(a, nx - 1), (0, b)]
        near = (Z >= max(Z[0], p.min() * .55)) & (Z <= Z[-1]); kz = np.where(near)[0]; need = Z[kz]
        def get(n, zz):
            if n is None: return None
            idx = [int(np.abs(zz - q).argmin()) for q in need]; lo_i, hi_i = min(idx), max(idx); parts = []
            for s0, s1 in spans: q = engine("grid_cube", id=grid._id, variable=n, t=[j, j + 1], z=[lo_i, hi_i], y=[y0, y1], x=[s0, s1]); parts.append(read(q["values"], q["shape"]))
            g = np.concatenate(parts, -1)[:, [k - lo_i for k in idx]]; return np.nan_to_num(g).astype("f8")
        with ThreadPoolExecutor(3) as ex: g = list(ex.map(lambda x: get(*x), ((names[0], z), (names[1], z), (names[2], z_w)))); return g, np.log(need), y0, x0, (nx if around and x1 - x0 >= nx - 1 else None)
    def wind(B, f, la_, lo_, p_):
        g, l, y0, x0, full = B; r = np.interp(la_, y_up, yi) - y0; c = (lo_ - lo[0]) / dx - x0; k = np.interp(np.log(p_), l, np.arange(len(l))); n = g[0].shape
        if full: c = c % nx
        r, c = np.clip(r, 0, n[2] - 1.001), np.clip(c, 0, n[3] - 1.001); ri, ci, ki = r.astype(int), c.astype(int), np.minimum(k.astype(int), n[1] - 2); fr, fc, fk = r - ri, c - ci, k - ki; out = []
        for q in g:
            if q is None: out.append(np.zeros(len(la_))); continue
            e = 0
            for a, wa in ((0, 1 - f), (1, f)):
                for b, wb in ((0, 1 - fk), (1, fk)):
                    for d, wd in ((0, 1 - fr), (1, fr)):
                        for h, wh in ((0, 1 - fc), (1, fc)): e = e + wa * wb * wd * wh * q[a, ki + b, ri + d, ci + h]
            out.append(e)
        return out
    n = int(round(abs(hours) * 60 / minutes)); sec = minutes * 60.0 * (-1 if back else 1); keep = max(1, int(round(60 / minutes))); rec = [(lat.copy(), lon.copy(), p.copy(), 0.0)]; held, j_now = None, None
    def move(la_, lo_, p_, u, v, w, s): y = np.clip(la_ + np.degrees(v * s / R), -89.5, 89.5); return y, lo_ + np.degrees(u * s / (R * np.cos(np.radians((la_ + y) / 2)))), np.clip(p_ + w * s / 100, Z[0] + 1e-3, min(1050, Z[-1]))
    for q in range(n):
        now = t0 + dt.timedelta(seconds=q * sec); mid = now + dt.timedelta(seconds=sec / 2); j = min(max(k for k, t in enumerate(ts) if t <= mid), len(ts) - 2)
        if j != j_now: held, j_now = block(j), j
        f = lambda t: (t - ts[j]).total_seconds() / (ts[j + 1] - ts[j]).total_seconds(); a = wind(held, np.clip(f(now), 0, 1), lat, lon, p); g = move(lat, lon, p, *a, sec); b = wind(held, np.clip(f(now + dt.timedelta(seconds=sec)), 0, 1), *g); lat, lon, p = move(lat, lon, p, *[(x + y) / 2 for x, y in zip(a, b)], sec)
        if (q + 1) % keep == 0 or q == n - 1: rec.append((lat.copy(), lon.copy(), p.copy(), (q + 1) * sec / 3600))
    A = [np.array([r[i] for r in rec]).T for i in range(3)]; return Paths(A[0], A[1], standard_height(A[2]), A[2], np.array([r[3] for r in rec]), t0.strftime("%Y-%m-%dT%H:%M:%SZ"), f"Air {'back' if back else 'ahead'} {abs(hours):g} hours")


def show_paths(paths, color_by="height", cmap="turbo", range=None, width=3.0, color=None, name=None, opacity=1.0, new=False):
    """Draws trajectories as ribbons in the air, with their shadows on the ground. color_by can be "height", "hours", "pressure" or "path"."""
    from .session import _add, _blob, _table
    if not isinstance(paths, Paths): raise TypeError("show_paths() needs trajectories()")
    c = {"height": (paths.height, "km"), "hours": (np.broadcast_to(paths.hours, paths.lat.shape), "hours"), "pressure": (paths.pressure, "hPa"), "path": (np.broadcast_to(np.arange(len(paths))[:, None], paths.lat.shape), None)}.get(color_by)
    if c is None: raise ValueError('color_by can be "height", "hours", "pressure" or "path"')
    v, unit = c; pts = np.stack([paths.lon, paths.lat, np.maximum(paths.height, 0.02) * 1000, v], -1).astype("<f4"); t, b = _table(cmap); r = range or (float(v.min()), float(v.max())); r = r if r[1] > r[0] else (r[0] - 1, r[0] + 1)
    mid = np.degrees(np.unwrap(np.radians(paths.lon), axis=1)); w, e, so, no = (float(x) for x in (mid.min(), mid.max(), paths.lat.min(), paths.lat.max())); k = max(.1, np.cos(np.radians((so + no) / 2))); least = max(.02, (e - w) * k, no - so) * .3; gx, gy = max(0, least - (e - w) * k) / k / 2, max(0, least - (no - so)) / 2        # a straight path still needs a box with some width
    box = [w - gx, e + gx, max(-89.0, so - gy), min(89.0, no + gy), 0.0, float(max(paths.height.max(), 1))]
    return _add({"kind": "paths3d", "name": name or paths.name, "unit": unit, "cmap": t, "rgb": b, "range": [float(x) for x in r], "color": _hex(color) if color else None, "width": float(width), "box": box, "opacity": float(opacity), "frames": [{"time": paths.start, "points": _blob(pts), "n": pts.shape[0], "m": pts.shape[1]}]}, None, new, name)


def path3d(lat, lon, height, values=None, cmap="turbo", range=None, color="#ffd23f", width=3.0, name="Path", unit=None, new=False):
    """One line through the air, such as a balloon, an aircraft or a satellite. height is in km."""
    la, lo, h = (np.asarray(x, float) for x in (lat, lon, height)); h = np.broadcast_to(h, la.shape); v = h if values is None else np.asarray(values, float)
    if not (la.shape == lo.shape == v.shape and la.ndim == 1 and len(la) > 1): raise ValueError("lat, lon, height and values need the same length, at least 2")
    p = Paths(la[None], np.degrees(np.unwrap(np.radians(lo)))[None], h[None], v[None], np.arange(len(la)), None, name); l = show_paths(p, "pressure", cmap, range, width, None if values is not None else color, name, new=new); l._s["unit"] = unit; return l


# ---------- cameras
def stretch(times=None):
    """How many times taller than real life 3-D things are drawn on this map. None picks a good value."""
    from .session import _publish, _target
    if times is not None and not 0.1 <= times <= 500: raise ValueError("stretch can be 0.1 to 500")
    _target(False).stretch = None if times is None else float(times); _publish()


def fly(stops=None, around=None, along=None, zoom=6, tilt=65, seconds=20, loop=False):
    """Flies the camera over the map. Press Stop, or touch the map, to end it.

    fly([(35, -98, 5), (36, -97, 8, 70, 120)])   through places: (lat, lon, zoom, tilt, turn), where the last two can be left out
    fly(around=(35.4, -97.9), zoom=8)             once round a place
    fly(along=paths)                              behind the first of some trajectories(), or an (n, 2) list of lat and lon
    """
    from .session import _publish, _target
    given = sum(x is not None for x in (stops, around, along))
    if given != 1: raise ValueError("Give one of stops, around or along")
    if not 1 <= seconds <= 600: raise ValueError("seconds can be 1 to 600")
    if around is not None: s = [[around[0], around[1], zoom, tilt, a] for a in range(0, 361, 30)]
    elif along is not None:
        if isinstance(along, Paths): la, lo = along.lat[0], along.lon[0]
        else: q = np.asarray(along, float); la, lo = q[:, 0], q[:, 1]
        if len(la) < 2: raise ValueError("A path needs at least two points")
        lo = np.degrees(np.unwrap(np.radians(lo))); from pyproj import Geod
        d = np.r_[0, np.cumsum(Geod(ellps="WGS84").inv(lo[:-1], la[:-1], lo[1:], la[1:])[2])]; n = int(np.clip(len(la), 6, 40)); t = np.linspace(0, d[-1], n); y, x = np.interp(t, d, la), np.interp(t, d, lo); h = np.degrees(np.unwrap(np.radians(Geod(ellps="WGS84").inv(x[:-1], y[:-1], x[1:], y[1:])[0]))); h = np.r_[h, h[-1]]; k = np.ones(5) / 5; h = np.convolve(np.pad(h, 2, "edge"), k, "valid"); s = [[a, b, zoom, tilt, c] for a, b, c in zip(y, x, h)]
    else:
        s = [list(map(float, q)) for q in stops]
        if len(s) < 2 or any(not 2 <= len(q) <= 5 for q in s): raise ValueError("stops needs two or more (lat, lon, zoom, tilt, turn) places")
        s = [q + [zoom, tilt, 0][len(q) - 2:] for q in s]
    s = [[float(np.clip(a, -85, 85)), float(b), float(np.clip(c, 0, 14)), float(np.clip(d, 0, 80)), float(e)] for a, b, c, d, e in s]; p = _target(False); p.flight = {"n": (p.flight or {"n": 0})["n"] + 1, "stops": s, "seconds": float(seconds), "loop": bool(loop)}; _publish()
