"""Curtains: values at every height along a path, such as the track of a cloud radar or lidar, standing on the map in 3-D."""
import datetime as dt, re
from pathlib import Path
import numpy as np

FEATURES = ["Not known", "Clear air", "Cloud", "Dust, smoke or haze", "High thin layers", "Surface", "Below the surface", "No signal"]
_FEATURE_COLORS = ["#555b60", "#16344f", "#e8eef2", "#f0a030", "#b48cff", "#6b4a2f", "#2a1d13", "#000000"]


class Curtain:
    """values is (place, height). lat and lon are one per place. height is in km above sea level, one per level or one for every point."""
    def __init__(self, values, lat, lon, height, name="Curtain", unit=None, time=None, style=None):
        v, la, lo, h = np.asarray(values, "f4"), np.asarray(lat, "f8"), np.asarray(lon, "f8"), np.asarray(height, "f4")
        if v.ndim != 2 or len(v) < 2 or v.shape[1] < 2: raise ValueError("A Curtain needs values for at least 2 places and 2 heights")
        if la.shape != (len(v),) or lo.shape != la.shape: raise ValueError(f"lat and lon need {len(v)} places each")
        if h.shape not in ((v.shape[1],), v.shape): raise ValueError(f"height is {h.shape} but the values are {v.shape}")
        ok = (np.abs(la) <= 90) & (np.abs(lo) <= 360); v, la, lo = v[ok], la[ok], lo[ok]; h = h if h.ndim == 1 else h[ok]
        if len(la) < 2: raise ValueError("This curtain has no valid places")
        up = h if h.ndim == 1 else np.nanmean(h, 0)
        if up[-1] < up[0]: v, h = v[:, ::-1], h[..., ::-1]
        self.values, self.lat, self.lon, self.height, self.name, self.unit, self.time, self.style = v, la, np.degrees(np.unwrap(np.radians(lo))), h, name, unit, time, style or {}

    @property
    def distance(self):
        """Distance along the path in km."""
        from pyproj import Geod
        return np.r_[0, np.cumsum(Geod(ellps="WGS84").inv(self.lon[:-1], self.lat[:-1], self.lon[1:], self.lat[1:])[2])] / 1000

    def part(self, south=-90, north=90, west=None, east=None):
        """The stretch inside a box of latitude and longitude. A whole orbit is usually too long to see well."""
        m = (self.lat >= south) & (self.lat <= north)
        if west is not None and east is not None: m &= (self.lon - west) % 360 <= ((east - west) % 360 or 360)
        i = np.where(m)[0]
        if len(i) < 2: raise ValueError("The path does not go through that box")
        runs = np.split(i, np.where(np.diff(i) > 1)[0] + 1); r = max(runs, key=len); c = Curtain(self.values[r], self.lat[r], self.lon[r], self.height if self.height.ndim == 1 else self.height[r], self.name, self.unit, self.time, self.style); return c

    def even(self, columns=2400, levels=400, top=None):
        """(values, lat, lon, bottom, top) on even heights and few enough columns to draw."""
        step = max(1, int(np.ceil(len(self.lat) / columns))); sl = slice(step // 2, None, step); v, la, lo = self.values[sl], self.lat[sl], self.lon[sl]; h = self.height if self.height.ndim == 1 else self.height[sl]; lo_h, hi_h = max(0.0, float(np.nanmin(h))), float(np.nanmax(h)) if top is None else float(top); n = int(min(levels, max(60, 2 * v.shape[1]))); z = lo_h + (np.arange(n) + .5) * (hi_h - lo_h) / n; pick = self.style.get("classes")
        def column(hh, vv):
            ok = np.isfinite(hh); hh, vv = hh[ok], vv[ok]
            if len(hh) < 2: return np.full(n, np.nan, "f4")
            i = np.clip(np.searchsorted(hh, z), 1, len(hh) - 1); t = (z - hh[i - 1]) / np.maximum(hh[i] - hh[i - 1], 1e-9); near = np.where(t < .5, vv[i - 1], vv[i]); half = np.diff(hh).max() / 2 + 1e-6; out = near if pick else np.where(np.isfinite(vv[i - 1]) & np.isfinite(vv[i]), vv[i - 1] * (1 - t) + vv[i] * t, near); return np.where((z < hh[0] - half) | (z > hh[-1] + half), np.nan, np.where(z < hh[0], vv[0], np.where(z > hh[-1], vv[-1], out)))
        return np.stack([column(h if h.ndim == 1 else h[i], v[i]) for i in range(len(v))]).astype("f4"), la, lo, lo_h, hi_h

    def __repr__(self): ok = np.isfinite(self.values); return f"<Curtain {self.name!r}, {len(self.lat)} places, {self.distance[-1]:.0f} km long, {np.nanmin(self.height):.1f} to {np.nanmax(self.height):.1f} km high{f', {np.nanmin(self.values):.4g} to {np.nanmax(self.values):.4g}' if ok.any() else ''}{' ' + self.unit if self.unit else ''}{', ' + self.time if self.time else ''}>"


def _look(c, cmap, range):
    from .session import _table
    if c.style.get("classes") and cmap is None and range is None: return *_table(np.repeat([[int(x[i:i + 2], 16) for i in (1, 3, 5)] for x in _FEATURE_COLORS], 32, 0) / 255), [-.5, 7.5]
    ok = c.values[np.isfinite(c.values)]
    if not len(ok): raise ValueError(f"{c.name} has no valid values")
    r = range or c.style.get("range") or np.percentile(ok, [2, 98])
    if not r[1] > r[0]: r = (r[0], r[0] + 1)
    return *_table(cmap or c.style.get("cmap") or "turbo"), [float(r[0]), float(r[1])]


def show_curtain(curtain, cmap=None, range=None, hide_below=None, opacity=1.0, top=None, name=None, new=False):
    """Stands a curtain on the map along its path. top cuts it off at a height in km."""
    from .session import _add, _blob
    if not isinstance(curtain, Curtain): raise TypeError("show_curtain() needs a Curtain: load a CALIPSO or CloudSat file, or use gfs().curtain(...) or a radar scan's curtain(...)")
    v, la, lo, lo_h, hi_h = curtain.even(top=top); t, b, r = _look(curtain, cmap, range); hide = hide_below if hide_below is not None else curtain.style.get("hide"); m = .02 * max(np.ptp(lo), np.ptp(la), .2); mid = round(float(np.mean(lo)) / 360) * 360; lo = lo - mid; k = max(.1, np.cos(np.radians(la.mean()))); wide = .6 * max(np.ptp(lo) * k, np.ptp(la)); gx, gy = max(m, (wide - np.ptp(lo) * k) / k / 2), max(m, (wide - np.ptp(la)) / 2)
    s = {"kind": "wall", "name": name or curtain.name, "unit": curtain.unit, "cmap": t, "rgb": b, "range": r, "hide": None if hide is None else float(hide), "classes": FEATURES if curtain.style.get("classes") else None, "opacity": float(opacity), "box": [float(x) for x in (lo.min() - gx, lo.max() + gx, max(-89, la.min() - gy), min(89, la.max() + gy), 0, max(1, hi_h))], "frames": [{"time": curtain.time, "points": _blob(np.c_[lo, la].astype("<f4")), "values": _blob(np.where(np.isfinite(v), v, np.float32(-1e30)).astype("<f4")), "nx": v.shape[1], "ny": v.shape[0], "bottom": lo_h, "top": hi_h}]}
    return _add(s, None, new)


def plot_curtain(curtain, cmap=None, range=None, hide_below=None, top=None):
    """The same curtain as a flat chart: distance across, height up."""
    from .session import _chart
    _chart(_curtain_spec(curtain, cmap, range, hide_below, top))


def _curtain_spec(c, cmap=None, range=None, hide_below=None, top=None):
    v, la, lo, a, b = c.even(700, 240, top); hide = hide_below if hide_below is not None else c.style.get("hide"); v = v if hide is None else np.where(v < hide, np.nan, v); t, rgb, r = _look(c, cmap, range); d = c.distance[-1]; n = np.linspace(0, len(la) - 1, 7).astype(int)
    return {"kind": "image", "title": f"{c.name}{', ' + c.time[:16].replace('T', ' ') + ' UTC' if c.time else ''}", "x": "Place", "y": "Height (km)", "unit": c.unit or "", "rgb": rgb, "range": r, "xr": [0.0, float(d)], "yr": [a, b], "xt": [[float(d * i / (len(la) - 1)), f"{abs(la[i]):.1f}°{'N' if la[i] >= 0 else 'S'} {abs((lo[i] + 180) % 360 - 180):.1f}°{'E' if (lo[i] + 180) % 360 >= 180 else 'W'}"] for i in n], "nx": v.shape[0], "ny": v.shape[1], "values": [None if not np.isfinite(x) else float(f"{x:.4g}") for x in v.T.ravel()]}


# ---------- CALIPSO and CloudSat
def _hdf4(path):
    try: from pyhdf.HDF import HDF; from pyhdf.SD import SD; import pyhdf.VS  # noqa: F401
    except ImportError: raise ImportError("Reading CALIPSO and CloudSat files needs pyhdf: pip install pyhdf") from None
    return SD(str(path)), HDF(str(path))


def _column(h, name):
    """A one-dimensional HDF-EOS field, kept as a table."""
    vs = h.vstart()
    try:
        t = vs.attach(name)
        try: return np.array([r[0] for r in t[:]], "f8")
        finally: t.detach()
    except Exception: return None
    finally: vs.end()


def _stamp(name):
    m = re.search(r"(\d{4}-\d\d-\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    if m: return f"{m[1]}T{m[2]}:{m[3]}:{m[4]}Z"
    m = re.match(r"(\d{4})(\d{3})(\d{6})_\d+_CS_", name); return dt.datetime.strptime(m[1] + m[2] + m[3], "%Y%j%H%M%S").strftime("%Y-%m-%dT%H:%M:%SZ") if m else None


def _vfm(f):
    """The packed feature flags of a lidar file, as (profile, height) with three heights bands brought to one grid."""
    n = len(f); kind = (f & 7).astype("u1"); high, mid, low = kind[:, :165].reshape(n, 3, 55), kind[:, 165:1165].reshape(n, 5, 200), kind[:, 1165:].reshape(n, 15, 290); full = lambda a, k: np.repeat(a, k, 1).reshape(n * 15, -1); v = np.concatenate([full(high, 5), full(mid, 3), full(low, 1)], 1)
    z = np.r_[30.1 - .18 * (np.arange(55) + .5), 20.2 - .06 * (np.arange(200) + .5), 8.2 - .03 * (np.arange(290) + .5)]; return v, z


def read_calipso(path):
    """CALIPSO lidar: the cloud and aerosol mask (CAL_LID_L2_VFM) or level 1 backscatter (CAL_LID_L1)."""
    n = Path(path).name; sd, h = _hdf4(path)
    try:
        g = lambda k: np.asarray(sd.select(k).get()); have = sd.datasets()
        if "Feature_Classification_Flags" in have and sd.select("Feature_Classification_Flags").info()[2][-1] == 5515:
            v, z = _vfm(g("Feature_Classification_Flags").astype("u2")); la, lo = g("Latitude").astype("f8"), g("Longitude").astype("f8"); la, lo = la.reshape(len(la), -1)[:, 0], np.degrees(np.unwrap(np.radians(lo.reshape(len(lo), -1)[:, 0]))); at, i = np.arange(len(la)) * 15 + 7, np.arange(len(la) * 15)
            line = lambda a: np.interp(i, at, a); return Curtain(np.where(v == 0, np.nan, v), line(la), line(lo), z, "CALIPSO clouds and aerosols", None, _stamp(n), {"classes": True})
        if "Total_Attenuated_Backscatter_532" in have:
            z = _column(h, "Lidar_Data_Altitudes"); meta = None
            if z is None or len(z) != 583:
                vs = h.vstart(); t = vs.attach("metadata")
                try: k = [f[0] for f in t.fieldinfo()].index("Lidar_Data_Altitudes"); z = np.array(t[:][0][k], float)
                finally: t.detach(); vs.end()
            b = g("Total_Attenuated_Backscatter_532").astype("f4"); b[b < -900] = np.nan; la, lo = g("Latitude").ravel().astype("f8"), g("Longitude").ravel().astype("f8"); k = 15; m = len(la) // k * k
            if m >= 2 * k:
                import warnings
                with warnings.catch_warnings(): warnings.simplefilter("ignore"); b = np.nanmean(b[:m].reshape(-1, k, b.shape[1]), 1)                    # single shots are mostly noise
                la, lo = la[:m].reshape(-1, k)[:, k // 2], lo[:m].reshape(-1, k)[:, k // 2]
            return Curtain(b, la, lo, z, "CALIPSO 532 nm backscatter", "km⁻¹ sr⁻¹", _stamp(n), {"range": (0, .01), "cmap": "turbo", "hide": .0008})
        raise ValueError(f"{n} is not a kind of CALIPSO file this can read. It reads the vertical feature mask (VFM) and level 1 profiles")
    finally: sd.end(); h.close()


def read_cloudsat(path):
    """CloudSat's cloud radar: reflectivity profiles (2B-GEOPROF)."""
    n = Path(path).name; sd, h = _hdf4(path)
    try:
        if "Radar_Reflectivity" not in sd.datasets(): raise ValueError(f"{n} has no radar profiles. Use a 2B-GEOPROF file")
        z, d = np.asarray(sd.select("Height").get(), "f4"), np.asarray(sd.select("Radar_Reflectivity").get()).astype("f4"); la, lo = _column(h, "Latitude"), _column(h, "Longitude")
        if la is None or lo is None: raise ValueError(f"{n} has no latitude and longitude")
        z[(z < -5000) | (z > 40000)] = np.nan; v = d / 100; v[(d <= -8800) | (d > 5000)] = np.nan
        if "CPR_Cloud_mask" in sd.datasets(): m = np.asarray(sd.select("CPR_Cloud_mask").get()); v[(m < 20) | (m > 40)] = np.nan       # 20 and over is cloud, less is noise
        return Curtain(v, la, lo, z / 1000, "CloudSat reflectivity", "dBZ", _stamp(n), {"range": (-30, 20), "cmap": "turbo"})
    finally: sd.end(); h.close()


# ---------- curtains from forecasts and radar
def grid_curtain(grid, variable, start, end, time=None, top=100, places=300):
    """A slice through a forecast between two (lat, lon) points, with real heights where the file has them. top is in hPa."""
    from pyproj import Geod
    from .solid import standard_height
    v = grid.variables.get(variable)
    if v is None: raise KeyError(f"No field called {variable}")
    g = Geod(ellps="WGS84"); az, _, d = g.inv(start[1], start[0], end[1], end[0])
    if d < 1000: raise ValueError("The two points need to be at least 1 km apart")
    lo, la, _ = g.fwd(np.full(places, start[1]), np.full(places, start[0]), np.full(places, az), np.linspace(0, d, places)); t = grid._time(v, time); when = v["times"][t] if v["times"] else None; z, is_p = grid.heights(variable); a = grid.along(variable, la, lo, (t, t))[0]
    if not is_p:
        k = {"m": .001, "meter": .001, "meters": .001, "gpm": .001, "km": 1}.get((v.get("levelUnit") or "").lower())
        if k is None: raise ValueError(f"{variable} uses levels that cannot be turned into heights. Pick a field on pressure or height levels")
        h = np.broadcast_to((z * k)[:, None], a.shape); keep = np.arange(len(z))
    else:
        keep = np.where(z >= top)[0]; n = next((k for k, x in grid.variables.items() if k.lower() in ("geopotential_height_isobaric", "geopotential_height", "z", "hgt") and x["levels"] == v["levels"]), None); h = grid.along(n, la, lo, (grid._time(grid.variables[n], when),) * 2)[0] / 1000 if n else np.broadcast_to(standard_height(z)[:, None], a.shape); low = grid.ground(la, lo, when)
        if low is not None: a = np.where(z[:, None] > low[None] + 1, np.nan, a)
    o = keep[np.argsort(np.nanmean(h[keep], 1))]; return Curtain(a[o].T, la, lo, h[o].T, (v["description"] or variable).split(" @")[0], v.get("unit"), when, {"cmap": "RdYlBu_r"} if v.get("unit") == "K" else {})


def radar_curtain(scan, start, end, product="reflectivity", top=18.0):
    """A slice through a radar scan between two (lat, lon) points."""
    from pyproj import Geod
    from .nexrad import PRODUCTS
    p = scan._product(product); x, z, v = scan.slice(start, end, p, top); g = Geod(ellps="WGS84"); az, _, d = g.inv(start[1], start[0], end[1], end[0]); lo, la, _ = g.fwd(np.full(len(x), start[1]), np.full(len(x), start[0]), np.full(len(x), az), np.linspace(0, d, len(x))); q = PRODUCTS[p]; return Curtain(v.T, la, lo, z, f"{scan.site} {q[1].lower()}", q[2], scan.time, {"cmap": q[3], "range": q[4], "hide": q[5]})
