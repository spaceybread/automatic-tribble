"""Single storms in radar scans: where they are, how strong, which way they move, and whether they turn."""
import numpy as np
from .nexrad import RadarVolume, _when, radar

WAYS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]


def way(a): return WAYS[int(((a % 360) + 22.5) // 45) % 8]


def rotation(scan, tilt=0, width=2.0):
    """How fast the wind changes across the beam, as a Field in m/s per km. Strong spots are turning storms; positive turns counterclockwise."""
    from .field import Field
    f = scan.get("unfolded" if "unfolded" in scan.products else "velocity", tilt); c = scan._cuts("unfolded" if "unfolded" in scan.products else "velocity")[tilt]; v = f.values.astype("f8"); r = c.first + c.step * np.arange(v.shape[1]); ok = np.isfinite(v); from scipy.ndimage import median_filter, uniform_filter1d
    m = np.where(ok, v, 0); gates = max(1, int(round(.75 / c.step))); w = uniform_filter1d(ok.astype(float), gates, axis=1); m = np.where(w > .5, uniform_filter1d(m, gates, axis=1) / np.maximum(w, 1e-6), np.nan)
    out = np.full(v.shape, np.nan, "f4"); step = np.radians(np.median(np.diff(c.az)))
    # a straight line fitted across the beam, as many rays wide as it takes to span the width
    half = np.clip(np.round(width / 2 / np.maximum(r * step, 1e-3)), 1, 20).astype(int)
    for h in np.unique(half):
        g = np.where(half == h)[0]; k = np.arange(-h, h + 1); s = np.stack([np.roll(m[:, g], -i, 0) for i in k]); good = np.isfinite(s); n = good.sum(0); x = k[:, None, None] * step; z = np.where(good, s, 0); sx, sz, sxx, sxz = (x * good).sum(0), z.sum(0), (x * x * good).sum(0), (x * z).sum(0)
        with np.errstate(all="ignore"): b = (n * sxz - sx * sz) / (n * sxx - sx * sx)
        out[:, g] = np.where(n >= max(3, len(k) * .7), b / np.maximum(r[g], .1), np.nan)
    q = np.where(np.isfinite(out), out, 0); q = median_filter(q, (3, 5)); return f.like(np.where(np.isfinite(out), q, np.nan), f"{scan.site} rotation", "m/s per km")


def _shift(a, b, most):
    """How far pattern a moved to become b, in pixels (rows, columns), by the best match, and how good the match is."""
    from scipy.signal import fftconvolve
    a, b = a - a.mean(), b - b.mean(); c = fftconvolve(b, a[::-1, ::-1], "same"); y, x = np.indices(c.shape); my, mx = (np.array(c.shape) - 1) // 2 + (np.array(c.shape) % 2 == 0); far = np.hypot(y - my, x - mx) > most; c = np.where(far, -np.inf, c); i, j = np.unravel_index(np.argmax(c), c.shape); s = np.sqrt((a ** 2).sum() * (b ** 2).sum()); return i - my, j - mx, float(c[i, j] / s) if s else 0.0


def find_storms(scans, time=None, least=45, most=12, size=230):
    """The strongest storms one radar sees, as a table, strongest first.

    scans is a station such as 'KTLX', or a list from radar(..., frames=3). least is the reflectivity (dBZ) that counts as a core.
    Columns: lat, lon, dBZ, top_km (height of the 18 dBZ echo), area_km2, toward (degrees), speed_kt, turning (m/s per km near the ground), spin_kt (half the wind difference across the turning), and turn_lat, turn_lon where that is.
    Motion needs at least two scans. Turning is a sign of a rotating storm, not proof of a tornado.
    """
    import pandas as pd
    from scipy.ndimage import gaussian_filter, label
    if isinstance(scans, str): scans = radar(scans, time, 3)
    vs = [scans] if isinstance(scans, RadarVolume) else list(scans)
    if not vs or not all(isinstance(v, RadarVolume) for v in vs): raise TypeError("find_storms() needs a station such as 'KTLX', or scans from radar()")
    v = vs[-1]; c = v.composite(size=size); z = np.nan_to_num(c.values, nan=-30.0); core = gaussian_filter(np.maximum(z, -30), 1.2); ids, n = label(core >= least); rows = []; old = None
    if len(vs) > 1: old = vs[0]; zo = np.nan_to_num(old.composite(size=size).values, nan=-30.0); gap = (_when(v.time) - _when(old.time)).total_seconds() / 3600
    az, s, _ = v._grid(size, 1.0); V, H = v._columns("reflectivity", az.ravel(), s.ravel()); top = np.where(np.nan_to_num(V, nan=-30) >= 18, H, np.nan)
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); top = np.nanmax(top, 0).reshape(s.shape)
    turn = rotation(v) if {"velocity", "unfolded"} & set(v.products) else None
    if turn is not None: from pyproj import Proj; tx, ty = Proj(proj="aeqd", lat_0=v.lat, lon_0=v.lon, ellps="WGS84")(turn.lon, turn.lat); tx, ty = np.asarray(tx) / 1000, np.asarray(ty) / 1000; vel = v.get("unfolded" if "unfolded" in v.products else "velocity").values; far = np.hypot(tx, ty); strong = np.abs(np.where((far > 5) & (far < 150), turn.values, np.nan)); ri, qi = np.clip(np.round(size - ty), 0, 2 * size).astype(int), np.clip(np.round(tx + size), 0, 2 * size).astype(int)
    def beside(m):
        """Gates in a storm's core or within 9 km of it: the part that turns hangs off its edge."""
        from scipy.ndimage import distance_transform_edt
        return (distance_transform_edt(~m) < 9)[ri, qi] & (far < size)
    for i in range(1, n + 1):
        m = ids == i; area = float(m.sum())
        if area < 8: continue
        w = np.where(m, 10 ** (core / 20), 0); yy, xx = np.indices(z.shape); r, q = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum(); x, y = q - size, size - r; a, o = v._place(np.degrees(np.arctan2(x, y)) % 360, np.hypot(x, y)); e = {"lat": round(float(a), 3), "lon": round(float(o), 3), "dBZ": round(float(z[m].max()), 1), "top_km": round(float(np.nanmax(top[m])), 1) if np.isfinite(top[m]).any() else None, "area_km2": round(area), "toward": None, "speed_kt": None, "turning": None, "spin_kt": None, "turn_lat": None, "turn_lon": None, "_x": x, "_y": y}
        if old is not None and gap > 0:
            h = int(np.clip(1.1 * np.sqrt(area), 40, 110)); r0, q0 = int(r), int(q); s0 = np.s_[max(0, r0 - h):r0 + h + 1, max(0, q0 - h):q0 + h + 1]; A, B = np.maximum(zo[s0], 30), np.maximum(z[s0], 30)
            if A.std() > 1 and B.std() > 1:
                d = _shift(A, B, min(h - 5, 130 * gap))
                if d[2] > .4: u, vv = d[1] / gap, -d[0] / gap; k = np.hypot(u, vv); e["speed_kt"] = round(float(k / 1.852)); e["toward"] = round(float(np.degrees(np.arctan2(u, vv)) % 360)) if k > 8 else None
        if turn is not None:
            near = beside(m)
            if np.isfinite(strong[near]).any():
                k = np.nanargmax(np.where(near, strong, np.nan)); p = np.unravel_index(k, strong.shape); g = np.hypot(tx - tx[p], ty - ty[p]) < 2.5; vv = vel[g & np.isfinite(vel)]
                if len(vv) > 8: lo, hi = np.percentile(vv, [4, 96]); e["turning"], e["spin_kt"] = round(float(turn.values[p]), 1), round(float((hi - lo) / 2 * 1.943844)); e["turn_lat"], e["turn_lon"] = round(float(turn.lat[p]), 3), round(float(turn.lon[p]), 3)
        rows.append(e)
    d = pd.DataFrame(rows, columns=["lat", "lon", "dBZ", "top_km", "area_km2", "toward", "speed_kt", "turning", "spin_kt", "turn_lat", "turn_lon", "_x", "_y"]); d["_k"] = d.dBZ + d.spin_kt.fillna(0).astype(float) / 4; d = d.sort_values("_k", ascending=False).head(most).drop(columns=["_k", "_x", "_y"]).reset_index(drop=True); d.attrs.update(site=v.site, time=v.time, minutes=round(gap * 60) if old is not None else None); return d


def arrival(storm, lat, lon):
    """When a storm from find_storms() comes closest to a place if it keeps moving as it is: (minutes, km). None if it is moving away or not at all."""
    from pyproj import Geod
    if storm.speed_kt is None or storm.toward is None or not np.isfinite(storm.speed_kt) or not np.isfinite(storm.toward) or storm.speed_kt < 5: return None
    az, _, d = Geod(ellps="WGS84").inv(storm.lon, storm.lat, lon, lat); k = np.radians(az - storm.toward); along, off = d / 1000 * np.cos(k), abs(d / 1000 * np.sin(k)); return None if along <= 0 else (round(float(along / (storm.speed_kt * 1.852) * 60)), round(float(off)))


def show_storms(table, minutes=30, name="Storms", new=False):
    """Draws find_storms(): a dot and number for each, and an arrow to where it will be if it keeps going."""
    from pyproj import Geod
    from .drawing import _layer, _shape, _store
    if not len(table): raise ValueError("There are no storms in that table")
    g, s = Geod(ellps="WGS84"), []
    for i, r in enumerate(table.itertuples(), 1):
        s.append(_shape("mark", (r.lat, r.lon), f"{i}: {r.dBZ:.0f} dBZ", color="#ff2d2d" if (r.spin_kt or 0) >= 40 else "#ffd23f"))
        if r.toward is not None and np.isfinite(r.toward): lo, la, _ = g.fwd(r.lon, r.lat, r.toward, r.speed_kt * 1852 * minutes / 60); s.append(_shape("arrow", [(r.lat, r.lon), (la, lo)], color="#ffffff", width=2))
    return _layer([{"time": table.attrs.get("time"), "shapes": _store(s)}], name, new, [float(table.lon.min()) - .6, float(table.lon.max()) + .6, float(table.lat.min()) - .5, float(table.lat.max()) + .5])
