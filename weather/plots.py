"""Charts and layers for soundings, cross sections, stations and orbits."""
import datetime as dt, json
import numpy as np
from .nexrad import _when
from .obs import Sounding, stations as _stations
from .orbit import Orbit, SWATHS, circle, edges, orbit, sight_range
from .session import _add, _blob, _bounds, _chart, _cut, _n, _style, _table, line, points


# ---------- soundings
def _moist(p, start):
    """Temperature (°C) of rising cloudy air that has temperature start at 1000 hPa."""
    def slope(p, T): es = 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65)); r = 0.622 * es / (p - es); return (287.05 * T + 2.501e6 * r) / (1005.7 + 2.501e6 ** 2 * r * 0.622 / (287.05 * T * T)) / p
    out, T = [], start + 273.15
    for i, q in enumerate(p):
        if i: h = q - p[i - 1]; k = slope(p[i - 1], T); T += h * slope(p[i - 1] + h / 2, T + k * h / 2)
        out.append(T - 273.15)
    return np.array(out)


def _skew_spec(s):
    p = np.linspace(1000, 200, 161); low = s.p >= 100; z = s.z - s.z[0]; hodo = np.isfinite(s.u) & (z <= 10000)
    want = np.geomspace(s.p[0], 105, 26); at = sorted({int(np.abs(s.p - x).argmin()) for x in want})
    try: par = s.parcel
    except Exception: par = np.full(len(s.p), np.nan)                    # no dewpoint at the surface: draw the rest
    return {"kind": "skewt", "title": f"{s.name}, {(s.time or '')[:16].replace('T', ' ')} UTC", "p": _n(s.p[low]), "t": _n(s.t[low]), "td": _n(s.td[low]), "parcel": _n(par[low]), "z": _n(s.z[low]),
            "barbs": [[_n([s.p[i]])[0], *_n([s.u[i], s.v[i]])] for i in at if np.isfinite(s.u[i])], "hodo": [_n([s.u[i], s.v[i], z[i]]) for i in np.where(hodo)[0]],
            "moist": [{"p": _n(p[::4]), "t": _n(_moist(p, t)[::4])} for t in range(-10, 41, 5)], "table": [[k, v] for k, v in s.indices.items()]}


def plot_skewt(sounding):
    """A Skew-T diagram: temperature (red), dewpoint (green), rising surface air (dashed), wind barbs, hodograph and storm numbers."""
    if not isinstance(sounding, Sounding): raise TypeError("plot_skewt() needs a sounding, such as sounding('KOUN') or gfs().sounding(35, -97)")
    _chart(_skew_spec(sounding))


# ---------- sections through a forecast
def _image(v, title, unit, cmap, range, x, xr, y, yr, over=None, **more):
    """v runs from the bottom row up."""
    from types import SimpleNamespace as NS
    f = NS(values=v, name=title, unit=unit, shape=v.shape, meta={}); c, r = _style(f, cmap or ("RdYlBu_r" if unit == "K" else None), range)
    if cmap is None and unit and "/s" in unit and np.nanmin(v) < 0: c, m = "RdBu_r", float(np.nanmax(np.abs(v))); r = [-m, m] if range is None else r
    s = {"kind": "image", "title": title, "unit": unit, "rgb": _table(c)[1], "range": r, "x": x, "y": y, "xr": [float(a) for a in xr], "yr": [float(a) for a in yr], "nx": v.shape[1], "ny": v.shape[0], "values": _n(v.ravel()), **more}
    if over is not None:
        import contourpy
        from matplotlib.ticker import MaxNLocator
        X, Y = np.linspace(*xr, v.shape[1]), np.linspace(*yr, v.shape[0]); g = contourpy.contour_generator(X, Y, np.ma.masked_invalid(over))
        s["lines"] = [{"z": float(z), "xy": np.round(l[:: max(1, len(l) // 300)], 4).tolist()} for z in MaxNLocator(10).tick_values(np.nanmin(over), np.nanmax(over)) for l in g.lines(float(z)) if len(l) > 5]
    return s


def _levels(grid, variable, a, top, n=110):
    """Evens out the levels (rows) of an array, in the log of pressure or in height. Returns values, axis range, labels and kind."""
    z, is_p = grid.heights(variable); ok = (z >= top) if is_p else np.ones(len(z), bool)
    if ok.sum() < 2: raise ValueError(f"Fewer than two levels lie below {top:g} hPa")
    y = -np.log(z[ok]) if is_p else z[ok]; o = np.argsort(y); y, a = y[o], a[ok][o]; e = np.linspace(y[0], y[-1], n); i = np.clip(np.searchsorted(y, e) - 1, 0, len(y) - 2); t = ((e - y[i]) / (y[i + 1] - y[i]))[:, None]
    ticks = [[float(-np.log(q)), f"{q:g}"] for q in (1000, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10) if y[0] - 0.01 <= -np.log(q) <= y[-1] + 0.01] if is_p else None
    return a[i] * (1 - t) + a[i + 1] * t, (y[0], y[-1]), {"yt": ticks, "ylog": 1} if is_p else {}, "Pressure (hPa)" if is_p else f"Level ({grid.variables[variable].get('levelUnit') or 'model'})"


def _name(grid, variable): v = grid.variables[variable]; return (v["description"] or variable).split(" @")[0], v.get("unit")


def _section_spec(grid, variable, start, end, time=None, lines=None, top=100, cmap=None, range=None):
    from pyproj import Geod
    g = Geod(ellps="WGS84"); az, _, d = g.inv(start[1], start[0], end[1], end[0]); n = 240
    if d < 1000: raise ValueError("The two points need to be at least 1 km apart")
    lo, la, _ = g.fwd(np.full(n, start[1]), np.full(n, start[0]), np.full(n, az), np.linspace(0, d, n)); v = grid.variables.get(variable)
    if v is None: raise KeyError(f"No field called {variable}")
    t = grid._time(v, time); when = v["times"][t] if v["times"] else None; a, yr, more, y = _levels(grid, variable, grid.along(variable, la, lo, (t, t))[0], top); name, unit = _name(grid, variable); over = None
    if lines is not None:
        if lines not in grid.variables: raise KeyError(f"No field called {lines}")
        k = grid._time(grid.variables[lines], when); over = _levels(grid, lines, grid.along(lines, la, lo, (k, k))[0], top)[0]
    if more:
        low = grid.ground(la, lo, when)
        if low is not None: under = np.exp(-np.linspace(*yr, a.shape[0]))[:, None] > low[None]; a = np.where(under, np.nan, a); over = None if over is None else np.where(under, np.nan, over)      # below the ground
    title = name + (f", lines show {_name(grid, lines)[0].lower()}" if lines else "") + (f", {when[:16].replace('T', ' ')} UTC" if when else "")
    return _image(a, title, unit, cmap, range, f"Distance (km), from {start[0]:.1f}, {start[1]:.1f} to {end[0]:.1f}, {end[1]:.1f}", (0, d / 1000), y, yr, over, **more)


def plot_section(grid, variable, start, end, time=None, lines=None, top=100, cmap=None, range=None):
    """A vertical slice through a forecast between two (lat, lon) points. lines is another field to draw over it as contours. top is in hPa."""
    _chart(_section_spec(grid, variable, start, end, time, lines, top, cmap, range))


def _span(grid, variable, start, hours):
    v = grid.variables.get(variable)
    if v is None: raise KeyError(f"No field called {variable}")
    ts = [_when(t) for t in v["times"]]
    if len(ts) < 2: raise ValueError(f"{variable} has only one time")
    i = grid._time(v, start); stop = ts[i] + dt.timedelta(hours=hours); j = max(k for k, t in enumerate(ts) if t <= stop)
    if j == i: raise ValueError("That span holds only one time. Ask for more hours")
    h = np.array([(t - ts[i]).total_seconds() / 3600 for t in ts[i:j + 1]]); e = np.linspace(0, h[-1], max(len(h), 160)); near = np.abs(h[None] - e[:, None]).argmin(1); step = max(6, int(np.ceil(h[-1] / 48)) * 6)
    first = -(ts[i].hour + ts[i].minute / 60) % step if step <= 24 else -(ts[i].hour) % 24
    return i, j, h, e, near, [[float(x), (ts[i] + dt.timedelta(hours=float(x))).strftime("%b %-d" if (ts[i] + dt.timedelta(hours=float(x))).hour == 0 else "%H:00")] for x in np.arange(first, h[-1] + 0.01, step)]


def plot_time_height(grid, variable, lat, lon, hours=72, start=None, top=100, cmap=None, range=None):
    """How a column of air over one place changes with time."""
    i, j, h, e, near, xt = _span(grid, variable, start, hours); a = grid.along(variable, lat, lon, (i, j))[:, :, 0].T; a = np.array([np.interp(e, h, r) for r in a])
    a, yr, more, y = _levels(grid, variable, a, top); name, unit = _name(grid, variable); _chart(_image(a, f"{name} over {lat:.1f}, {lon:.1f}", unit, cmap, range, "Time (UTC)", (0, h[-1]), y, yr, xt=xt, **more))


def plot_hovmoller(grid, variable, lat, level=None, west=-180, east=180, hours=168, start=None, cmap=None, range=None):
    """Values along a latitude as time passes, downward. Moving weather shows as slanted stripes. level is as in the file, such as 50000 (Pa)."""
    i, j, h, e, near, xt = _span(grid, variable, start, hours); lo = np.linspace(west, east, 360); a = grid.along(variable, np.full(360, float(lat)), lo, (i, j), level)[:, 0]; a = np.array([np.interp(e, h, c) for c in a.T]).T[::-1]; name, unit = _name(grid, variable)
    v = grid.variables[variable]; z = f" at {min(v['levels'], key=lambda q: abs(q - level)):g} {v.get('levelUnit') or ''}" if level is not None and v["levels"] else ""
    _chart(_image(a, f"{name}{z} along {abs(lat):g}° {'N' if lat >= 0 else 'S'}", unit, cmap, range, "Longitude", (west, east), "Time", (-h[-1], 0), yt=[[-x, l] for x, l in xt]))


# ---------- stations and orbits
def symbol(code):
    """The standard weather symbol for a report code such as -RA or TSRA, as a character of the symbol font."""
    from metpy.plots.wx_symbols import current_weather, wx_code_map
    c = str(code or "").strip()
    if not c or c == "nan": return None
    n = next((wx_code_map[q] for q in (c, *c.split(), *(x.lstrip("+-") for x in c.split())) if wx_code_map.get(q)), 0)
    if n: n = n - 1000 if n >= 1000 else n; n = n % 100; g = current_weather(n) if n > 3 else ""; return g if g and g.strip() and g != "\0" else None


def show_stations(table=None, units="F", name="Surface stations", new=False):
    """Station plots on the map: temperature, dewpoint, pressure, cloud cover, weather and wind. Zoom in to see more of them."""
    if units not in ("F", "C"): raise ValueError('units can be "F" or "C"')
    d = _stations() if table is None else table; need = {"id", "lat", "lon", "temperature", "dewpoint", "direction", "speed", "pressure", "sky"}
    if not need <= set(d.columns): raise ValueError(f"The table needs these columns: {', '.join(sorted(need))}. Make one with stations()")
    if not len(d): raise ValueError("That table is empty")
    deg = lambda x: None if not np.isfinite(x) else int(round(x * 1.8 + 32 if units == "F" else x)); num = lambda x: None if not np.isfinite(x) else float(x)
    # fuller reports first, so they win when stations would overlap
    d = d.assign(_k=d[["temperature", "dewpoint", "pressure", "speed"]].notna().sum(axis=1)).sort_values(["_k", "id"], ascending=[False, True])
    rows = [{"p": [round(float(r.lon), 4), round(float(r.lat), 4)], "i": r.id, "t": deg(r.temperature), "d": deg(r.dewpoint), "m": None if not np.isfinite(r.pressure) else f"{int(round(r.pressure * 10)) % 1000:03d}", "s": int(r.sky), "w": [num(r.direction), num(r.speed)], "x": getattr(r, "weather", ""), "g": symbol(getattr(r, "weather", "")), "r": getattr(r, "report", "")} for r in d.itertuples()]
    time = d.time.max().strftime("%Y-%m-%dT%H:%M:%SZ") if "time" in d else None
    return _add({"kind": "stations", "name": name, "unit": units, "bounds": _bounds(d.lat, d.lon), "frames": [{"time": time, "points": _blob(np.frombuffer(json.dumps(rows).encode(), "u1"))}]}, None, new, name)


def track(satellite, time=None, minutes=100, swath=None, color="#ffd23f", new=False):
    """Draws a satellite's path over the ground, with the time every ten minutes, and the edges of what its imager sees.

    satellite is a name such as 'SUOMI NPP', or an Orbit. It starts now unless you give a UTC time. swath is a width in km; 0 leaves it out.
    """
    o = satellite if isinstance(satellite, Orbit) else orbit(satellite); t0 = _when(time) if time is not None else dt.datetime.now(dt.timezone.utc)
    if not 1 <= minutes <= 2880: raise ValueError("minutes can be 1 to 2880")
    ts = [t0 + dt.timedelta(seconds=30 * i) for i in range(int(minutes * 2) + 1)]; la, lo, h = o.at(ts)
    if np.ptp(la) < 1 and np.ptp(np.unwrap(np.radians(lo))) < 0.02: return points(la[:1], lo[:1], text=f"{o.name}, {h[0]:.0f} km up", color=color, name=o.name, new=new)      # geostationary: it stays put
    w = SWATHS.get(o.name.upper()) if swath is None else swath; parts = _cut(la, lo)
    if w: parts += [x for a, b in edges(la, lo, w) for x in _cut(a, b)]
    near = [float(lo[0]) - 35, float(lo[0]) + 35, max(-80, float(la[0]) - 30), min(80, float(la[0]) + 30)]
    l = _add({"kind": "contour", "name": f"{o.name} path" + (" and swath" if w else ""), "unit": None, "color": color, "width": 1.8, "labels": False, "bounds": near, "frames": [{"time": None, "lines": _blob(np.frombuffer(json.dumps(parts).encode(), "u1"))}]}, None, new)
    m = [i for i, t in enumerate(ts) if i == 0 or t.minute % 10 == 0 and t.second < 30]; points(la[m], lo[m], text=[f"{ts[i]:%H:%M}" for i in m], color=color, size=3.5, name=f"{o.name} times", _move=False); return l


def ring(lat, lon, km=None, satellite=None, elevation=5, color="#25c4b4", name=None, new=False):
    """A circle around a place: km across the ground, or how far away a satellite can be and still be in view above an elevation (degrees)."""
    if (km is None) == (satellite is None): raise ValueError("Give either km or satellite")
    if satellite is not None:
        o = satellite if isinstance(satellite, Orbit) else orbit(satellite); km = sight_range(float(o.at(dt.datetime.now(dt.timezone.utc) if abs((dt.datetime.now(dt.timezone.utc) - o.epoch).days) < 30 else o.epoch)[2][0]), elevation); name = name or f"{o.name} in view above {elevation:g}°"
    la, lo = circle(lat, lon, km); return line(la, lo, color=color, name=name or f"{km:g} km ring", new=new)
