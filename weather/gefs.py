"""Ensemble forecasts: 31 runs of the GEFS model that start a little differently, so their spread shows how sure a forecast is."""
import datetime as dt, re, secrets, threading, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .engine import RUN
from .field import Field, convert
from .nexrad import _when

UTC = dt.timezone.utc
HOST = "https://noaa-gefs-pds.s3.amazonaws.com/"
MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
FIRST = dt.datetime(2020, 9, 24, tzinfo=UTC)          # before this the model and its files were different
LEVELS = (10, 50, 100, 200, 250, 500, 700, 850, 925, 1000)
# name: (title, names in the file, level in the file or None for pressure levels, unit)
WHAT = {"height": ("Geopotential height", ("HGT",), None, "m"), "temperature": ("Temperature", ("TMP",), None, "K"), "humidity": ("Relative humidity", ("RH",), None, "%"), "wind": ("Wind speed", ("UGRD", "VGRD"), None, "m/s"),
        "surface temperature": ("Temperature at 2 m", ("TMP",), "2 m above ground", "K"), "surface wind": ("Wind speed at 10 m", ("UGRD", "VGRD"), "10 m above ground", "m/s"), "pressure": ("Sea level pressure", ("PRMSL",), "mean sea level", "hPa"),
        "rain": ("Rain and melted snow", ("APCP",), "surface", "mm"), "snow depth": ("Snow depth", ("SNOD",), "surface", "m"), "cape": ("CAPE", ("CAPE",), "180-0 mb above ground", "J/kg"), "water": ("Precipitable water", ("PWAT",), "entire atmosphere", "mm")}
_lock = threading.Lock()


def _url(run, member, hour): return f"{HOST}gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2ap5/{member}.t{run:%H}z.pgrb2a.0p50.f{hour:03d}"


def _read(url, span=None, tries=3):
    for i in range(tries):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={span[0]}-{span[1]}"} if span else {}), timeout=60).read()
            if not span or span[1] == "" or len(b) == span[1] - span[0] + 1: return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): raise
        except OSError: pass
    raise OSError("The ensemble archive stopped answering. Try again in a minute")


def _latest(hour, before=None):
    """The newest run that has reached a forecast hour."""
    t = (before or dt.datetime.now(UTC)) - dt.timedelta(hours=3); t = t.replace(hour=t.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for i in range(6):
        r = t - dt.timedelta(hours=6 * i)
        try: _read(_url(r, MEMBERS[-1], hour) + ".idx"); return r
        except urllib.error.HTTPError: continue
    raise ValueError("No recent ensemble run was found")


def _field(run, member, hour, name, level, span=None):
    """One global field of one member, on a 0.5 degree grid from north to south. Kept on disk."""
    import eccodes as ec
    d = RUN / "gefs"; d.mkdir(parents=True, exist_ok=True); p = d / f"{run:%Y%m%d%H}-{member}-{hour:03d}-{name}-{re.sub(r'[^a-z0-9]+', '', level)}{'-' + span if span else ''}.npy"
    if not p.exists():
        u = _url(run, member, hour)
        try: idx = _read(u + ".idx").decode().splitlines()
        except urllib.error.HTTPError: raise ValueError(f"The {run:%Y-%m-%d %H} UTC run has no file for hour {hour}") from None
        rows = [l.split(":") for l in idx]; i = next((i for i, r in enumerate(rows) if r[3] == name and r[4].startswith(level) and (span is None or r[5].startswith(span))), None)
        if i is None: raise ValueError(f"The ensemble has no {name} at {level}")
        b = _read(u, (int(rows[i][1]), int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else ""))
        with _lock:
            h = ec.codes_new_from_message(b)
            try: ec.codes_set(h, "missingValue", -9999); v = ec.codes_get_values(h).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni")).astype("f4"); ok = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees") == 90 and ec.codes_get(h, "longitudeOfFirstGridPointInDegrees") == 0 and v.shape == (361, 720)
            finally: ec.codes_release(h)
        if not ok: raise ValueError("This ensemble file uses a grid that is not supported")
        v[v == -9999] = np.nan; tmp = p.with_suffix(f".{secrets.token_hex(4)}.npy"); np.save(tmp, v); tmp.replace(p)
    return np.load(p)


def _tidy():
    old = sorted((RUN / "gefs").glob("*.npy"), key=lambda p: p.stat().st_mtime)[:-1500]           # about 1.5 GB
    for p in old: p.unlink(missing_ok=True)


def _cube(what, level, run, hours, over):
    """(times, members, rows, columns) for some forecast hours."""
    title, names, lev, unit = WHAT[what]; lev = lev or f"{level:g} mb"; jobs = []
    for h in hours:
        for m in MEMBERS:
            if what == "rain":                                   # six-hour amounts, added up
                for k in range(h - over + 6, h + 1, 6): jobs.append((run, m, k, "APCP", "surface", f"{k - 6}-{k} hour acc"))
            else:
                for n in names: jobs.append((run, m, h, n, lev))
    with ThreadPoolExecutor(24) as ex: got = np.stack(list(ex.map(lambda j: _field(*j), jobs)))
    a = got.reshape(len(hours), len(MEMBERS), -1, 361, 720); a = a.sum(2) if what == "rain" else np.hypot(a[:, :, 0], a[:, :, 1]) if len(names) == 2 else a[:, :, 0]; _tidy(); return a / 100 if what == "pressure" else a


def _check(what, level):
    k = str(what).lower().strip()
    if k not in WHAT: raise ValueError(f"There is no ensemble field called {what!r}. Fields: {', '.join(WHAT)}")
    if WHAT[k][2] is None:
        level = 500 if level is None else float(level)
        if level not in LEVELS: raise ValueError(f"The ensemble has these levels in hPa: {', '.join(map(str, LEVELS))}")
    return k, level


def _hour(run, t, what, over):
    h = (t - run).total_seconds() / 3600; step = 6 if what == "rain" or h > 240 else 3; h = int(round(h / step) * step)
    if not 0 <= h <= 384: raise ValueError(f"The run from {run:%Y-%m-%d %H} UTC covers {run:%Y-%m-%d %H:%M} to {run + dt.timedelta(hours=384):%Y-%m-%d %H:%M} UTC")
    if what == "rain" and h < over: raise ValueError(f"The run starts at {run:%Y-%m-%d %H:%M} UTC, which is less than {over} hours before that. Ask for a later time, or a smaller over")
    return h


class Ensemble:
    """The same field from every member: the control run and 30 more. NOAA's own mean leaves the control out, so it differs a little. Use mean(), spread(), probability(), percentile() and member() to get Fields."""
    def __init__(self, values, title, unit, time, run, lat=None, lon=None): self.values, self.name, self.unit, self.time, self.run = np.asarray(values, "f4"), title, unit, time, run; self.lat = np.linspace(90, -90, 361) if lat is None else np.asarray(lat, float); self.lon = np.arange(0, 360, .5) if lon is None else np.asarray(lon, float)
    def __len__(self): return len(self.values)
    def _make(self, v, name, unit=...):
        v, lo = (np.c_[v, v[:, :1]], np.r_[self.lon, self.lon[0] + 360]) if abs(self.lon[-1] - self.lon[0]) > 358 else (v, self.lon)
        if lo[-1] > 180 and lo[-1] - lo[0] > 358: k = int(np.searchsorted(lo, 180)); v, lo = np.c_[v[:, k:-1], v[:, :k + 1]], np.r_[lo[k:-1] - 360, lo[:k + 1]]
        return Field(v, self.lat, lo, name, self.unit if unit is ... else unit, self.time, meta={"run": self.run})
    def member(self, i):
        """One run of the model: 0 is the control, 1 to 30 started a little differently."""
        if not 0 <= i < len(self): raise IndexError(f"Members run from 0 to {len(self) - 1}")
        return self._make(self.values[i], f"{self.name}, member {i}")
    def mean(self): return self._make(self.values.mean(0), f"{self.name}, mean of {len(self)} runs")
    def spread(self):
        """How far apart the members are: the standard deviation. Small means they agree."""
        return self._make(self.values.std(0, ddof=1), f"{self.name}, spread of {len(self)} runs")
    def percentile(self, q): return self._make(np.percentile(self.values, q, axis=0), f"{self.name}, {q:g}th percentile")
    def probability(self, above=None, below=None):
        """The percentage of members over or under a value, or between two."""
        if above is None and below is None: raise ValueError("Give above, below or both")
        m = np.ones(self.values.shape, bool); t = []
        if above is not None: m &= self.values > above; t.append(f"above {above:g}")
        if below is not None: m &= self.values < below; t.append(f"below {below:g}")
        return self._make(np.where(np.isfinite(self.values).all(0), 100 * m.mean(0), np.nan), f"Chance of {self.name[0].lower() + self.name[1:]} {' and '.join(t)} {self.unit}", "%")
    def at(self, lat, lon):
        """What every member says at a place, blended between grid points."""
        from scipy.ndimage import map_coordinates
        r = np.interp(-lat, -self.lat, np.arange(len(self.lat))); c = ((lon - self.lon[0]) % 360) / abs(self.lon[1] - self.lon[0]); return np.array([map_coordinates(v, [[r], [c]], order=1, mode="grid-wrap" if abs(self.lon[-1] - self.lon[0]) > 358 else "nearest")[0] for v in self.values])
    def to(self, unit): return Ensemble(convert(self.values, self.unit, unit), self.name, unit, self.time, self.run, self.lat, self.lon)
    def __repr__(self): return f"<Ensemble {self.name}, {len(self)} members, {self.time}, run {self.run}>"


def ensemble(what="height", level=None, time=None, run=None, over=24):
    """One field at one time from all 31 members of the GEFS global ensemble, every 0.5 degrees, up to 16 days ahead.

    what: height, temperature, humidity or wind (these take a level in hPa), surface temperature, surface wind, pressure, rain, snow depth, cape, water.
    time is when it is valid, in UTC, or a number of hours after now. run picks an older start, back to September 2020. For rain, over is the hours added up.
    """
    k, level = _check(what, level); now = dt.datetime.now(UTC)
    if over % 6 or not 6 <= over <= 240: raise ValueError("over can be 6 to 240 hours, in steps of 6")
    if run is not None: r = _when(run); r = r.replace(hour=r.hour // 6 * 6, minute=0, second=0, microsecond=0); t = r + dt.timedelta(hours=float(time)) if isinstance(time, (int, float)) else _when(time) if time is not None else r + dt.timedelta(hours=24)
    else:
        t = now + dt.timedelta(hours=float(time)) if isinstance(time, (int, float)) else _when(time) if time is not None else now + dt.timedelta(hours=24); lead = (t - now).total_seconds() / 3600
        r = _latest(int(min(384, max(6, np.ceil((lead + 12) / 6) * 6)))) if lead > -12 else (t - dt.timedelta(hours=24 if k != "rain" else over)).replace(hour=0, minute=0, second=0, microsecond=0)
    if r < FIRST: raise ValueError(f"Ensemble runs in this form start on {FIRST:%d %B %Y}")
    h = _hour(r, t, k, over); a = _cube(k, level, r, [h], over)[0]; title, _, lev, unit = WHAT[k]; z = f" at {level:g} hPa" if lev is None else f", {over} hours" if k == "rain" else ""
    return Ensemble(a, title + z, unit, f"{r + dt.timedelta(hours=h):%Y-%m-%dT%H:%M:%SZ}", f"{r:%Y-%m-%d %H} UTC")


def spaghetti(e, value, width=1.1, cmap="turbo", name=None, new=False):
    """Draws one contour from every member. Where the lines stay together the members agree. The thick white line is the mean."""
    from .session import S, _blob, _publish, contour, json, BLOBS
    if not isinstance(e, Ensemble): raise TypeError("spaghetti() needs an ensemble()")
    S["hold"] += 1; made = []
    try:
        for i in range(len(e)):
            l = contour(e.member(i), [float(value)], cmap=cmap, width=width, labels=False, new=new and not made); made.append(l)
        p = made[0].panel; feats = [{**f, "z": i} for i, l in enumerate(made) for f in json.loads((BLOBS / l._s["frames"][0]["lines"]).read_bytes())]
        if not feats: raise ValueError(f"No member of {e.name} crosses {value:g} {e.unit}")
        l = made[0]; l._s.update(name=name or f"{e.name}, {value:g} {e.unit} in {len(e)} runs", unit="member", range=[0.0, float(len(e) - 1)], frames=[{"time": e.time, "lines": _blob(np.frombuffer(json.dumps(feats).encode(), "u1"))}]); l.fields = None; p.layers = [x for x in p.layers if x not in made[1:]]; made = [l]
        try: m = contour(e.mean(), [float(value)], color="#ffffff", width=3.2, labels=False, name=f"Mean {value:g} {e.unit}"); made.append(m)
        except ValueError: pass
    except Exception:
        for x in made: x.remove()
        raise
    finally: S["hold"] -= 1; _publish()
    return l


def plume(lat, lon, what="surface temperature", hours=120, step=12, level=None, run=None, over=24):
    """Every member's forecast at one place as a table: one row per time, one column per member."""
    import pandas as pd
    k, level = _check(what, level)
    if step % 6 or step < 6: raise ValueError("step is a multiple of 6 hours")
    if not step <= hours <= 384: raise ValueError("hours can be up to 384")
    r = _when(run) if run is not None else _latest(int(np.ceil(hours / 6) * 6)); r = r.replace(hour=r.hour // 6 * 6, minute=0, second=0, microsecond=0); first = over if k == "rain" else 6 if k == "cape" else 0; hs = list(range(first, int(hours) + 1, int(step))); rows = []
    for i in range(0, len(hs), 6):                        # a few times at once: quicker, without holding all of them in memory
        for c in _cube(k, level, r, hs[i:i + 6], over): rows.append(Ensemble(c, "", WHAT[k][3], None, None).at(lat, lon))
    d = pd.DataFrame(np.array(rows), index=pd.DatetimeIndex([r + dt.timedelta(hours=h) for h in hs], name="time"), columns=[f"member {i}" for i in range(len(MEMBERS))]); title, _, lev, unit = WHAT[k]; d.attrs.update(title=title + (f" at {level:g} hPa" if lev is None else f", {over} hours" if k == "rain" else ""), unit=unit, run=f"{r:%Y-%m-%d %H} UTC", lat=lat, lon=lon); return d


def plot_plume(lat, lon, what="surface temperature", hours=120, step=12, level=None, run=None, over=24, unit=None):
    """Charts every member's forecast at one place, with the mean. The wider the bundle of lines, the less sure the forecast."""
    from .session import _chart, _n
    d = plume(lat, lon, what, hours, step, level, run, over); u = unit or d.attrs["unit"]; v = convert(d.to_numpy(float), d.attrs["unit"], u); x = (d.index - d.index[0]).total_seconds().to_numpy() / 3600; every = max(1, int(np.ceil(len(x) / 9)))
    _chart({"kind": "line", "title": f"{d.attrs['title']} at {lat:.1f}, {lon:.1f}, run {d.attrs['run']}", "x": "Time (UTC)", "y": f"{d.attrs['title']} ({u})", "xt": [[float(x[i]), d.index[i].strftime("%b %-d %H:00")] for i in range(0, len(x), every)], "lines": [{"name": "Members" if i == 0 else "", "x": _n(x), "y": _n(v[:, i]), "color": "#8aa0ad", "w": .8} for i in range(v.shape[1])] + [{"name": "Mean", "x": _n(x), "y": _n(v.mean(1)), "color": "#ff3b6b", "w": 2.6}]})
