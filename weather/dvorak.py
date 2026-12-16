"""Hurricane strength from satellite pictures: McIDAS-V's Advanced Dvorak Technique (ADT), run by the data engine, and the official storm tracks."""
import datetime as dt, gzip, re, secrets
from pathlib import Path
import numpy as np
from .engine import RUN, EngineError, engine
from .field import Field
from .nexrad import _when

UTC = dt.timezone.utc
EYES = ["Eye", "Pinhole eye", "Large eye"]
CLOUDS = ["Uniform cloud", "Embedded center", "Irregular cloud", "Curved band", "Shear"]
SCENES = {"eye": 0, "pinhole eye": 1, "large eye": 2, "uniform cloud": 3, "embedded center": 4, "irregular cloud": 5, "curved band": 6, "shear": 7}
FIXES = ["Given", "Forecast", "Laplacian", "Warmest pixel", "Spiral", "Spiral and ring", "Extrapolated"]
CLASSES = [(34, "Tropical depression"), (64, "Tropical storm"), (83, "Category 1"), (96, "Category 2"), (113, "Category 3"), (137, "Category 4"), (999, "Category 5")]
_SATS = {"GOES-16": 186, "GOES-17": 188, "GOES-18": 190, "GOES-19": 192, "Himawari-8": 86, "Himawari-9": 86, "Meteosat-8": 51, "Meteosat-9": 52, "Meteosat-10": 53, "Meteosat-11": 54}


def category(knots):
    """The Saffir-Simpson class of a wind speed in knots."""
    return next(n for k, n in CLASSES if knots < k)


def _window(f, lat, lon, km=4.0):
    """200 x 200 pixels of about 4 km with a place in the middle, as the technique was built for."""
    if f.unit != "K": raise ValueError(f"ADT needs an infrared image in K, such as goes(13). This one is in {f.unit or 'no unit'}")
    r, c = f.nearest(lat, lon); la, lo = f.lat, f.lon
    if not (2 < r < f.shape[0] - 3 and 2 < c < f.shape[1] - 3): raise ValueError("The storm is at the edge of this image")
    size = np.hypot(la[r + 1, c] - la[r - 1, c], (lo[r + 1, c] - lo[r - 1, c]) * np.cos(np.radians(lat))) * 111.195 / 2; far = np.hypot(la[r, c] - lat, (lo[r, c] - lon + 180) % 360 - 180) * 111.195
    if not np.isfinite(size) or far > 3 * max(size, 2): raise ValueError("This image does not cover the storm")
    k = max(1, int(round(km / size))); rows, cols = r + (np.arange(200) - 100) * k, c + (np.arange(200) - 100) * k
    if size * k > 12: raise ValueError(f"The pixels of this image are {size:.0f} km apart here, which is too coarse. Load it at more detail")
    ok = np.ix_((rows >= 0) & (rows < f.shape[0]), (cols >= 0) & (cols < f.shape[1])); v, a, o = (np.full((200, 200), np.nan, "f4") for _ in range(3)); s = np.ix_(rows[(rows >= 0) & (rows < f.shape[0])], cols[(cols >= 0) & (cols < f.shape[1])]); v[ok], a[ok], o[ok] = f.values[s], la[s], lo[s]
    if la[r + 1, c] > la[r - 1, c]: v, a, o = v[::-1], a[::-1], o[::-1]
    d = np.hypot(a - lat, ((o - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) * 111.195; inner = d < 140
    if (inner & np.isfinite(v)).sum() * (size * k) ** 2 < .85 * np.pi * 140 ** 2: raise ValueError("Part of the storm is missing from this image")
    o = np.where(np.isfinite(o), (o - lon + 180) % 360 - 180 + lon, o)                     # no jump at the date line inside the window
    return np.where(np.isfinite(v), v, 0), np.where(np.isfinite(a), a, 99), np.where(np.isfinite(o), o, 999)


def _angle(name, lat, lon):
    """How slanted the satellite's view of a place is, in degrees from overhead."""
    at = {"GOES-16": -75.2, "GOES-17": -137.2, "GOES-18": -137.0, "GOES-19": -75.2, "Himawari-8": 140.7, "Himawari-9": 140.7, "Meteosat-8": 41.5, "Meteosat-9": 45.5, "Meteosat-10": 0.0, "Meteosat-11": 0.0}.get(name)
    if at is None: return None
    g = np.arccos(np.cos(np.radians(lat)) * np.cos(np.radians(lon - at))); return float(np.degrees(np.arctan2(np.sin(g), np.cos(g) - 6378.137 / 42164)))


class Estimate:
    """One ADT estimate. wind is in knots, pressure in hPa, ci the Dvorak current intensity number from 1 to 8."""
    def __init__(self, r, time, satellite):
        self.raw, self.time, self.satellite = r, time, satellite; self.lat, self.lon, self.ci, self.t, self.wind, self.pressure = r["latitude"], r["longitude"], r["CI"], r["Traw"], r["wind"], r["pressure"] + r["CIadjp"]; self.land = r["land"] == 1; self.scene = "Over land" if self.land else CLOUDS[r["cloudscene"]] if r["cloudscene"] in (3, 4) or r["eyescene"] > 2 else EYES[r["eyescene"]]; self.eye, self.cloud = r["eyet"], r["cloudt"]; self.category = None if self.land else category(self.wind); self.fix = FIXES[r["autopos"]] if r["autopos"] < len(FIXES) else "Given"
    @property
    def text(self):
        """The bulletin as McIDAS-V writes it."""
        return self.raw["text"]
    def __repr__(self): return f"<ADT {self.time[:16].replace('T', ' ')} at {self.lat:.2f}, {self.lon:.2f}: " + ("over land, no estimate>" if self.land else f"CI {self.ci:.1f}, {self.wind:.0f} kt, {self.pressure:.0f} hPa, {self.category}, {self.scene.lower()}>")


def _run(f, lat, lon, _shift=0.0, **k):
    d = RUN / "adt"; d.mkdir(parents=True, exist_ok=True); t = _when(f.time) if f.time else None
    if t is None: raise ValueError("This image has no time, and ADT needs one")
    name = re.match(r"[A-Za-z]+-\d+", f.name); name = name[0] if name else None; paths = []
    try:
        v, la, lo = _window(f, lat, lon); lo = np.where(lo < 900, lo + _shift, lo)
        for a in (v, la, lo): p = d / f"{secrets.token_hex(6)}.f4"; np.asarray(a, "<f4").tofile(p); paths.append(p)
        a = _angle(name, lat, lon); return engine("adt", values=str(paths[0]), lats=str(paths[1]), lons=str(paths[2]), lat=float(lat), lon=float((lon + _shift + 180) % 360 - 180), date=int(t.strftime("%Y%j")), time=int(t.strftime("%H%M%S")), satellite=_SATS.get(name, 0), angle=int(round(a or 0)), **k), name
    finally:
        for p in paths: p.unlink(missing_ok=True)


def find_center(image, lat, lon, _past=None):
    """Looks for a storm's center near a first guess, from the spiral of its clouds and the ring of its eye: (lat, lon, how).

    Weak storms have no clear center from above, so for those, and when nothing convincing is found, the guess comes back unchanged.
    """
    if _past is None: _past = {"initial": _run(image, lat, lon, full=False, land=False, scene=-1)[0]["Traw"]}
    # McIDAS-V's search fails at eastern longitudes. Only distances matter to it, so the picture is moved to 60 W and the answer back
    try: r, _ = _run(image, lat, lon, _shift=-60 - lon, find=True, fix=1, **_past)
    except EngineError: return float(lat), float(lon), "Given"
    a, o = r["latitude"], (r["longitude"] + 60 + lon + 180) % 360 - 180
    if not (abs(a) <= 90 and abs(o) <= 360) or r["autopos"] < 2 or np.hypot(a - lat, ((o - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) > 2: return float(lat), float(lon), "Given"
    return float(a), float((o + 180) % 360 - 180), FIXES[r["autopos"]] if r["autopos"] < len(FIXES) else "Given"


def adt(image, lat, lon, refine=False, scene=None, land=True):
    """How strong a hurricane looks in one infrared image, by the Advanced Dvorak Technique. lat and lon are its center.

    refine searches for the exact center near the one you give. scene forces the cloud pattern, such as "eye" or "shear". land=False gives an estimate over land too.
    This is McIDAS-V's own ADT 8.2.1. One image alone ignores the storm's past, which the full method uses: see analyze_storm(). It is guidance, not a forecast or warning.
    """
    if scene is not None and str(scene).lower() not in SCENES: raise ValueError(f"scene can be {', '.join(SCENES)}")
    how = 0
    if refine: lat, lon, w = find_center(image, lat, lon); how = FIXES.index(w)
    r, sat = _run(image, lat, lon, full=False, land=bool(land), fix=how, scene=-1 if scene is None else SCENES[str(scene).lower()]); return Estimate(r, image.time, sat)


# ---------- official tracks
def _deck(storm):
    from .obs import _get
    m = re.fullmatch(r"(AL|EP|CP|WP|IO|SH|LS)(\d\d)(\d{4})", str(storm).upper().strip())
    if not m: raise ValueError("A storm is named by its basin, number and year, such as AL092022 for Ian")
    if m[1] not in ("AL", "EP", "CP"): raise ValueError("Only Atlantic (AL), East Pacific (EP) and Central Pacific (CP) tracks are published here. For other storms give track= a table of time, lat and lon")
    p = RUN / "tracks" / f"{m[0]}.dat"; now = dt.datetime.now(UTC); n = f"b{m[0].lower()}.dat"
    if not p.exists() or int(m[3]) >= now.year and now.timestamp() - p.stat().st_mtime > 3600:
        err = None
        for u, z in ((f"https://ftp.nhc.noaa.gov/atcf/archive/{m[3]}/{n}.gz", True), (f"https://ftp.nhc.noaa.gov/atcf/btk/{n}", False)):
            try: b = _get(u); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(gzip.decompress(b) if z else b); err = None; break
            except OSError as e: err = e
        if err: raise ValueError(f"The National Hurricane Center has no track for {storm}") from err
    return p.read_text()


def storm_track(storm):
    """A storm's official track from the US National Hurricane Center: time, lat, lon, wind (kt), pressure (hPa) and name, every six hours."""
    import pandas as pd
    rows, name = {}, None
    for l in _deck(storm).splitlines():
        q = [x.strip() for x in l.split(",")]
        if len(q) < 11 or q[4] != "BEST": continue
        la, lo = (float(x[:-1]) / 10 * (-1 if x[-1] in "SW" else 1) for x in q[6:8]); t = dt.datetime.strptime(q[2], "%Y%m%d%H").replace(tzinfo=UTC)
        if q[3].isdigit(): t += dt.timedelta(minutes=int(q[3]))
        rows[t] = (la, lo, float(q[8]), float(q[9]) if float(q[9] or 0) > 800 else np.nan, q[10]); name = q[27].title() if len(q) > 27 and q[27] not in ("", "INVEST") and not re.fullmatch(r"GENESIS\d*", q[27]) else name
    if not rows: raise ValueError(f"The track of {storm} is empty")
    d = pd.DataFrame([(t, *rows[t]) for t in sorted(rows)], columns=["time", "lat", "lon", "wind", "pressure", "status"]); d.attrs.update(storm=str(storm).upper(), name=name or str(storm).upper()); return d


def _place(track, t):
    x = track.time.map(lambda q: q.timestamp()).to_numpy(float); s = t.timestamp()
    if not x[0] - 60 <= s <= x[-1] + 60: raise ValueError(f"The track runs from {track.time.iloc[0]:%Y-%m-%d %H:%M} to {track.time.iloc[-1]:%Y-%m-%d %H:%M} UTC")
    lo = np.degrees(np.unwrap(np.radians(track.lon.to_numpy(float)))); return float(np.interp(s, x, track.lat.to_numpy(float))), float((np.interp(s, x, lo) + 180) % 360 - 180)


def storm_image(lat, lon, time, satellite=None):
    """An infrared image at full detail from whichever satellite sees a place best."""
    from .archive import image
    from .geo import himawari
    t = _when(time); away = lambda at: abs((lon - at + 180) % 360 - 180); s = satellite or min((("east", away(-75.2)), ("west", away(-137))) + ((("himawari", away(140.7)),)), key=lambda q: q[1])[0]
    if s == "himawari": return himawari(13, t, "full", south=lat - 6, north=lat + 6)
    if s not in ("east", "west"): raise ValueError('satellite can be "east", "west" or "himawari"')
    box = (lat > 18.5 and lat < 46 and -112 < lon < -64) if s == "east" else False; return image((13,), "conus" if box else "fulldisk", t, s, "full")[0]


def analyze_storm(storm=None, start=None, end=None, hours=3, track=None, refine=True, initial=None, satellite=None, land=True, progress=True):
    """Follows a storm through time with ADT, each estimate building on the ones before, as forecasters use it. Gives back a table.

    storm is an official name such as 'AL092022' (Ian). track can be your own table of time, lat and lon instead. hours is the step.
    initial is the starting T number; left out, it is the official wind at that time, or one estimate from the first image.
    """
    import pandas as pd
    if (storm is None) == (track is None): raise ValueError("Give either storm or track")
    tr = storm_track(storm) if track is None else track.assign(time=[_when(t.to_pydatetime() if hasattr(t, "to_pydatetime") else t) for t in track.time]).sort_values("time").reset_index(drop=True)
    if len(tr) < 2: raise ValueError("The track needs at least two times")
    if not .25 <= hours <= 12: raise ValueError("hours can be 0.25 to 12")
    a, b = _when(start) if start is not None else tr.time.iloc[0].to_pydatetime(), _when(end) if end is not None else tr.time.iloc[-1].to_pydatetime(); n = int((b - a).total_seconds() // (hours * 3600)) + 1
    if n < 1: raise ValueError("end is before start")
    if n > 400: raise ValueError(f"That is {n} images. Use a longer step or a shorter span")
    d = RUN / "adt"; d.mkdir(parents=True, exist_ok=True); log = d / f"history-{secrets.token_hex(6)}.txt"; out, missed = [], []
    try:
        for i in range(n):
            t = a + dt.timedelta(hours=hours * i); la, lo = _place(tr, t)
            try:
                f = storm_image(la, lo, t, satellite)
                if abs((_when(f.time) - t).total_seconds()) > 45 * 60: raise ValueError("no image close enough in time")
                how = 0
                if refine:
                    x, y, w = find_center(f, la, lo, {"history": str(log)} if out else None)
                    if np.hypot(x - la, (y - lo) * np.cos(np.radians(la))) < .6: la, lo, how = x, y, FIXES.index(w)
                if not out and initial is None: initial = _start(tr, t) or max(1.0, _run(f, la, lo, full=False, land=False, scene=-1)[0]["Traw"])
                r, sat = _run(f, la, lo, full=True, history=str(log), initial=float(initial), land=bool(land), fix=how, scene=-1); out.append(Estimate(r, f.time, sat))
                if callable(progress): progress(out[-1])
                elif progress: print(out[-1], flush=True)
            except (ValueError, OSError) as e:
                missed.append(f"{t:%Y-%m-%d %H:%M}: {e}")
                if callable(progress): progress(None)
                elif progress: print(f"Left out {missed[-1]}", flush=True)
    finally: log.unlink(missing_ok=True)
    if not out: raise ValueError("No image could be analyzed. " + (missed[0] if missed else ""))
    q = pd.DataFrame([{"time": pd.Timestamp(e.time), "lat": e.lat, "lon": e.lon, "ci": np.nan if e.land else round(e.ci, 2), "t": np.nan if e.land else round(e.t, 2), "wind": np.nan if e.land else round(e.wind, 1), "pressure": np.nan if e.land else round(e.pressure, 1), "scene": e.scene, "eye": round(e.eye, 1), "cloud": round(e.cloud, 1), "fix": e.fix} for e in out])
    if "wind" in tr.columns: x = tr.time.map(lambda z: z.timestamp()).to_numpy(float); s = np.array([z.timestamp() for z in q.time]); q["official_wind"] = np.round(np.interp(s, x, tr.wind.to_numpy(float)), 1)
    q.attrs.update(name=tr.attrs.get("name") or "Storm", missed=missed, track=tr); return q


def _start(tr, t):
    """The T number that stands for an official wind speed."""
    if "wind" not in tr.columns: return None
    w = float(np.interp(t.timestamp(), tr.time.map(lambda z: z.timestamp()).to_numpy(float), tr.wind.to_numpy(float)))
    return float(np.interp(w, [25, 30, 35, 45, 55, 65, 77, 90, 102, 115, 127, 140, 155, 170], [1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8]))


def plot_storm(table):
    """Charts a storm's wind from analyze_storm(), beside the official wind when it is known."""
    from .session import _chart, _n
    if not {"time", "wind"} <= set(table.columns): raise ValueError("plot_storm() needs a table from analyze_storm()")
    t0 = table.time.iloc[0]; x = (table.time - t0).dt.total_seconds().to_numpy() / 3600; k = max(1, int(np.ceil(len(x) / 8))); ls = [{"name": "ADT", "x": _n(x), "y": _n(table.wind), "color": "#ff3b6b", "w": 2.2}]
    if "official_wind" in table: ls.append({"name": "Official", "x": _n(x), "y": _n(table.official_wind), "color": "#8aa0ad", "w": 2.2})
    _chart({"kind": "line", "title": f"{table.attrs.get('name', 'Storm')}: wind by ADT", "x": "Time (UTC)", "y": "Wind (kt)", "xt": [[float(x[i]), table.time.iloc[i].strftime("%b %-d %H:00")] for i in range(0, len(x), k)], "lines": ls})


def show_track(storm, new=False):
    """Draws a storm's track, colored by its strength. storm is a name such as 'AL092022', or a table with lat, lon and wind."""
    from .session import line, points
    d = storm_track(storm) if isinstance(storm, str) else storm; n = d.attrs.get("name", "Storm"); line(d.lat, d.lon, color="#c8d0d4", width=1.6, name=f"{n} track", new=new); w = d.wind.to_numpy(float); ok = np.isfinite(w); return points(d.lat[ok], d.lon[ok], values=w[ok], cmap="turbo", range=(25, 140), size=5.5, name=f"{n} strength", unit="kt", _move=False)
