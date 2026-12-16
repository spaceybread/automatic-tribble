"""Lightning seen from space: flashes from the GOES lightning mappers, live or from any date since 2018."""
import datetime as dt, re, secrets, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .archive import craft
from .engine import RUN
from .field import Field
from .nexrad import _when

UTC = dt.timezone.utc


def _host(n): return f"https://noaa-goes{n}.s3.amazonaws.com/"


def _keys(n, t0, t1):
    """Names of the 20-second files that start between two times."""
    out, h = [], (t0 - dt.timedelta(seconds=20)).replace(minute=0, second=0, microsecond=0)
    while h <= t1:
        more = ""
        while True:
            x = urllib.request.urlopen(f"{_host(n)}?list-type=2&prefix=GLM-L2-LCFA/{h:%Y/%j/%H}/{more}", timeout=40).read().decode()
            for k, s in re.findall(r"<Key>([^<]*_s(\d{13})\d_[^<]*)</Key>", x):
                a = dt.datetime.strptime(s, "%Y%j%H%M%S").replace(tzinfo=UTC)
                if t0 - dt.timedelta(seconds=20) < a < t1: out.append(k)
            m = re.search(r"<NextContinuationToken>([^<]+)<", x)
            if not m: break
            more = "&continuation-token=" + urllib.parse.quote(m[1], safe="")
        h += dt.timedelta(hours=1)
    return sorted(out)


def _one(n, key):
    """Time, latitude, longitude, energy and area of the good flashes in one file."""
    import h5py, io
    d = RUN / "glm"; d.mkdir(parents=True, exist_ok=True); p = d / (key.split("/")[-1].split("_e")[0] + ".npy")
    if not p.exists():
        b = urllib.request.urlopen(_host(n) + key, timeout=60).read()
        with h5py.File(io.BytesIO(b), "r") as q:
            s = q.attrs["time_coverage_start"]; base = dt.datetime.fromisoformat((s.decode() if isinstance(s, bytes) else str(s)).replace("Z", "+00:00")).timestamp(); ok = q["flash_quality_flag"][:] == 0
            def g(k):
                h = q[k]; v = h[:]; one = lambda n, x: float(np.ravel(h.attrs.get(n, x))[0]); fill = h.attrs.get("_FillValue"); bad = v == np.ravel(fill)[0] if fill is not None else np.zeros(v.shape, bool)
                if v.dtype.kind == "i" and "_Unsigned" in h.attrs: v = v.view(v.dtype.str.replace("i", "u"))
                v = v.astype("f8") * one("scale_factor", 1) + one("add_offset", 0); v[bad] = np.nan; return v
            a = np.stack([base + g("flash_time_offset_of_first_event"), g("flash_lat"), g("flash_lon"), g("flash_energy"), g("flash_area")], 1)[ok]
        tmp = p.with_suffix(f".{secrets.token_hex(4)}.npy"); np.save(tmp, a); tmp.replace(p)
    return np.load(p)


def lightning(time=None, minutes=15, satellite="east"):
    """Lightning flashes as a table: time, lat, lon, energy (fJ) and area (km²), for the minutes up to a UTC time, or up to now.

    The mapper sees lightning inside clouds as well as strokes to the ground, day and night, from about 54° S to 54° N.
    """
    import pandas as pd
    if not 0 < minutes <= 360: raise ValueError("minutes can be up to 360")
    if satellite not in ("east", "west"): raise ValueError('satellite can be "east" or "west"')
    t1 = _when(time) if time is not None else dt.datetime.now(UTC); t0 = t1 - dt.timedelta(minutes=minutes); n = craft(satellite, t1); keys = _keys(n, t0, t1)
    if not keys: raise ValueError(f"There are no lightning files from GOES-{satellite.title()} for {t0:%Y-%m-%d %H:%M} to {t1:%H:%M} UTC")
    with ThreadPoolExecutor(12) as ex: got = list(ex.map(lambda k: _one(n, k), keys))
    cache = sorted((RUN / "glm").glob("*.npy"), key=lambda p: p.stat().st_mtime)
    for old in cache[:-3000]: old.unlink(missing_ok=True)
    a = np.concatenate(got); a = a[(a[:, 0] >= t0.timestamp()) & (a[:, 0] <= t1.timestamp())]; a = a[np.argsort(a[:, 0])]
    d = pd.DataFrame({"time": pd.to_datetime(a[:, 0], unit="s", utc=True), "lat": a[:, 1], "lon": a[:, 2], "energy": a[:, 3] * 1e15, "area": a[:, 4] / 1e6}); d.attrs.update(satellite=f"GOES-{n}", start=t0.strftime("%Y-%m-%dT%H:%M:%SZ"), end=t1.strftime("%Y-%m-%dT%H:%M:%SZ"), minutes=float(minutes)); return d


def flash_density(flashes, step=0.1, south=None, north=None, west=None, east=None):
    """Flashes per square kilometre per hour, as a Field on an even grid of step degrees."""
    d = flashes
    if not len(d) and south is None: raise ValueError("There were no flashes, so there is nowhere to map")
    s, n, w, e = (x if x is not None else y for x, y in zip((south, north, west, east), (np.floor(d.lat.min()), np.ceil(d.lat.max()), np.floor(d.lon.min()), np.ceil(d.lon.max())) if len(d) else (0,) * 4)); Y, X = np.arange(s, n + step / 2, step), np.arange(w, e + step / 2, step)
    if len(Y) < 3 or len(X) < 3: raise ValueError("That area is too small for this step")
    if len(Y) * len(X) > 4e7: raise ValueError("That is too fine a grid. Use a larger step or a smaller area")
    h = np.histogram2d(d.lat, d.lon, (Y, X))[0]; la, lo = (Y[:-1] + Y[1:]) / 2, (X[:-1] + X[1:]) / 2; area = (step * 111.195) ** 2 * np.cos(np.radians(la))[:, None]; v = h / area * 60 / d.attrs.get("minutes", 60); v[h == 0] = np.nan
    return Field(v[::-1], la[::-1], lo, "Lightning flash density", "flashes/km²/h", d.attrs.get("end"))


def show_lightning(flashes=None, time=None, minutes=15, satellite="east", frames=1, size=4, name=None, new=False):
    """Draws flashes as dots, white for the newest, then yellow to red with age. frames makes a loop, each showing the minutes before it."""
    from .session import _add, _blob, _table, json
    if not 1 <= frames <= 72: raise ValueError("frames can be 1 to 72")
    if flashes is None:
        if frames > 1: t1 = _when(time) if time is not None else dt.datetime.now(UTC); d = lightning(t1, min(360, minutes * frames), satellite)
        else: d = lightning(time, minutes, satellite)
    else: d = flashes
    each = d.attrs.get("minutes", minutes) / frames; end = _when(d.attrs["end"]) if d.attrs.get("end") else d.time.max().to_pydatetime(); sec = d.time.astype("int64").to_numpy() / {"ns": 1e9, "us": 1e6, "ms": 1e3, "s": 1}[getattr(d.time.dtype, "unit", "ns")]; fr = []
    for i in range(frames):
        stop = (end - dt.timedelta(minutes=each * (frames - 1 - i))).timestamp(); m = (sec > stop - each * 60) & (sec <= stop); q = d[m]; age = (stop - sec[m]) / 60
        fr.append({"time": dt.datetime.fromtimestamp(stop, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "points": _blob(np.frombuffer(json.dumps([{"p": [round(float(o), 3), round(float(a), 3)], "v": round(float(g), 2), "t": None} for a, o, g in zip(q.lat, q.lon, age)]).encode(), "u1"))})
    cols = np.array([[255, 255, 255], [255, 244, 140], [255, 190, 40], [240, 90, 30], [150, 25, 40]]) / 255; c, b = _table(cols); return _add({"kind": "points", "name": name or f"Lightning, {d.attrs.get('satellite', 'GOES')}", "unit": "min ago", "size": float(size), "color": None, "cmap": "Lightning age", "rgb": b, "range": [0.0, float(each)], "bounds": None, "frames": fr}, None, new)
