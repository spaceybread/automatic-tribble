"""Observations: weather balloon soundings and surface station reports, live or past."""
import datetime as dt, gzip, io, json, re, time as _clock, urllib.error, urllib.parse, urllib.request
import numpy as np
from .engine import ROOT, RUN
from .nexrad import _when

BALLOONS = {s["id"]: s for s in json.loads((ROOT / "studio" / "data" / "balloons.json").read_text())}
IEM = "https://mesonet.agron.iastate.edu/"


def _get(url, timeout=60, tries=3):
    host = urllib.parse.urlsplit(url).netloc
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "weather-studio"}), timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1: raise OSError(f"{host} answered {e.code}. It may be busy, so try again in a minute") from None
        except OSError:                                              # dropped or refused connections, and time running out
            if i == tries - 1: raise OSError(f"{host} did not answer. It may be busy, so try again in a minute") from None
        _clock.sleep(1 + 2 * i)


class Sounding:
    """A column of air: pressure (hPa), temperature and dewpoint (°C), wind (knots, eastward u and northward v), height (m)."""
    def __init__(self, p, t, td, u, v, z, name, lat=None, lon=None, time=None):
        a = [np.asarray(x, float) for x in (p, t, td, u, v, z)]; ok = np.isfinite(a[0]) & np.isfinite(a[1]); a = [x[ok] for x in a]; o = np.argsort(-a[0], kind="stable"); a = [x[o] for x in a]
        ok = np.r_[True, np.diff(a[0]) < 0][:len(a[0])]                 # a level reported twice counts once
        self.p, self.t, self.td, self.u, self.v, self.z = [x[ok] for x in a]; self.name, self.lat, self.lon, self.time = name, lat, lon, time
        if len(self.p) < 5: raise ValueError(f"{name}: this sounding has too few levels to use")
        self._i = None

    def _units(self):
        from metpy.units import units as U
        ok = np.isfinite(self.td); z = self.z - self.z[0]
        return U, self.p[ok] * U.hPa, self.t[ok] * U.degC, np.minimum(self.td, self.t)[ok] * U.degC, ok, z

    @property
    def parcel(self):
        """Temperature (°C) of surface air lifted through the column."""
        import metpy.calc as M
        U, p, t, td, ok, _ = self._units(); out = np.full(len(self.p), np.nan); out[ok] = M.parcel_profile(p, t[0], td[0]).to("degC").m; return out

    @property
    def indices(self):
        """Storm numbers, worked out by MetPy. Missing ones are left out."""
        if self._i is not None: return self._i
        import warnings, metpy.calc as M
        U, p, t, td, ok, z = self._units(); out = {}
        def put(name, f, unit, n=0):
            try:
                with warnings.catch_warnings(): warnings.simplefilter("ignore"); x = float(f().to(unit).m)
            except Exception: return                                    # a missing layer or a dry column simply has no such number
            if np.isfinite(x): out[name] = round(x, n) if n else int(round(x))
        put("Surface CAPE (J/kg)", lambda: M.surface_based_cape_cin(p, t, td)[0], "J/kg"); put("Surface CIN (J/kg)", lambda: M.surface_based_cape_cin(p, t, td)[1], "J/kg"); put("Mixed-layer CAPE (J/kg)", lambda: M.mixed_layer_cape_cin(p, t, td)[0], "J/kg")
        prof = lambda: M.parcel_profile(p, t[0], td[0])
        put("Lifted index (°C)", lambda: M.lifted_index(p, t, prof())[0], "delta_degC", 1); put("K index (°C)", lambda: M.k_index(p, t, td), "degC", 1); put("Precipitable water (mm)", lambda: M.precipitable_water(p, td), "mm", 1)
        put("Cloud base, LCL (hPa)", lambda: M.lcl(p[0], t[0], td[0])[0], "hPa"); put("Free rise, LFC (hPa)", lambda: M.lfc(p, t, td)[0], "hPa"); put("Storm top, EL (hPa)", lambda: M.el(p, t, td)[0], "hPa")
        w = np.isfinite(self.u) & np.isfinite(z)
        if w.sum() > 5 and z[w][-1] > 6000:
            P, u, v, h = self.p[w] * U.hPa, self.u[w] * U.knot, self.v[w] * U.knot, (z[w] - z[w][0]) * U.m
            def shear(top): a = M.bulk_shear(P, u, v, height=h, depth=top * U.m); return np.hypot(a[0], a[1])
            put("Shear, lowest 1 km (kt)", lambda: shear(1000), "knot"); put("Shear, lowest 6 km (kt)", lambda: shear(6000), "knot")
            def srh(): right = M.bunkers_storm_motion(P, u, v, h)[0]; return M.storm_relative_helicity(h, u, v, depth=3000 * U.m, storm_u=right[0], storm_v=right[1])[2]
            put("Storm helicity, 0-3 km (m²/s²)", srh, "m^2/s^2")
        self._i = out; return out

    def to_pandas(self):
        import pandas as pd
        return pd.DataFrame({"pressure": self.p, "height": self.z, "temperature": self.t, "dewpoint": self.td, "u": self.u, "v": self.v})
    def __repr__(self): return f"<Sounding {self.name}, {self.time}, {len(self.p)} levels, {self.p[0]:.0f} to {self.p[-1]:.0f} hPa>"


def _profiles(s, h):
    """Soundings for one hour. Past ones are kept on disk, because the archive can be slow."""
    p = RUN / "soundings" / f"{s}{h:%Y%m%d%H}.json"
    if p.exists(): return json.loads(p.read_text())
    q = json.loads(_get(f"{IEM}json/raob.py?ts={h:%Y%m%d%H}00&station={s}"))["profiles"]
    if q or dt.datetime.now(dt.timezone.utc) - h > dt.timedelta(days=2): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(q))
    return q


def nearest_balloon(lat, lon):
    """The balloon station nearest a place."""
    return min(BALLOONS, key=lambda k: (BALLOONS[k]["lat"] - lat) ** 2 + (((BALLOONS[k]["lon"] - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) ** 2)


def sounding(station, time=None):
    """The latest balloon sounding from a station such as 'KOUN', or the last one before a UTC time. A (lat, lon) pair picks the nearest station."""
    if not isinstance(station, str): station = nearest_balloon(*station)
    s = station.upper().strip(); s = "K" + s if len(s) == 3 else s
    if not re.fullmatch(r"[A-Z0-9]{4}", s): raise ValueError("A balloon station is named by four letters, such as KOUN")
    t = _when(time) if time is not None else dt.datetime.now(dt.timezone.utc); t = t.replace(minute=0, second=0, microsecond=0)
    # balloons go up at 00 and 12 UTC, with extra ones at 06, 18 and other hours on big days
    hours = [t - dt.timedelta(hours=h) for h in range(37)]; hours = [h for h in hours if h.hour % 12 == 0 or h.hour % 3 == 0 and time is not None]
    for h in hours:
        for q in _profiles(s, h):
            r = [x for x in q["profile"] if x["pres"]]; g = lambda k: np.array([np.nan if x[k] is None else x[k] for x in r], float)
            if np.isfinite(g("tmpc")).sum() < 5: continue
            p, d, f = g("pres"), np.radians(g("drct")), g("sknt"); u, v = -f * np.sin(d), -f * np.cos(d); z = g("hght"); o = np.argsort(p)
            def fill(a):                                                 # winds and temperatures are reported at different heights
                ok = np.isfinite(a[o]); return np.interp(np.log(p), np.log(p[o][ok]), a[o][ok], np.nan, np.nan) if ok.sum() > 1 else a
            m = BALLOONS.get(s, {}); return Sounding(p, g("tmpc"), g("dwpc"), fill(u), fill(v), fill(z), f"{m.get('name', s)} ({s})", m.get("lat"), m.get("lon"), q["valid"])
    raise ValueError(f"No balloon sounding from {s} in the day and a half before {t:%Y-%m-%d %H} UTC." + ("" if s in BALLOONS else " That is not a station I know. See weather.obs.BALLOONS."))


# ---------- surface stations
_SKY = {"CLR": 0, "SKC": 0, "NSC": 0, "NCD": 0, "CAVOK": 0, "FEW": 2, "SCT": 4, "BKN": 6, "OVC": 8, "VV": 9, "OVX": 9}


def _cover(report):
    """Cloud cover in eighths from the report itself: 9 is sky hidden, -1 is not reported."""
    return max((_SKY[x] for x in re.findall(r"\b(CLR|SKC|NSC|NCD|CAVOK|(?:FEW|SCT|BKN|OVC|VV)(?=\d{3}))", str(report).split(" RMK")[0])), default=-1)


def stations(time=None, states=None):
    """Surface weather reports as a table: every reporting airport now, or US states at a past UTC time.

    stations()                                         the last hour, worldwide
    stations('2013-05-20 20:00', ['OK', 'KS', 'TX'])   the past, for the states you name
    """
    import pandas as pd
    if time is None:
        p = RUN / "metars.csv.gz"
        if not p.exists() or _clock.time() - p.stat().st_mtime > 300: RUN.mkdir(exist_ok=True); p.write_bytes(_get("https://aviationweather.gov/data/cache/metars.cache.csv.gz"))
        text = gzip.decompress(p.read_bytes()).decode("utf-8", "replace"); d = pd.read_csv(io.StringIO(text[text.index("raw_text"):]), low_memory=False)
        f = pd.DataFrame({"id": d.station_id, "time": pd.to_datetime(d.observation_time, utc=True), "lat": pd.to_numeric(d.latitude, "coerce"), "lon": pd.to_numeric(d.longitude, "coerce"), "temperature": pd.to_numeric(d.temp_c, "coerce"), "dewpoint": pd.to_numeric(d.dewpoint_c, "coerce"),
                          "direction": pd.to_numeric(d.wind_dir_degrees, "coerce"), "speed": pd.to_numeric(d.wind_speed_kt, "coerce"), "pressure": pd.to_numeric(d.sea_level_pressure_mb, "coerce"), "sky": d.raw_text.map(_cover), "weather": d.wx_string, "report": d.raw_text})
    else:
        if not states: raise ValueError("For past weather, name the states, for example stations('2013-05-20 20:00', ['OK', 'KS'])")
        t = _when(time); states = [states] if isinstance(states, str) else list(states); q = [("data", k) for k in ("tmpf", "dwpf", "drct", "sknt", "mslp", "wxcodes", "metar")] + [("network", f"{s.upper()}_ASOS") for s in states]
        q += [("sts", (t - dt.timedelta(minutes=50)).strftime("%Y-%m-%dT%H:%MZ")), ("ets", (t + dt.timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%MZ")), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("missing", "empty")]
        d = pd.read_csv(io.BytesIO(_get(f"{IEM}cgi-bin/request/asos.py?{urllib.parse.urlencode(q)}", 120)), low_memory=False)
        if not len(d): raise ValueError(f"No reports for {', '.join(states)} near {t:%Y-%m-%d %H:%M} UTC")
        n = lambda k: pd.to_numeric(d[k], "coerce")
        f = pd.DataFrame({"id": d.station, "time": pd.to_datetime(d.valid, utc=True), "lat": n("lat"), "lon": n("lon"), "temperature": (n("tmpf") - 32) / 1.8, "dewpoint": (n("dwpf") - 32) / 1.8, "direction": n("drct"), "speed": n("sknt"), "pressure": n("mslp"), "sky": d.metar.map(_cover), "weather": d.wxcodes, "report": d.metar})
    f["weather"] = f.weather.where(f.weather.notna(), "").astype(str); f["report"] = f.report.where(f.report.notna(), "").astype(str)
    return f[f.lat.notna() & f.lon.notna()].sort_values("time").drop_duplicates("id", keep="last").reset_index(drop=True)
