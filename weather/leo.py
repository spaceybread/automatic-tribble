"""Polar-orbiting weather satellites, Suomi NPP and NOAA-20 and 21: lights at night, microwaves, soundings and fires, live or past."""
import datetime as dt, re, secrets, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .engine import RUN
from .field import Field, _Nav
from .nexrad import _when

UTC = dt.timezone.utc
CRAFT = {"NOAA 20": ("n20", "j01"), "NOAA 21": ("n21", "j02"), "SUOMI NPP": ("snpp", "npp")}
PRODUCTS = {"dnb": ("VIIRS-DNB-SDR", "VIIRS-DNB-GEO"), "atms": ("ATMS-SDR", "ATMS-SDR-GEO"), "nucaps": ("NUCAPS-EDR",), "fires": ("VIIRS_EFIRE_VIIRSI_EDR",), **{f"m{i}": (f"VIIRS-M{i}-SDR", "VIIRS-MOD-GEO-TC") for i in range(1, 17)}, **{f"i{i}": (f"VIIRS-I{i}-SDR", "VIIRS-IMG-GEO-TC") for i in range(1, 6)}}
ATMS_GHZ = [23.8, 31.4, 50.3, 51.76, 52.8, 53.596, 54.4, 54.94, 55.5] + [57.290344] * 6 + [88.2, 165.5, 183.31, 183.31, 183.31, 183.31, 183.31]
ATMS_USE = ["water vapor", "cloud water", "surface", "surface", "air near 900 hPa", "air near 700 hPa", "air near 400 hPa", "air near 250 hPa", "air near 180 hPa", "air near 90 hPa", "air near 50 hPa", "air near 25 hPa", "air near 10 hPa", "air near 5 hPa", "air near 2 hPa", "rain and ice", "rain and ice", "vapor near 800 hPa", "vapor near 700 hPa", "vapor near 500 hPa", "vapor near 400 hPa", "vapor near 300 hPa"]
ATMS_BEAM = [0, 1] + [2] * 13 + [2, 3] + [4] * 5          # which of the five beam positions each channel uses: K, Ka, V, W, G
_D = re.compile(r"_d(\d{8})_t(\d{6})(\d)_e(\d{6})")


def _time(name):
    m = _D.search(name)
    if m: return dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    m = re.search(r"_s(\d{14})", name); return dt.datetime.strptime(m[1], "%Y%m%d%H%M%S").replace(tzinfo=UTC) if m else None


def _iso(t): return t.strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def _geo_for(p, prefixes):
    """The geolocation file that goes with a data file: in the same folder, with the same satellite, day and time."""
    m = re.search(r"_(npp|j01|j02)_d\d{8}_t\d{7}_e\d{7}_b\d{5}", p.name)
    for pre in prefixes:
        g = next(iter(sorted(p.parent.glob(f"{pre}*{m[0] if m else chr(0)}*.h5"))), None)
        if g: return g
    raise ValueError(f"{p.name} has no latitude and longitude. Put its {' or '.join(prefixes)} file in the same folder")


def _find(h, word, key):
    """A dataset inside the All_Data group whose name holds a word."""
    g = h["All_Data"]; k = next((k for k in g if word in k), None); return None if k is None or key not in g[k] else g[k][key]


def _sorted(paths): return sorted((Path(p) for p in paths), key=lambda p: _time(p.name) or dt.datetime.min.replace(tzinfo=UTC))


# ---------- the Day/Night Band
def night_view(radiance, sun):
    """Brightness from 0 to 1 that keeps city lights, moonlit clouds, twilight and daylight all visible in one picture.

    radiance is in W/cm2/sr; sun is the sun's angle from overhead, in degrees.
    """
    with np.errstate(all="ignore"): l = np.log10(np.maximum(radiance, 1e-12))
    ok = np.isfinite(radiance) & np.isfinite(sun); out = np.full(l.shape, np.nan, "f4")
    if not ok.any(): return out
    # each degree of sun height is judged against its own darkest and brightest parts
    e = np.arange(0, 181, 1.0); i = np.clip(np.digitize(sun, e) - 1, 0, 179); dark = sun > 101; lo, hi = np.full(180, np.nan), np.full(180, np.nan)
    for k in np.unique(i[ok & ~dark]):
        v = l[ok & (i == k)]
        if len(v) > 400: lo[k], hi[k] = np.percentile(v, [1, 99.5])
    night = l[ok & dark]
    if len(night) > 400: lo[101:], hi[101:] = np.percentile(night, [.5, 99.7])
    have = np.isfinite(lo)
    if not have.any(): lo[:], hi[:] = np.percentile(l[ok], [1, 99.5]); have[:] = True
    c = e[:-1] + .5; LO, HI = np.interp(sun, c[have], lo[have]), np.interp(sun, c[have], hi[have]); HI = np.maximum(HI, LO + .6); return np.where(ok, np.clip((l - LO) / (HI - LO), 0, 1), np.nan).astype("f4")


def read_dnb(paths):
    """VIIRS Day/Night Band files (SVDNB...) with their geolocation (GDNBO...) beside them. Several in a row are joined."""
    import h5py
    from .data import Collection
    paths = [p for p in _sorted(paths) if "SVDNB" in p.name]
    if not paths: raise ValueError("These are only geolocation files. Open the SVDNB files themselves")
    R, LA, LO, SZ, MO, frac = [], [], [], [], [], []
    for p in paths:
        with h5py.File(p, "r") as h:
            r = _find(h, "DNB-SDR", "Radiance")[()].astype("f4"); g = h if _find(h, "DNB-GEO", "Latitude") is not None else h5py.File(_geo_for(p, ("GDNBO",)), "r"); q = lambda k: _find(g, "DNB-GEO", k)[()]; n = int(np.sum(_find(h, "DNB-SDR", "NumberOfScans")[()])) * 16 or len(r)
            la, lo = (q(k + "_TC") if _find(g, "DNB-GEO", k + "_TC") is not None else q(k) for k in ("Latitude", "Longitude")); R.append(r[:n]); LA.append(la[:n]); LO.append(lo[:n]); SZ.append(q("SolarZenithAngle")[:n]); MO.append(q("LunarZenithAngle")[:n]); frac.append(float(q("MoonIllumFraction")[0]))
            if g is not h: g.close()
    r, la, lo, sz, mo = (np.concatenate(x) for x in (R, LA, LO, SZ, MO)); bad = r < -900 if np.nanmin(r) < -900 else np.zeros(r.shape, bool); r = np.where(bad, np.nan, r); sz = np.where(sz < -900, np.nan, sz); t = _iso(_time(paths[0].name)); nav = _Nav(la, lo); f = lambda v, n, u: (lambda: Field(v() if callable(v) else v, name=n, unit=u, time=t, scan=16, nav=nav))
    c = Collection("VIIRS Day/Night Band", {"Night view": f(lambda: night_view(r, sz), "VIIRS night view", None), "Radiance": f(r * 1e9, "VIIRS day/night radiance", "nW/cm²/sr"), "Sun angle": f(sz, "Sun's angle from overhead", "deg"), "Moon angle": f(np.where(mo < -900, np.nan, mo), "Moon's angle from overhead", "deg")}); c.time, c.moon = t, max(frac); return c


# ---------- ATMS
def read_atms(paths):
    """ATMS microwave brightness temperatures (SATMS...) with their geolocation (GATMO...) beside them."""
    import h5py
    from .data import ArrayGranule
    paths = [p for p in _sorted(paths) if "SATMS" in p.name]
    if not paths: raise ValueError("These are only geolocation files. Open the SATMS files themselves")
    T, LA, LO = [], [], []
    for p in paths:
        with h5py.File(p, "r") as h:
            raw = _find(h, "ATMS-SDR_All", "BrightnessTemperature")[()]; s, o = _find(h, "ATMS-SDR_All", "BrightnessTemperatureFactors")[()][:2]; v = raw * np.float32(s) + np.float32(o); v[raw >= 65528] = np.nan; g = h if _find(h, "ATMS-SDR-GEO", "Latitude") is not None else h5py.File(_geo_for(p, ("GATMO",)), "r"); T.append(v); LA.append(_find(g, "ATMS-SDR-GEO", "BeamLatitude")[()]); LO.append(_find(g, "ATMS-SDR-GEO", "BeamLongitude")[()])
            if g is not h: g.close()
    v, la, lo = (np.concatenate(x) for x in (T, LA, LO)); ok = (np.abs(la) <= 90).all((1, 2)); v, la, lo = v[ok], la[ok], lo[ok]; navs = [_Nav(la[..., k], lo[..., k]) for k in range(5)]; g = _Atms("ATMS", _iso(_time(paths[0].name)), np.arange(1.0, 23), {str(i + 1): i for i in range(22)}, None, navs[2], "K"); g._v, g._navs = v, navs; return g


def _atms_class():
    from .data import ArrayGranule
    class Atms(ArrayGranule):
        """ATMS: granule['1'] to granule['22'], from the surface up through the air."""
        axis = "channel"
        def _key(self, k): return int(k) - 1 if str(k).isdigit() and 1 <= int(k) <= 22 else super()._key(k)
        def label(self, i): return f"channel {i + 1}, {ATMS_GHZ[i]:g} GHz, {ATMS_USE[i]}"
        def _image(self, i): return Field(self._v[..., i], unit="K", nav=self._navs[ATMS_BEAM[i]])
        def _spectra(self, pixels): return np.array([self._v[r, c] for c, r in pixels], dtype=float)
        def __repr__(self): return f"<ATMS, 22 channels, {self._v.shape[0]} scans, {self.time}>"
    return Atms


def _Atms(*a): return _atms_class()(*a)


# ---------- NUCAPS soundings
class Nucaps:
    """Temperature and moisture profiles from CrIS and ATMS, about every 50 km. Use sounding(lat, lon) for one, or get(name, level) for a map."""
    MAPS = {"Temperature": ("K", 1), "H2O_MR": ("g/kg", 1000), "O3_MR": ("ppb", 1e9), "CO_MR": ("ppb", 1e9), "CH4_MR": ("ppb", 1e9)}
    def __init__(self, paths):
        import netCDF4
        paths = _sorted(paths); g = {}; need = ["Latitude", "Longitude", "Time", "Pressure", "Temperature", "H2O_MR", "Surface_Pressure", "Quality_Flag", "Topography", "Skin_Temperature", "O3_MR", "CO_MR", "CH4_MR"]
        for p in paths:
            with netCDF4.Dataset(p) as d:
                for k in need:
                    if k in d.variables: a = np.ma.filled(np.ma.asarray(d[k][:], "f8"), np.nan); a[a < -9000] = np.nan; g.setdefault(k, []).append(a)
        self._g = {k: np.concatenate(v) for k, v in g.items() if len(v) == len(paths)}; self.lat, self.lon, self.p = self._g["Latitude"], self._g["Longitude"], self._g["Pressure"]; n = len(self.lat); self.rows = n // 30 if n % 30 == 0 else None; self.time, self.name = _iso(_time(paths[0].name)), "NUCAPS soundings"
    def __len__(self): return len(self.lat)
    @property
    def good(self):
        """0 where both retrievals worked, 1 where only the microwave one did, 9 where neither did."""
        return np.where(np.isnan(self._g["Quality_Flag"]), 9, self._g["Quality_Flag"])
    def keys(self): return [k for k in self.MAPS if k in self._g]
    def get(self, name="Temperature", level=500, every=False):
        """One field at a pressure (hPa). Profiles that failed are left out unless every is True."""
        if name not in self.keys(): raise KeyError(f"No field called {name}. Fields: {', '.join(self.keys())}")
        u, k = self.MAPS[name]; v = np.array([np.interp(np.log(level), np.log(p), a, np.nan, np.nan) for p, a in zip(self.p, self._g[name])]) * k; v = np.where(level > self._g["Surface_Pressure"], np.nan, v); v = v if every else np.where(self.good == 0, v, np.nan)
        if self.rows is None or self.rows < 2: raise ValueError("This file does not hold whole scans, so it cannot be mapped. Use sounding()")
        s = (self.rows, 30); return Field(v.reshape(s), self.lat.reshape(s), self.lon.reshape(s), f"NUCAPS {name.replace('H2O_MR', 'water vapor').replace('_MR', '').lower() if name != 'Temperature' else 'temperature'} at {level:g} hPa", u, self.time)
    def __getitem__(self, name): return self.get(name)
    def sounding(self, lat, lon, every=False):
        """The nearest profile to a place, ready for plot_skewt(). It holds no wind."""
        from pyproj import Geod
        from .obs import Sounding
        ok = np.isfinite(self.lat) & ((self.good == 0) | every)
        if not ok.any(): raise ValueError("None of these profiles passed NOAA's checks. Use every=True to see them anyway")
        i = np.where(ok)[0]; km = Geod(ellps="WGS84").inv(np.full(len(i), lon), np.full(len(i), lat), self.lon[i], self.lat[i])[2] / 1000; j = i[km.argmin()]
        if km.min() > 300: raise ValueError(f"The nearest good profile is {km.min():.0f} km away")
        p, t, w, ps = self.p[j], self._g["Temperature"][j], np.maximum(self._g["H2O_MR"][j], 1e-8), self._g["Surface_Pressure"][j]; e = p * w / (.62198 + w); L = np.log(np.maximum(e, 1e-6) / 6.112); td = 243.5 * L / (17.67 - L); ok = np.isfinite(t) & (p <= ps) & (p >= 50); p, t, td = p[ok], t[ok] - 273.15, np.minimum(td[ok], t[ok] - 273.15); o = np.argsort(-p); p, t, td = p[o], t[o], td[o]; top = self._g["Topography"][j]
        z = (top if np.isfinite(top) else 0) + np.r_[0, np.cumsum(29.27 * (t[:-1] + t[1:] + 546.3) / 2 * np.log(p[:-1] / p[1:]))]; none = np.full(len(p), np.nan); when = dt.datetime.fromtimestamp(self._g["Time"][j] / 1000, UTC) if np.isfinite(self._g["Time"][j]) else None
        return Sounding(p, t, td, none, none, z, f"NUCAPS at {self.lat[j]:.1f}, {self.lon[j]:.1f}", float(self.lat[j]), float(self.lon[j]), _iso(when) or self.time)
    def __repr__(self): return f"<NUCAPS, {len(self)} soundings, {int((self.good == 0).sum())} good, {self.time}>"


# ---------- fires
def read_fires(paths):
    """Active fires found by VIIRS, as a table: time, lat, lon, power (MW), temperature (K) and confidence."""
    import netCDF4, pandas as pd
    rows = []
    for p in _sorted(paths):
        with netCDF4.Dataset(p) as d:
            g = lambda *n: next((np.ma.filled(np.ma.asarray(d[k][:], "f8"), np.nan) for k in n if k in d.variables), None); la = g("FP_Latitude"); q = lambda k: (lambda a: np.full(len(la), np.nan) if a is None else np.where(a <= -99, np.nan, a))(g(k))
            if la is None or not len(la): continue
            t = _time(p.name); rows.append(pd.DataFrame({"time": pd.Timestamp(t), "lat": la, "lon": g("FP_Longitude"), "power": q("FP_FireRadiativePower"), "temperature": q("FP_BT4um"), "confidence": q("FP_Confidence")}))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["time", "lat", "lon", "power", "temperature", "confidence"]); return d[(d.lat.abs() <= 90) & (d.lon.abs() <= 180)].reset_index(drop=True) if len(d) else d


def show_fires(table, size=5, name="Fires", new=False):
    """Draws fires as dots, brighter and larger with their heat output."""
    from .session import points
    if not len(table): raise ValueError("There were no fires in that pass")
    v = np.nan_to_num(table.power.to_numpy(float), nan=1); return points(table.lat, table.lon, values=v, cmap="hot", range=(0, max(10.0, float(np.percentile(v, 95)))), size=np.clip(size * (.7 + np.sqrt(np.maximum(v, 0)) / 8), 3, 16), name=name, unit="MW", new=new)


# ---------- fetching
def _keys(craft, product, t0, t1):
    host = f"https://noaa-nesdis-{CRAFT[craft][0]}-pds.s3.amazonaws.com/"; out = []; day = (t0 - dt.timedelta(minutes=10)).date()
    while day <= t1.date():
        more = ""
        while True:
            a = t0 if t0.date() == day else None; x = urllib.request.urlopen(f"{host}?list-type=2&prefix={product}/{day:%Y/%m/%d}/{more}", timeout=60).read().decode()
            out += [host + k for k in re.findall(r"<Key>([^<]+\.(?:h5|nc))</Key>", x)]; m = re.search(r"<NextContinuationToken>([^<]+)<", x)
            if not m: break
            last = _time(out[-1]) if out else None
            if last and last > t1: break                              # names run in time order
            more = "&continuation-token=" + urllib.parse.quote(m[1], safe="")
        day += dt.timedelta(days=1)
    best = {}
    for k in out:                                                 # some granules are published twice; the later one wins
        t = _time(k)
        if t and t0 - dt.timedelta(seconds=90) <= t <= t1: best[t] = max(k, best.get(t, ""))
    return [best[t] for t in sorted(best)]


def _get(url):
    d = RUN / "jpss"; d.mkdir(parents=True, exist_ok=True); p = d / url.split("/")[-1]
    if not p.exists(): tmp = p.with_suffix(f".{secrets.token_hex(4)}"); tmp.write_bytes(urllib.request.urlopen(url, timeout=300).read()); tmp.replace(p)
    return p


def polar(product, lat, lon, time=None, satellite="NOAA 20", minutes=None, day=None):
    """The last pass of a polar satellite over a place, from NOAA's public archive. Data appears about an hour after a pass.

    product: "dnb" (lights at night), "atms" (microwaves), "nucaps" (soundings), "fires", or a VIIRS band from "m1" to "m16" and "i1" to "i5".
    satellite: "NOAA 20", "NOAA 21" or "SUOMI NPP". minutes is how much of the pass to fetch. day=True or False asks for a daylight or night pass.
    """
    from .orbit import orbit
    k, s = str(product).lower().strip(), str(satellite).upper().replace("-", " ").strip(); s = {"NPP": "SUOMI NPP", "SNPP": "SUOMI NPP", "NOAA20": "NOAA 20", "NOAA21": "NOAA 21"}.get(s, s)
    if k not in PRODUCTS: raise ValueError(f"There is no product called {product!r}. Products: dnb, atms, nucaps, fires, m1 to m16, i1 to i5")
    if s not in CRAFT: raise ValueError(f"satellite can be {', '.join(CRAFT)}")
    if not (-90 <= lat <= 90 and -360 <= lon <= 360): raise ValueError("lat runs from -90 to 90 and lon from -180 to 180")
    long = minutes or {"atms": 8, "nucaps": 8, "fires": 4, "dnb": 2.8}.get(k, 1.4); t1 = _when(time) if time is not None else dt.datetime.now(UTC) - dt.timedelta(minutes=50); day = False if day is None and k == "dnb" else day
    if not .5 <= long <= 30: raise ValueError("minutes can be 0.5 to 30")
    p = orbit(s).passes(lat, lon, 2.1, t1 - dt.timedelta(days=2.1), above=24)
    if day is not None:
        from .sky import sun_height
        p = p[[(float(sun_height(lat, lon, x.to_pydatetime())) > -.1) == bool(day) for x in p.highest]]
    err = None
    for _, r in p[p.highest <= t1].iloc[::-1].head(5).iterrows():
        mid = r.highest.to_pydatetime(); half = dt.timedelta(minutes=long / 2); sets = [_keys(s, q, mid - half, mid + half) for q in PRODUCTS[k]]
        if not all(sets): err = f"the pass at {mid:%Y-%m-%d %H:%M} UTC is not in the archive"; continue
        if len(sets) == 2: names = {_D.search(u)[0]: u for u in sets[1] if _D.search(u)}; sets[0] = [u for u in sets[0] if _D.search(u)[0] in names]; sets[1] = [names[_D.search(u)[0]] for u in sets[0]]
        if not sets[0]: err = "its position files are missing"; continue
        with ThreadPoolExecutor(6) as ex: files = list(ex.map(_get, [u for q in sets for u in q]))
        old = sorted((RUN / "jpss").glob("*.*"), key=lambda q: q.stat().st_mtime)[:-160]
        for q in old: q.unlink(missing_ok=True)
        main = files[:len(sets[0])]; return {"dnb": read_dnb, "atms": read_atms, "nucaps": Nucaps, "fires": read_fires}.get(k, read_band)(main)
    raise ValueError(f"No {'daylight ' if day else 'night ' if day is False else ''}pass of {s} over {lat:g}, {lon:g} was found in the two days before {t1:%Y-%m-%d %H:%M} UTC" + (f": {err}" if err else ""))


def read_band(paths):
    """One VIIRS band (SVM..., SVI...) with its geolocation beside it, as a Field. Several files in a row are joined."""
    import h5py
    from .data import VIIRS_UM
    paths = _sorted(paths); band = re.search(r"SV([MI])(\d\d)", paths[0].name)
    if not band: raise ValueError(f"{paths[0].name} is not a VIIRS band file")
    b = band[1] + str(int(band[2])); V, LA, LO = [], [], []; pre = ("GMTCO", "GMODO") if b[0] == "M" else ("GITCO", "GIMGO"); hot = b in ("M12", "M13", "M14", "M15", "M16", "I4", "I5"); key = "BrightnessTemperature" if hot else "Reflectance"
    for p in paths:
        if p.name[:5] != paths[0].name[:5]: raise ValueError("Open files of one band at a time")
        with h5py.File(p, "r") as h:
            d = _find(h, f"VIIRS-{b}-SDR", key); raw = d[()]; v = raw.astype("f4")
            if raw.dtype.kind == "u":
                f = _find(h, f"VIIRS-{b}-SDR", key + "Factors")[()].reshape(-1, 2); n = len(v) // len(f); v[raw >= 65528] = np.nan
                for i, (s, o) in enumerate(f): v[i * n:(i + 1) * n] = v[i * n:(i + 1) * n] * s + o
            else: v[v < -900] = np.nan
            with h5py.File(_geo_for(p, pre), "r") as g: w = "GEO"; LA.append(_find(g, w, "Latitude")[()]); LO.append(_find(g, w, "Longitude")[()])
            V.append(v if hot else v * 100)
    craft = next((k for k, c in CRAFT.items() if f"_{c[1]}_" in paths[0].name), ""); return Field(np.concatenate(V), np.concatenate(LA), np.concatenate(LO), f"{craft.title().replace('Noaa', 'NOAA').replace('Npp', 'NPP')} VIIRS {b}, {VIIRS_UM[b]:g} µm", "K" if hot else "%", _iso(_time(paths[0].name)), 16 if b[0] == "M" else 32)
