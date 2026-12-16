"""Getting data: live GOES over ADDE, HYDRA2 granules, and grids. Everything comes back as a Field or a Granule."""
import datetime as dt
import math, os, re
from pathlib import Path
import numpy as np
from .engine import engine, read, EngineError
from .field import Field, _Nav
from .nexrad import RadarVolume, is_level2, _when

ABI = {1: (0.47, "Haze"), 2: (0.64, "Visible"), 3: (0.86, "Vegetation"), 4: (1.37, "Cirrus"), 5: (1.61, "Snow and ice"), 6: (2.24, "Particles"), 7: (3.89, "Fire and fog"), 8: (6.17, "High water vapor"),
       9: (6.93, "Mid water vapor"), 10: (7.34, "Low water vapor"), 11: (8.44, "Cloud phase"), 12: (9.61, "Ozone"), 13: (10.3, "Clean infrared"), 14: (11.2, "Infrared"), 15: (12.3, "Dirty infrared"), 16: (13.3, "CO2")}
SECTORS = {"conus": ("CONUS", 2500), "fulldisk": ("FD", 5424), "meso1": ("M1", 500), "meso2": ("M2", 500)}
DETAIL = {"quick": 900, "standard": 1700, "full": 5424}


def _field(r, name=None, time=None, unit=None, scan=None, meta=None):
    shape = (r["ny"], r["nx"])
    v = read(r["values"][0], shape)
    for p in r["values"][1:]: Path(p).unlink(missing_ok=True)
    if "lat" in r:
        nav = _Nav(read(r["lat"], shape), read(r["lon"], shape))
    else:
        def load(i=r["id"]):
            n = engine("nav", id=i)
            engine("release", id=i)
            return read(n["lat"], shape), read(n["lon"], shape)
        nav = _Nav(load=load)
    return Field(v, name=name or r["name"], unit=unit or r.get("unit"), time=time or r.get("time"), scan=scan, meta=meta, nav=nav)


def adde(server, dataset, descriptor, unit=None, mag=(1, 1), position=0, band=None, frames=1, name=None, **kw):
    """Images from any ADDE server. With frames > 1 you get a list, oldest first."""
    out = []
    for p in range(position - frames + 1, position + 1):
        a = dict(server=server, dataset=dataset, descriptor=descriptor, mag=f"{mag[0]} {mag[1]}", **({} if kw.get("day") else {"position": p}), **kw)
        if unit: a["unit"] = unit
        if band: a["band"] = band
        r = engine("image", **a); f = _field(r, name=name); f.meta["directory"] = {**r["directory"], "url": f"adde://{server}/imagedata?group={dataset}&descriptor={descriptor}"}
        if f.unit == "K": f.values[f.values <= 0] = np.nan       # space comes as 0 K
        out.append(f)
    return out if frames > 1 else out[0]


# ADDE servers that old bundles and scripts still name
MOVED = {"lead.unidata.ucar.edu": "adde.ucar.edu", "motherlode.ucar.edu": "adde.ucar.edu", "idd.unidata.ucar.edu": "adde.ucar.edu", "atm.ucar.edu": "adde.ucar.edu"}


def adde_images(server, dataset, descriptor, position="ALL", **kw):
    """What an ADDE dataset holds: one dict per image, newest last, without fetching any."""
    return engine("images", server=server, dataset=dataset, descriptor=descriptor, **({} if position is None or kw.get("day") else {"position": str(position)}), **{k: v for k, v in kw.items() if v is not None})


def _area(path, band=None):
    """A McIDAS AREA file."""
    r = engine("image", file=str(path), **({"band": band} if band else {})); f = _field(r); f.meta["directory"] = r["directory"]
    if f.unit == "K": f.values[f.values <= 0] = np.nan
    return f


def _is_area(p):
    """McIDAS AREA files start with 64 whole numbers, the second of which is always 4."""
    with Path(p).open("rb") as f: b = f.read(256)
    return len(b) == 256 and (b[4:8] in (b"\4\0\0\0", b"\0\0\0\4")) and b[:4] in (b"\0\0\0\0", b"\1\0\0\0", b"\0\0\0\1")


def goes(band, sector="conus", frames=1, detail="standard", satellite="east", position=0, time=None, step=None):
    """A GOES ABI image for a band (1-16): the latest, or the last one before a UTC time, back to 2018. With frames > 1 you get a list, oldest first.

    step is the minutes between frames. position -1 is the image before the latest, and so on.
    """
    if band not in ABI: raise ValueError("ABI bands run from 1 to 16")
    if sector not in SECTORS: raise ValueError("sector can be " + ", ".join(SECTORS))
    if detail not in DETAIL: raise ValueError("detail can be " + ", ".join(DETAIL))
    if satellite not in ("east", "west"): raise ValueError('satellite can be "east" or "west"')
    if time is not None or step is not None or not engine.ready():              # the archive also serves when there is no data engine to ask
        from .archive import images
        s = [x[0] for x in images((band,), sector, time, satellite, detail, frames, step)]; return s if frames > 1 else s[0]
    code, n = SECTORS[sector]
    n *= 4 if band == 2 else 2 if band in (1, 3, 5) else 1
    k = math.ceil(n / DETAIL[detail])
    m = -k if k > 1 else 1
    um, use = ABI[band]
    return adde("adde.ucar.edu", {"east": "EAST", "west": "WEST"}[satellite], f"{code}C{band:02d}", unit="TEMP" if band > 6 else "ALB", mag=(m, m), frames=frames, position=position, name=f"GOES-{satellite.title()} {um:g} µm {use}")


class Granule:
    """A file with many channels at each pixel. Use granule[...] for an image and granule.spectrum(...) for a spectrum."""
    name = "granule"; time = None; unit = None; parameter = ""; scan = None; axis = "wavenumber"

    def __init__(self): self.coords, self.bands, self._cache = np.array([]), {}, {}

    def _key(self, k):
        if isinstance(k, str):
            if k in self.bands: return self.bands[k]
            raise KeyError(f"No band called {k}. Bands: {', '.join(self.bands) or 'none named'}")
        if isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k < len(self.coords) and (self.bands or len(self.coords) < 60): return int(k)
        return int(np.abs(self.coords - k).argmin())

    def label(self, i):
        for n, j in self.bands.items():
            if j == i: return f"{n} ({self.coords[i]:g} µm)" if self.axis == "wavelength" else n
        return f"{self.coords[i]:.2f} cm⁻¹" if self.axis == "wavenumber" else f"{self.coords[i]:g} µm"

    def __getitem__(self, k):
        """granule['B31'], or granule[900.0] for the nearest wavenumber."""
        i = self._key(k)
        if i not in self._cache:
            if len(self._cache) > 7: self._cache.pop(next(iter(self._cache)))
            f = self._image(i)
            f.name, f.time, f.scan, f.meta = f"{self.name} {self.label(i)}", self.time, self.scan, {"granule": self, "channel": i}
            self._cache[i] = f
        return self._cache[i]

    def spectrum(self, lat=None, lon=None, pixel=None):
        """(coordinates, values) at a location, or at pixel=(column, row)."""
        if pixel is None:
            r, c = self[0 if self.bands else float(self.coords[len(self.coords) // 2])].nearest(lat, lon); pixel = (c, r)
        return self.coords, self._spectra([pixel])[0]

    def broadband(self, low, high):
        """Average over a wavenumber interval, to imitate a broad band from a sounder."""
        i = np.where((self.coords >= low) & (self.coords <= high))[0]
        if not len(i): raise ValueError("No channels in that interval")
        i = i[np.linspace(0, len(i) - 1, min(len(i), 24)).astype(int)]
        fs = [self[float(self.coords[k])] for k in i]
        return fs[0].like(np.nanmean([f.values for f in fs], 0), f"{self.name} {low:g} to {high:g} cm⁻¹", fs[0].unit)

    def __repr__(self): return f"<Granule {self.name}, {len(self.coords)} channels, {self.coords.min():g} to {self.coords.max():g} {'cm⁻¹' if self.axis == 'wavenumber' else 'µm'}{', ' + self.time if self.time else ''}>"


class HydraGranule(Granule):
    """Read by the data engine's HYDRA2 readers."""
    def __init__(self, h, choices, name):
        super().__init__()
        self._id, self.name, self.time = h["id"], name, h["time"]
        self._sets, coords = [], []                                      # one set per reflective / emissive group
        for c in choices:
            m = engine("hydra_channels", id=self._id, choice=c["index"])
            key = tuple(m["wavenumber"])
            if any(s["key"] == key for s in self._sets): continue
            self._sets.append({"key": key, "choice": c["index"], "n": len(key), "parameter": m["parameter"]})
            for b in m["bands"]: self.bands[b["name"]] = len(coords) + b["index"]
            coords += list(key)
        self.coords = np.array(coords, dtype=float)
        self.axis = "wavelength" if self.coords.max() < 100 else "wavenumber"
        if "MODIS" in name: self.scan = 10

    def _split(self, i):
        for s in self._sets:
            if i < s["n"]: return s, i
            i -= s["n"]
        raise IndexError(i)

    def _image(self, i):
        s, k = self._split(i)
        return _field(engine("hydra_image", id=self._id, choice=s["choice"], channel=k), unit="K" if s["parameter"] == "BrightnessTemp" else None)

    def _spectra(self, pixels):
        px = [[int(c), int(r)] for c, r in pixels]
        return np.concatenate([np.array(engine("hydra_spectra", id=self._id, choice=s["choice"], pixels=px)["values"], dtype=float) for s in self._sets], axis=1)


class ArrayGranule(Granule):
    """Read in Python, for files HYDRA2 does not open."""
    axis = "wavelength"
    def __init__(self, name, time, coords, bands, load, nav, unit=None, scan=None, spectra=None):
        super().__init__()
        self.name, self.time, self.coords, self.bands, self._load, self._navv, self.unit, self.scan, self._spec = name, time, np.asarray(coords, float), bands, load, nav, unit, scan, spectra
    def _image(self, i):
        v, u = self._load(i)
        return Field(v, unit=u, nav=self._navv)
    def _spectra(self, pixels):
        if self._spec: return np.array([self._spec(*p) for p in pixels])
        return np.array([[self[i].values[r, c] for i in range(len(self.coords))] for c, r in pixels], dtype=float)


# ---------- readers in Python
VIIRS_UM = dict(M1=.412, M2=.445, M3=.488, M4=.555, M5=.672, M6=.746, M7=.865, M8=1.24, M9=1.378, M10=1.61, M11=2.25, M12=3.7, M13=4.05, M14=8.55, M15=10.763, M16=12.013, I1=.64, I2=.865, I3=1.61, I4=3.74, I5=11.45)


def _viirs(path):
    import h5py
    h = h5py.File(path, "r"); g = h["All_Data"]
    prods = {k.split("-")[1]: k for k in g if re.match(r"VIIRS-[MI]\d+-SDR_All", k)}
    if not prods: return None
    fine = sorted((b for b in prods if b[0] == "I"), key=lambda b: int(b[1:]))
    names = sorted((b for b in prods if b[0] == "M"), key=lambda b: int(b[1:])) or fine
    geo = next((g[k] for k in g if ("MOD-GEO" if names[0][0] == "M" else "IMG-GEO") in k), None)
    if geo is None: raise ValueError("This VIIRS file has no geolocation. Use a combined GMODO or GITCO file.")
    def load(i):
        p = g[prods[names[i]]]
        key = "BrightnessTemperature" if "BrightnessTemperature" in p else "Reflectance"
        raw = p[key][()]
        v = raw.astype("f4")
        if raw.dtype.kind == "u":
            v[raw >= 65528] = np.nan
            fac = p[key + "Factors"][()].reshape(-1, 2); rows = v.shape[0] // len(fac)
            for n, (s, o) in enumerate(fac): v[n * rows:(n + 1) * rows] = v[n * rows:(n + 1) * rows] * s + o
        else: v[v < -900] = np.nan
        return v, "K" if key[0] == "B" else None
    m = re.search(r"_d(\d{8})_t(\d{6})", Path(path).name)
    time = dt.datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").isoformat() + "Z" if m else None
    return ArrayGranule("VIIRS", time, [VIIRS_UM[b] for b in names], {b: i for i, b in enumerate(names)}, load, _Nav(load=lambda: (geo["Latitude"][()], geo["Longitude"][()])), scan=16 if names[0][0] == "M" else 32)


def _abi(path):
    """ABI L1b radiances as brightness temperature or reflectance, or any ABI L2 image."""
    import netCDF4
    d = netCDF4.Dataset(path)
    var = "Rad" if "Rad" in d.variables else "CMI" if "CMI" in d.variables else None
    if var is None: return None
    v = d[var][:].filled(np.nan).astype("f4"); band = int(np.ravel(d["band_id"][:])[0]); unit = None
    if var == "Rad" and band > 6:
        f1, f2, b1, b2 = (float(d["planck_" + k][...]) for k in ("fk1", "fk2", "bc1", "bc2"))
        with np.errstate(all="ignore"): v = (f2 / np.log(f1 / v + 1) - b1) / b2
        unit = "K"
    elif var == "Rad": v, unit = v * float(d["kappa0"][...]) * 100, "%"
    else: unit = "K" if band > 6 else None
    p = d["goes_imager_projection"]; x, y = np.asarray(d["x"][:]), np.asarray(d["y"][:])
    def nav():
        from pyproj import Proj
        H = p.perspective_point_height
        pr = Proj(proj="geos", h=H, lon_0=p.longitude_of_projection_origin, sweep=p.sweep_angle_axis, a=p.semi_major_axis, b=p.semi_minor_axis)
        lo, la = pr(*np.meshgrid(x * H, y * H), inverse=True)
        return la, lo
    um, use = ABI[band]
    sat = {"G16": "GOES-16", "G17": "GOES-17", "G18": "GOES-18", "G19": "GOES-19"}.get(d.platform_ID, d.platform_ID)
    return Field(v, name=f"{sat} {um:g} µm {use}", unit=unit, time=d.time_coverage_start.split(".")[0] + "Z", nav=_Nav(load=nav))


def _ocean(path):
    """NASA ocean colour level 2 (PACE, MODIS, VIIRS): products on a swath, with a spectrum when there is one."""
    import netCDF4
    d = netCDF4.Dataset(path)
    if "geophysical_data" not in d.groups or "navigation_data" not in d.groups: return None
    g, n = d["geophysical_data"], d["navigation_data"]
    nav = _Nav(load=lambda: (n["latitude"][:].filled(np.nan), n["longitude"][:].filled(np.nan)))
    time = getattr(d, "time_coverage_start", "").split(".")[0]; time = time + "Z" if time else None
    cube = next((g[k] for k in g.variables if g[k].ndim == 3), None)
    if cube is not None:
        w = d["sensor_band_parameters"]; w = (w["wavelength_3d"] if "wavelength_3d" in w.variables and len(w["wavelength_3d"]) == cube.shape[2] else w["wavelength"])[:]
        return ArrayGranule("PACE " + cube.name, time, np.asarray(w) / 1000, {}, lambda i: (cube[:, :, i].filled(np.nan), getattr(cube, "units", None)), nav, spectra=lambda c, r: cube[r, c, :].filled(np.nan))
    return Collection(Path(path).name, {k: (lambda k=k: Field(g[k][:].filled(np.nan), name=getattr(g[k], "long_name", k), unit=getattr(g[k], "units", None), time=time, nav=nav)) for k in g.variables if g[k].ndim == 2 and g[k].dtype.kind == "f"})


class Collection:
    """A file with several named fields. Use file['name']."""
    def __init__(self, name, items): self.name, self._items = name, items
    def keys(self): return list(self._items)
    def __iter__(self): return iter(self._items)
    def __getitem__(self, k):
        if k not in self._items: raise KeyError(f"No field called {k}. Try: {', '.join(list(self._items)[:12])}")
        return self._items[k]()
    def __repr__(self): return f"<{self.name}: {', '.join(list(self._items)[:12])}{' ...' if len(self._items) > 12 else ''}>"


class Grid(Collection):
    """Model grids and gridded products, through the data engine's netCDF-java (netCDF, GRIB, OPeNDAP)."""
    def __init__(self, path):
        r = engine("grid_open", path=str(path)); self._id = r["id"]
        self.variables = {v["name"]: v for v in r["variables"]}
        if not self.variables: raise ValueError("No gridded fields in this file")
        super().__init__(Path(str(path)).name, {k: (lambda k=k: self.get(k)) for k in self.variables})
    def get(self, variable, level=None, time=None):
        """One 2-D slice. level is a value such as 500, matched to the nearest. time is an index or a UTC time such as '2026-01-31 12:00'; left out, it is the time nearest now."""
        v = self.variables.get(variable)
        if v is None: raise KeyError(f"No field called {variable}")
        time = self._time(v, time); z = 0
        if level is not None and v["levels"]: z = int(np.abs(np.array(v["levels"], float) - level).argmin())
        lev = f" at {v['levels'][z]:g} {v.get('levelUnit') or ''}".rstrip() if v["levels"] else ""
        f = _field(engine("grid_get", id=self._id, variable=variable, level=z, time=time), name=(v["description"] or variable) + lev, time=v["times"][time] if v["times"] else None)
        la, lo = f.lat, f.lon; dx = float(lo[0, 1] - lo[0, 0])
        if 359 < dx * f.shape[1] < 361 and np.allclose(lo[0], lo[-1]):           # global: repeat the first column so there is no seam
            f = Field(np.c_[f.values, f.values[:, :1]], np.c_[la, la[:, :1]], np.c_[lo, lo[:, :1]], f.name, f.unit, f.time)
        f.meta = {"grid": self, "variable": variable, "time": time}
        return f

    def _time(self, v, time=None):
        if time is not None and not isinstance(time, (str, dt.datetime)): return int(time)
        ts = [dt.datetime.fromisoformat(t.replace("Z", "+00:00")) for t in v["times"]]
        if not ts: return 0
        if time is None:
            now = dt.datetime.now(dt.timezone.utc)
            if not ts[0] <= now <= ts[-1]: return 0
        else:
            now = _when(time)
            if not ts[0] - dt.timedelta(hours=6) <= now <= ts[-1] + dt.timedelta(hours=6): raise ValueError(f"This data runs from {ts[0]:%Y-%m-%d %H:%M} to {ts[-1]:%Y-%m-%d %H:%M} UTC")
        return min(range(len(ts)), key=lambda i: abs(ts[i] - now))

    def _axes(self, variable):
        """Latitudes and longitudes of the grid. One-dimensional when the grid is even."""
        if not hasattr(self, "_geo"): self._geo = {}
        v = self.variables.get(variable)
        if v is None: raise KeyError(f"No field called {variable}")
        k = v["ny"], v["nx"]
        if k not in self._geo:
            r = engine("grid_get", id=self._id, variable=variable, level=0, time=0); Path(r["values"][0]).unlink(missing_ok=True); la, lo = read(r["lat"], k), read(r["lon"], k)
            self._geo[k] = (la[:, 0].astype(float), np.degrees(np.unwrap(np.radians(lo[0].astype(float)))), True) if np.allclose(la[:, 0], la[:, -1], atol=1e-3) and np.allclose(lo[0], lo[-1], atol=1e-3) else (la, lo, False)
        return self._geo[k]

    def _index(self, variable, lat, lon):
        """Row and column, with fractions, of places on the grid. NaN outside it."""
        la, lo, even = self._axes(variable); lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
        if not even:
            from scipy.spatial import cKDTree
            k = np.cos(np.radians(lat.mean())); d, i = cKDTree(np.c_[la.ravel(), lo.ravel() * k]).query(np.c_[lat, ((lon + 180) % 360 - 180) * k])
            r, c = np.unravel_index(i, la.shape); size = np.hypot(*(np.abs(np.gradient(z)).max() for z in (la[:, la.shape[1] // 2], lo[la.shape[0] // 2] * k))) * 2
            return np.where(d < size, r, np.nan), np.where(d < size, c, np.nan)
        y = np.arange(len(la)); r = np.interp(lat, la, y, np.nan, np.nan) if la[-1] > la[0] else np.interp(lat, la[::-1], y[::-1], np.nan, np.nan)
        dx = (lo[-1] - lo[0]) / (len(lo) - 1); c = ((lon - lo[0]) % 360) / dx
        if abs(dx) * len(lo) < 359: c = np.where(c <= len(lo) - 1, c, np.nan)
        return r, c

    def along(self, variable, lat, lon, times=None, level=None):
        """Values at places, for every level: an array (time, level, place). Blended between grid points."""
        v = self.variables.get(variable); r, c = self._index(variable, lat, lon); ok = np.isfinite(r) & np.isfinite(c)
        if not ok.any(): raise ValueError("Those places are outside this grid")
        n = v["nx"]; la, lo, even = self._axes(variable); around = even and abs((lo[-1] - lo[0]) / (n - 1)) * n > 359
        y0, y1 = int(np.floor(r[ok].min())), min(v["ny"] - 1, int(np.floor(r[ok].max())) + 1); x0, x1 = int(np.floor(c[ok].min())), int(np.floor(c[ok].max())) + 1
        if x1 > n - 1:
            if around: x0, x1 = 0, n - 1
            else: x1 = n - 1
        t = (self._time(v),) * 2 if times is None else times; nz = max(1, len(v["levels"]))
        z = (0, nz - 1) if level is None else (int(np.abs(np.array(v["levels"], float) - level).argmin()),) * 2
        q = engine("grid_cube", id=self._id, variable=variable, t=list(t), z=list(z), y=[y0, y1], x=[x0, x1]); a = read(q["values"], q["shape"]).astype(float)
        if around and (x0, x1) == (0, n - 1): a = np.concatenate([a, a[..., :1]], -1)
        rr, cc = r - y0, c - x0; i, j = np.clip(np.floor(np.where(ok, rr, 0)).astype(int), 0, a.shape[2] - 1), np.clip(np.floor(np.where(ok, cc, 0)).astype(int), 0, a.shape[3] - 1)
        i2, j2 = np.minimum(i + 1, a.shape[2] - 1), np.minimum(j + 1, a.shape[3] - 1); s, u = np.where(ok, rr - i, np.nan), np.where(ok, cc - j, np.nan)
        return (a[:, :, i, j] * (1 - u) + a[:, :, i, j2] * u) * (1 - s) + (a[:, :, i2, j] * (1 - u) + a[:, :, i2, j2] * u) * s

    def ground(self, lat, lon, when):
        """Surface pressure (hPa) at places, or None when the file does not have it."""
        n = next((k for k in self.variables if k.lower() in ("pressure_surface", "surface_pressure", "sp")), None)
        if n is None: return None
        v = self.variables[n]; t = self._time(v, when); p = self.along(n, lat, lon, (t, t))[0, 0]; return p / 100 if (v.get("unit") or "").lower() == "pa" else p

    def heights(self, variable):
        """(levels, is_pressure). Pressure comes back in hPa."""
        v = self.variables[variable]; z = np.array(v["levels"], float); u = (v.get("levelUnit") or "").lower()
        if len(z) < 2: raise ValueError(f"{variable} has only one level. Pick a field with several, such as one ending in _isobaric")
        return (z / 100, True) if u in ("pa", "pascal", "pascals") else (z, u in ("hpa", "mb", "mbar", "millibar", "millibars", "hectopascal", "hectopascals"))

    def volume(self, variable, time=None, south=None, north=None, west=None, east=None, top=100, every=1):
        """Every level of a field as a Volume, for isosurface() and volume_render(). The box is in degrees, top in hPa, and every=2 takes every second point."""
        from .solid import grid_volume
        return grid_volume(self, variable, time, south, north, west, east, top, every)

    def curtain(self, variable, start, end, time=None, top=100):
        """A slice between two (lat, lon) points, for show_curtain() and plot_curtain()."""
        from .curtain import grid_curtain
        return grid_curtain(self, variable, start, end, time, top)

    def sounding(self, lat, lon, time=None):
        """The forecast column over a place, ready for plot_skewt()."""
        from .obs import Sounding
        def pick(*w): return next((k for x in w for k in self.variables if k.lower().startswith(x) and len(self.variables[k]["levels"]) > 5 and self.heights(k)[1]), None)
        n = {"t": pick("temperature_iso", "temperature"), "rh": pick("relative_humidity_iso", "relative_humidity"), "u": pick("u-component_of_wind_iso", "u-component"), "v": pick("v-component_of_wind_iso", "v-component"), "z": pick("geopotential_height_iso", "geopotential_height")}
        if not (n["t"] and n["rh"]): raise ValueError("A sounding needs temperature and relative humidity on pressure levels")
        t = self._time(self.variables[n["t"]], time); when = self.variables[n["t"]]["times"][t]; p = np.sort(self.heights(n["t"])[0])[::-1]; col = {}
        for k, name in n.items():
            if name:
                q = self.heights(name)[0]; o = np.argsort(q); i = self._time(self.variables[name], when); a = self.along(name, lat, lon, (i, i))[0, :, 0]
                col[k] = np.interp(np.log(p), np.log(q[o]), a[o], np.nan, np.nan)
        T = col["t"] - 273.15; e = np.clip(col["rh"], 0.5, 100) / 100 * 6.112 * np.exp(17.67 * T / (T + 243.5)); L = np.log(e / 6.112); keep = p >= 50; low = self.ground(lat, lon, when)
        if low is not None and np.isfinite(low[0]): keep &= p <= low[0]                 # models fill in levels that are really underground
        none = np.full(len(p), np.nan); k = 1.943844
        return Sounding(p[keep], T[keep], (243.5 * L / (17.67 - L))[keep], (col.get("u", none) * k)[keep], (col.get("v", none) * k)[keep], col.get("z", none)[keep], f"Forecast at {lat:.1f}, {lon:.1f}", float(lat), float(lon), when)


def gfs(resolution="1p0"):
    """The latest GFS global forecast, from Unidata. resolution is "1p0", "0p5" or "0p25"."""
    name = {"1p0": "Global_onedeg", "0p5": "Global_0p5deg", "0p25": "Global_0p25deg"}[resolution]
    return Grid(f"dods://thredds.ucar.edu/thredds/dodsC/grib/NCEP/GFS/{name}/Best")


SAMPLES = Path(os.environ.get("STUDIO_SAMPLES", Path(__file__).resolve().parents[2] / "inquiries"))
_samples = {"modis": "MOD02/MYD021KM.A2014254.2035.005.2014255172612.hdf", "airs": "2535/AIRS.2023.08.08.124.L1B.AIRS_Rad.v5.0.25.0.G23221105157.hdf",
            "cris": "2780/GCRSO-SCRIF-SCRIS_npp_d20190909_t1925279_e1933257_b40767_c20240912225738614583_noac_ops.h5",
            "viirs": "3055/GMODO-SVM03-SVM04-SVM05_npp_d20150217_t1949404_e1955208_b17145_c20150218214441548199_noaa_ops.h5",
            "ocean": "3161/PACE_OCI.20240902T180431.L2.OC_BGC.V2_0.NRT.nc", "pace": "3161/PACE_OCI.20240902T180431.L2.OC_AOP.V2_0.NRT.nc",
            "profile": "2673/OR_ABI-L2-LVTPC-M3_G16_s20181471257261_e20181471300034_c20181471301362.nc"}


def sample(name):
    """Opens one of the practice files: modis, airs, cris, viirs, pace, ocean or profile."""
    if name not in _samples: raise ValueError("Practice files: " + ", ".join(_samples))
    p = SAMPLES / _samples[name]
    if not p.exists(): raise FileNotFoundError(f"The {name} practice file is not on this computer. Set STUDIO_SAMPLES to the folder that holds {_samples[name]}")
    return open(p)


def open(*paths):
    """Opens satellite or model data. Returns a Field, a Granule (many channels), a RadarVolume or a Collection (many fields)."""
    paths = [str(Path(p).expanduser()) if "://" not in str(p) else str(p) for p in (paths[0] if len(paths) == 1 and isinstance(paths[0], (list, tuple)) else paths)]
    for p in paths:
        if "://" not in p and not Path(p).exists(): raise FileNotFoundError(f"No file at {p}")
    n = Path(paths[0]).name
    from . import curtain, geo, leo
    if "://" not in paths[0] and Path(paths[0]).is_dir():
        if any(geo.HRIT.match(p.name) for p in Path(paths[0]).iterdir()): return geo.read_meteosat(paths)
        raise ValueError(f"{n} is a folder. Open the files in it")
    if len(paths) == 1 and "://" not in paths[0] and Path(paths[0]).suffix.lower() in (".mcv", ".mcvz", ".xidv", ".zidv"): raise ValueError("That is a bundle. Use open_bundle() to open it, or bundle_to_python() to turn it into code")
    if len(paths) == 1 and "://" not in paths[0] and Path(paths[0]).is_file() and _is_area(paths[0]): return _area(paths[0])
    if len(paths) == 1 and "://" not in paths[0] and is_level2(paths[0]): return RadarVolume(Path(paths[0]).read_bytes(), n)
    for test, fn in ((r"(SVDNB|GDNBO)_", leo.read_dnb), (r"(SATMS|GATMO)_", leo.read_atms), (r"NUCAPS-EDR", leo.Nucaps), (r"EFIRE-VIIRS", leo.read_fires), (r"HS_H\d\d_", geo.read_himawari), (geo.HRIT, geo.read_meteosat)):
        if all(re.match(test, Path(p).name) for p in paths): return fn(paths)
    if all(re.match(r"SV[MI]\d\d_", Path(p).name) for p in paths):
        try: return leo.read_band(paths)
        except ValueError as e:
            if "latitude" in str(e): raise
    if len(paths) == 1:
        if re.match(r"CAL_LID_L(1|2_VFM)", n): return curtain.read_calipso(paths[0])
        if "_CS_2B-GEOPROF" in n: return curtain.read_cloudsat(paths[0])
        for test, fn in ((re.match(r"G[MI]\w+-SV", n), _viirs), (re.match(r"OR_ABI-L(1b|2-CMIP)", n), _abi), (re.match(r"(PACE_OCI|AQUA_MODIS|.*VIIRS).*L2", n), _ocean)):
            if test:
                r = fn(paths[0])
                if r is not None: return r
    why = None
    try:
        h = engine("hydra_open", paths=paths)
        sp = [c for c in h["choices"] if c["channels"] > 1]
        if sp:
            name = h["description"] or ("CrIS" if "CRIS" in n or "SCRI" in n else "ATMS" if "ATMS" in n else n.split("_")[0])
            return HydraGranule(h, sp, name)
        if h["choices"]:
            if len(paths) == 1 and Path(paths[0]).suffix in (".nc", ".nc4"):
                try: return Grid(paths[0])
                except (EngineError, ValueError): pass
            return Collection(h["description"] or n, {c["name"]: (lambda c=c: _field(engine("hydra_image", id=h["id"], choice=c["index"], **({"channel": 0} if c["channels"] else {})), name=c["name"], time=h["time"])) for c in h["choices"]})
    except EngineError as e: why = e
    if len(paths) == 1:
        try: return Grid(paths[0])
        except (EngineError, ValueError) as e: why = e
    raise ValueError(f"None of the readers understand {n}. {why or ''}".strip())
