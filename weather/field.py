"""Field: a 2-D image that knows where it is on the earth. It behaves like a numpy array."""
import copy
import numpy as np


_UNIT = {"gpm": "m", "gp m": "m", "c": "degC", "celsius": "degC", "cel": "degC", "f": "degF", "fahrenheit": "degF", "k": "K", "kelvin": "K", "m.s-1": "m/s", "m s-1": "m/s", "mps": "m/s", "knots": "knot", "kts": "knot", "kt": "knot", "mb": "hPa", "%": "percent", "kg.m-2": "mm", "kg m-2": "mm", "dbz": "dBZ"}


def convert(values, old, new):
    """Numbers from one unit to another."""
    if not new or (old or "").strip().lower() == new.strip().lower(): return np.asarray(values)
    if not old: raise ValueError(f"This has no unit, so it cannot be turned into {new}")
    from metpy.units import units as U
    a, b = (_UNIT.get(u.strip().lower(), u.strip()) for u in (old, new))
    if a == b: return np.asarray(values)
    try: return np.asarray((np.asarray(values, "f8") * U(a) if a not in ("degC", "degF") else U.Quantity(np.asarray(values, "f8"), a)).to(b).m)
    except Exception: raise ValueError(f"{old} cannot be turned into {new}") from None


class Field(np.lib.mixins.NDArrayOperatorsMixin):
    """Values plus latitude, longitude, unit and time.

    Arithmetic and numpy functions work on it directly, so ``a - b`` and ``np.sqrt(a)`` give a new Field
    in the same place. Use ``.values`` for the plain array.
    """
    __array_priority__ = 100

    def __init__(self, values, lat=None, lon=None, name="field", unit=None, time=None, scan=None, meta=None, nav=None):
        self.values = np.asarray(values, dtype=np.float32)
        if self.values.ndim != 2:
            raise ValueError("A Field needs a 2-D array (rows, columns)")
        self.name, self.unit, self.time, self.scan = name, unit, time, scan
        self.meta = dict(meta or {})
        self._nav = nav or _Nav(lat=lat, lon=lon)

    # ---- location
    @property
    def lat(self): return self._nav.get(self.shape)[0]
    @property
    def lon(self): return self._nav.get(self.shape)[1]
    @property
    def shape(self): return self.values.shape
    @property
    def size(self): return self.values.size

    def nearest(self, lat, lon):
        """(row, column) of the pixel nearest a location."""
        la, lo = self.lat, self.lon
        d = (la - lat) ** 2 + (((lo - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) ** 2
        if not np.isfinite(d).any():
            raise ValueError("This field has no valid navigation")
        return tuple(int(i) for i in np.unravel_index(np.nanargmin(d), self.shape))

    def at(self, lat, lon):
        """Value at a location."""
        return float(self.values[self.nearest(lat, lon)])

    def crop(self, south, north, west, east):
        """The part inside a latitude and longitude box."""
        m = (self.lat >= south) & (self.lat <= north) & (self.lon >= west) & (self.lon <= east)
        if not m.any():
            raise ValueError("Nothing in this field falls inside that box")
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        s = np.s_[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
        return Field(self.values[s], self.lat[s], self.lon[s], self.name, self.unit, self.time, None, {k: v for k, v in self.meta.items() if k != "granule"})

    def regrid(self, step=None):
        """Nearest-neighbour resampling to an even latitude and longitude grid (degrees)."""
        from scipy.spatial import cKDTree
        la, lo, ok = self.lat, self.lon, np.isfinite(self.lat) & np.isfinite(self.lon) & np.isfinite(self.values)
        step = step or max(0.005, float(np.sqrt(np.nanmax(la) - np.nanmin(la)) * np.sqrt(np.nanmax(lo) - np.nanmin(lo)) / np.sqrt(self.size)))
        glat, glon = np.arange(np.nanmax(la[ok]), np.nanmin(la[ok]), -step), np.arange(np.nanmin(lo[ok]), np.nanmax(lo[ok]), step)
        glon, glat = np.meshgrid(glon, glat)
        k = np.cos(np.radians(np.nanmean(la[ok])))
        d, i = cKDTree(np.c_[la[ok], lo[ok] * k]).query(np.c_[glat.ravel(), glon.ravel() * k], distance_upper_bound=step * 3, workers=-1)
        v = np.append(self.values[ok], np.nan)[i].reshape(glat.shape)
        return Field(v, glat, glon, self.name, self.unit, self.time)

    # ---- numpy behaviour
    def __array__(self, dtype=None, copy=None):
        return self.values.astype(dtype) if dtype is not None else self.values

    def like(self, values, name=None, unit=...):
        """A new Field in the same place with different values."""
        f = copy.copy(self)
        f.values = np.asarray(values, dtype=np.float32)
        if f.values.shape != self.shape:
            raise ValueError(f"Expected shape {self.shape}, got {f.values.shape}")
        f.meta = {}
        if name: f.name = name
        if unit is not ...: f.unit = unit
        return f

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        if method != "__call__" or kw.get("out"):
            return getattr(ufunc, method)(*[np.asarray(i) if isinstance(i, Field) else i for i in inputs], **kw)
        fs = [i for i in inputs if isinstance(i, Field)]
        for f in fs[1:]:
            if f.shape != fs[0].shape:
                raise ValueError(f"These fields have different sizes, {fs[0].shape} and {f.shape}. Load them at the same detail, or use .regrid().")
        with np.errstate(all="ignore"):
            out = getattr(ufunc, method)(*[i.values if isinstance(i, Field) else i for i in inputs], **kw)
        if not isinstance(out, np.ndarray) or out.shape != fs[0].shape:
            return out
        if out.dtype == bool:
            return out
        sym = {"subtract": "-", "add": "+", "multiply": "*", "divide": "/"}.get(ufunc.__name__)
        names = [i.name if isinstance(i, Field) else f"{i:g}" if np.isscalar(i) else "array" for i in inputs]
        keep = ufunc.__name__ in ("add", "subtract", "maximum", "minimum", "negative", "absolute") and len({f.unit for f in fs}) == 1
        if ufunc.__name__ == "hypot" and all("wind" in f.name.lower() for f in fs): return fs[0].like(out, "Wind speed" + (" at " + fs[0].name.split(" at ")[-1] if " at " in fs[0].name else ""), fs[0].unit)
        return fs[0].like(out, f" {sym} ".join(names) if sym and len(names) == 2 else f"{ufunc.__name__}({', '.join(names)})", fs[0].unit if keep else None)

    def __getitem__(self, k): return self.values[k]

    def to(self, unit):
        """The same field in another unit, such as ir.to('celsius')."""
        return self.like(convert(self.values, self.unit, unit), self.name, unit)

    def where(self, mask, other=np.nan):
        """Keeps values where the mask is true."""
        return self.like(np.where(np.asarray(mask), self.values, other), self.name, self.unit)

    def apply(self, fn, *a, **k):
        """Runs any array function (scipy, jax, tensorflow ...) and keeps the location."""
        return self.like(np.asarray(fn(self.values, *a, **k)), f"{getattr(fn, '__name__', 'result')}({self.name})", self.unit)

    def min(self): return float(np.nanmin(self.values))
    def max(self): return float(np.nanmax(self.values))
    def mean(self): return float(np.nanmean(self.values))
    def std(self): return float(np.nanstd(self.values))

    def to_xarray(self):
        import xarray as xr
        return xr.DataArray(self.values, dims=("y", "x"), coords={"lat": (("y", "x"), self.lat), "lon": (("y", "x"), self.lon)}, name=self.name, attrs={"units": self.unit or "", "time": self.time or ""})

    def __repr__(self):
        ok = np.isfinite(self.values)
        rng = f"{self.min():.5g} to {self.max():.5g}" if ok.any() else "no valid values"
        return f"<Field {self.name!r}, {self.shape[1]} x {self.shape[0]}, {rng}{' ' + self.unit if self.unit else ''}{', ' + self.time if self.time else ''}>"


class _Nav:
    """Latitude and longitude, loaded the first time something needs them."""
    def __init__(self, lat=None, lon=None, load=None):
        self._v, self._load = None if lat is None else (lat, lon), load

    def get(self, shape):
        if self._v is None:
            if self._load is None:
                raise ValueError("This field has no latitude and longitude")
            self._v = self._load()
        la, lo = (np.asarray(a, dtype=np.float32) for a in self._v)
        if la.ndim == 1:
            lo, la = np.meshgrid(lo, la)
        if la.shape != shape:
            raise ValueError(f"Latitude and longitude are {la.shape} but the values are {shape}")
        bad = ~((np.abs(la) <= 90) & (np.abs(lo) <= 360))
        if bad.any():
            la, lo = np.where(bad, np.nan, la), np.where(bad, np.nan, lo)
        self._v = la, (lo + 180) % 360 - 180 if np.nanmax(lo) > 180 else lo
        return self._v
