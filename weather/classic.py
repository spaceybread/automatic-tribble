"""McIDAS-V's script functions, for scripts written before Weather Studio.

    run_script('old_script.py')          runs an old script as it is, Python 2 and all
    convert_script('old_script.py')      shows it in Python 3
    from weather.classic import *        uses the old names in new code
"""
import datetime as dt, glob as _glob, json, logging, math, os, re, sys, time as _time, types, warnings
from pathlib import Path
import numpy as np
import weather as W
from . import session as S
from .data import MOVED, Grid, _area, _is_area, adde, adde_images, open as _load
from .engine import DIST, ROOT, EngineError
from .field import Field, convert as _convert
from .solid import Volume

AREA, LATLON, IMAGE, CENTER, ULEFT, ALL, DEFAULT_SIZE = "AREA", "LATLON", "IMAGE", "CENTER", "ULEFT", "ALL", (480, 640)
PROJECTIONS = json.loads((ROOT / "studio" / "data" / "projections.json").read_text())
_told = set()


def _note(text):
    if text not in _told: _told.add(text); print(f"Note: {text}", file=sys.stderr)


def div(a, b):
    """Divides as Python 2 did: whole numbers give a whole number."""
    whole = lambda x: isinstance(x, (int, np.integer)) and not isinstance(x, bool); return a // b if whole(a) and whole(b) else a / b


# ---------- data
class DateTime(str):
    """A time. It prints as McIDAS-V printed it, and knows its parts."""
    def __new__(cls, t=None):
        if isinstance(t, (int, float)): t = dt.datetime.fromtimestamp(t, dt.timezone.utc)
        from .nexrad import _when
        t = _when(t) if t else dt.datetime.now(dt.timezone.utc); x = super().__new__(cls, t.strftime("%Y-%m-%d %H:%M:%SZ")); x.when = t; return x
    def getValue(self): return self.when.timestamp()
    def toString(self): return str(self)
    def formattedString(self, pattern, zone=None): return _java_time(pattern, self.when)
    def dateString(self): return self.when.strftime("%Y-%m-%d")
    def timeString(self): return self.when.strftime("%H:%M:%SZ")


def _java_time(p, t):
    """A Java date pattern, such as HH:mm dd MMM yyyy."""
    k = {"yyyy": "%Y", "yy": "%y", "MMMM": "%B", "MMM": "%b", "MM": "%m", "M": lambda: str(t.month), "dd": "%d", "d": lambda: str(t.day), "DDD": "%j", "D": lambda: str(t.timetuple().tm_yday), "HH": "%H", "H": lambda: str(t.hour), "hh": "%I", "h": lambda: str(int(t.strftime("%I"))), "mm": "%M", "ss": "%S", "SSS": "000", "a": "%p", "EEEE": "%A", "EEE": "%a", "E": "%a", "z": "UTC", "Z": "+0000"}
    def one(m):
        q = m[0]
        if q[0] == "'": return q[1:-1] or "'"
        f = k.get(q) or k.get(q[0] * 4) or k.get(q[0]); return q if f is None else f() if callable(f) else t.strftime(f)
    return re.sub(r"'[^']*'|([A-Za-z])\1*", one, p)


class Data(Field):
    """A Field that also answers the old way: data['nominal-time'], data.getStartTime() and so on."""
    info = {}
    def __getitem__(self, k): return self.info[k] if isinstance(k, str) else super().__getitem__(k)
    def __contains__(self, k): return k in self.info
    def __iter__(self): return iter(self.info)
    def __len__(self): return len(self.info)
    def keys(self): return list(self.info)
    def values_(self): return list(self.info.values())
    def items(self): return list(self.info.items())
    iteritems = items
    def has_key(self, k): return k in self.info
    def get(self, k, default=None): return self.info.get(k, default)
    def getStartTime(self): return DateTime(self.time)
    def clone(self): return self.like(self.values.copy(), self.name, self.unit)
    def getDomainSet(self): return self
    def getUnit(self): return self.unit
    def getLength(self): return self.size
    def getValues(self, *a): return [self.values.ravel().tolist()]
    def getFloats(self, *a): return [self.values.ravel().tolist()]
    def setSamples(self, v, *a): self.values[...] = np.asarray(v, "f4").reshape(self.shape)
    def getSamples(self, *a): return [self.lat.ravel().tolist(), self.lon.ravel().tolist()]
    def getDefaultLayerLabel(self): return f"{self.name} %timestamp%"


def _data(f, info=None):
    d = Data.__new__(Data); d.__dict__ = dict(f.__dict__); d.info = dict(info or getattr(f, "info", {})); return d


class RGB:
    """Three images that make a color picture."""
    def __init__(self, red, green, blue, ranges=None): self.parts, self.ranges, self.time, self.name, self.info = (red, green, blue), ranges, red.time, "RGB", getattr(red, "info", {})
    def getStartTime(self): return DateTime(self.time)
    def __getitem__(self, k): return self.info[k] if isinstance(k, str) else self.parts[k]


class AddeJythonError(Exception): pass
for _n in "InvalidAccounting AccountingRequired InvalidDataset InvalidProject InvalidPort InvalidUser UnknownData BandRequired InvalidUnit Navigation".split(): globals()[f"AddeJython{_n}Error"] = type(f"AddeJython{_n}Error", (AddeJythonError,), {})
class AddeJythonBandNotPresent(AddeJythonError): pass
class AddeJythonServerNotFound(AddeJythonError): pass


def _adde_error(e):
    m = str(e).strip(); k = m.lower()
    if "nodename" in k or "unknown" in k and "host" in k: return AddeJythonServerNotFound(f"The server {m.split(':')[0]} no longer exists, so its images cannot be loaded")
    for words, c in ((("band",), AddeJythonBandRequiredError), (("unknown host", "unknownhost", "connection"), AddeJythonServerNotFound), (("accounting",), AddeJythonInvalidAccountingError), (("unit", "calibration"), AddeJythonInvalidUnitError), (("no images", "no data", "unable to resolve"), AddeJythonUnknownDataError)):   # noqa: F821
        if any(w in k for w in words): return c(m)
    return AddeJythonError(m)


def _day(d):
    if d is None: return None
    d = list(d) if isinstance(d, (list, tuple)) else [d, d]; out = []
    for x in d:
        x = str(x); m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", x); out.append(f"{x[:4]}{dt.date(*map(int, m.groups())).timetuple().tm_yday:03d}" if m else x)
    return " ".join((out * 2)[:2])


def _pair(x): return None if x is None else " ".join(str(i) for i in (x if isinstance(x, (list, tuple)) else (x, x)))


def _info(d, **more):
    t = {k: DateTime(d[k]) for k in ("nominal-time", "start-time") if d.get(k)}; b = d.get("bands") or [None]
    return {**d, **t, "datetime": t.get("start-time") or t.get("nominal-time"), "day": (t.get("nominal-time") or DateTime()).when.strftime("%Y%j"), "bandList": b, "bandNumber": b[0], "imageSize": (d.get("lines"), d.get("elements")), "centerLocation": (d.get("center-latitude"), d.get("center-longitude")), "resolution": (d.get("center-latitude-resolution"), d.get("center-longitude-resolution")), "unitType": d.get("calibration-type"), "satband-band-label": f"Band {b[0]}", **more}


class _Entry:
    """A folder of image files that stands in for a local ADDE dataset."""
    def __init__(self, dataset, mask, format, imageType): self.dataset, self.mask, self.format, self.type = dataset, Path(mask).expanduser(), format, imageType or dataset
    def files(self):
        p = self.mask; l = [Path(x) for x in _glob.glob(str(p / "*" if p.is_dir() else p))]; l = [x for x in l if x.is_file() and not x.name.startswith(".")]; return sorted(l, key=lambda x: (x.stat().st_mtime, x.name))
    def getGroup(self): return self.dataset
    def getDescriptor(self): return self.type
    def getAddress(self): return "localhost"
    def __repr__(self): return f"<Local dataset {self.dataset}: {len(self.files())} files in {self.mask}>"


_entries = {}


def makeLocalADDEEntry(dataset, mask, format=None, imageType=None, save=False): e = _entries[dataset, imageType or dataset] = _Entry(dataset, mask, format, imageType); return e
def getLocalADDEEntry(dataset, imageType=None): return next((e for (d, t), e in _entries.items() if d == dataset and (imageType is None or imageType == t)), None)


def _local(entry, position, band, unit, mag):
    fs = entry.files()
    if not fs: raise AddeJythonUnknownDataError(f"No files match {entry.mask}")                      # noqa: F821
    p = fs[int(position) - 1] if int(position) > 0 else fs[int(position) - 1 if int(position) else -1]; f = _area(p, band) if _is_area(p) else _load(p)
    if hasattr(f, "coords"): f = f[f"B{band}" if band and f"B{band}" in f.bands else f"M{band}" if band and f"M{band}" in f.bands else band or 0]
    if not isinstance(f, Field): raise AddeJythonError(f"{p.name} does not hold a single image")
    k = [max(1, -int(m)) for m in (mag if isinstance(mag, (list, tuple)) else (mag, mag))]
    if k != [1, 1]: f = Field(f.values[::k[0], ::k[1]], f.lat[::k[0], ::k[1]], f.lon[::k[0], ::k[1]], f.name, f.unit, f.time, None, f.meta)
    return _data(f, _info(f.meta.get("directory") or {"lines": f.shape[0], "elements": f.shape[1], "bands": [band], "nominal-time": f.time, "start-time": f.time, "sensor-type": f.name}, url=str(p)))


def loadADDEImage(localEntry=None, server=None, dataset=None, descriptor=None, accounting=None, location=None, coordinateSystem=None, place=None, mag=(1, 1), position=0, unit=None, day=None, time=None, debug=False, track=False, band=None, station=None, size=DEFAULT_SIZE, showUrls=True, **unused):
    """An image from an ADDE server, with what its directory says."""
    if localEntry is not None: return _local(localEntry, position, band, unit, mag)
    if not (server and dataset and descriptor): raise TypeError("must provide localEntry or server, dataset, and descriptor values.")
    if server in ("localhost", "127.0.0.1"):
        e = getLocalADDEEntry(dataset, descriptor)
        if e is None: raise AddeJythonUnknownDataError(f"There is no local dataset {dataset}/{descriptor} here. Make one with makeLocalADDEEntry(dataset, folder)")      # noqa: F821
        return _local(e, position, band, unit, mag)
    server = _server(server); k = {}
    if station is not None: location, coordinateSystem, place = _station(station), LATLON, place or CENTER
    if location is not None: k[{"LATLON": "latlon"}.get(str(coordinateSystem or LATLON).upper(), "linele")] = _pair(location) + (" I" if str(coordinateSystem).upper() == IMAGE else " A" if str(coordinateSystem).upper() == AREA else ""); k["place"] = str(place or CENTER)
    k["size"] = "99999 99999" if str(size).upper() == ALL else _pair(size)
    if day is not None: k["day"] = _day(day)
    if time is not None: k["time"] = _pair(time) + " I"
    if accounting: k["user"], k["proj"] = map(str, accounting)
    try: f = adde(server, dataset, descriptor, unit=unit if isinstance(unit, str) else "BRIT", mag=tuple(int(m) for m in (mag if isinstance(mag, (list, tuple)) else (mag, mag))), position=int(position), band=band, **k)
    except EngineError as e: raise _adde_error(e) from None
    f.meta["directory"]["calibration-type"] = (unit or "BRIT").upper(); return _data(f, _info(f.meta["directory"], server=server, dataset=dataset, descriptor=descriptor, accounting=accounting or ("idv", "0"), debug=bool(debug)))


def _server(s):
    """Servers that moved."""
    new = MOVED.get(str(s).lower())
    if new: _note(f"{s} has been retired, so {new} is asked instead")
    return new or s


def getADDEImage(*a, **k): d = loadADDEImage(*a, **k); return d.info, d


def listADDEImages(localEntry=None, server=None, dataset=None, descriptor=None, accounting=None, location=None, coordinateSystem=None, place=None, position=None, unit=None, day=None, time=None, debug=False, band=None, mag=None, size=None, showUrls=True, **unused):
    """What a dataset holds: one dictionary per image."""
    if localEntry is not None: return [{"url": str(p), "nominal-time": DateTime(p.stat().st_mtime), "dataset": localEntry.dataset} for p in localEntry.files()]
    if not (server and dataset and descriptor): raise TypeError("must provide localEntry or server, dataset, and descriptor values.")
    server = _server(server); k = {"band": band, "day": _day(day), "time": None if time is None else _pair(time) + " I"}
    if accounting: k["user"], k["proj"] = map(str, accounting)
    try: l = adde_images(server, dataset, descriptor, 0 if position is None and day is None else position, **k)
    except EngineError as e: raise _adde_error(e) from None
    return [_info(d, server=server, dataset=dataset, descriptor=descriptor, accounting=accounting or ("idv", "0"), **({"unitType": unit} if unit else {})) for d in l]


def listADDEImageTimes(*a, **k): return [{"day": d["day"], "time": d["nominal-time"].when.strftime("%H:%M:%S")} for d in listADDEImages(*a, **k)]
def listValidUnits(): return ["RAW", "BRIT", "RAD", "ALB", "TEMP"]


# ---------- grids
_grids = {}


def _grid(filename):
    if filename is None: raise ValueError("No filename provided")
    k = str(filename)
    if k not in _grids: _grids[k] = _load(filename)
    return _grids[k]


def loadGrid(filename=None, field=None, level="all", time=None, stride=None, xStride=None, yStride=None, xRange=None, yRange=None, latLonBounds=None, **unused):
    """One field from a file of grids: an image for one level, or a 3-D Volume for level='all' when it has several."""
    g = _grid(filename)
    if not isinstance(g, Grid): raise ValueError(f"{filename} does not hold grids. Use load() to open it")
    if field is None: raise ValueError("No field provided")
    if field not in g.variables: raise ValueError(f"{field} is not in this file. It has {', '.join(list(g.variables)[:20])}")
    v = g.variables[field]; L = v["levels"]; z = None
    if stride is not None and (xStride or yStride): raise ValueError("stride should not be used in combination with xStride or yStride")
    if L and not (isinstance(level, str) and level.lower() == "all"):
        m = re.fullmatch(r"\s*([-\d.eE+]+)\s*(\S.*)?", str(level)); z = float(m[1]); u = (m[2] or "").strip()
        if u: z = float(_convert(z, u, v.get("levelUnit")))
        elif (v.get("levelUnit") or "").lower() == "pa" and z < 1100: z *= 100
    t = int(time) if time is not None and not isinstance(time, str) else 0 if time is None else g._time(v, time)
    info = {"field": field, "filename": str(filename), "dataSourceName": str(filename), "description": v["description"], "units": v["unit"], "levels": L, "level": z, "times": [DateTime(x) for x in v["times"]], "datatype": "float", "info": f"{field} {v['unit']} {v['description']}"}
    if len(L) > 1 and z is None:
        s = max(1, int(stride or xStride or yStride or 1)); k = {}
        if latLonBounds: a, b, c, d = latLonBounds; k = dict(south=min(a, c), north=max(a, c), west=b, east=d)
        r = g.volume(field, time=t, every=s, top=0 if g.heights(field)[1] else -1e9, **k); r.info = info; return r
    f = g.get(field, level=z if z is not None else L[0] if L else None, time=t); sy, sx = int(stride or yStride or 1), int(stride or xStride or 1); y, x = (slice(*(list(r)[:2] if r else (None, None)), q) for r, q in ((yRange, sy), (xRange, sx)))
    if (sy, sx) != (1, 1) or xRange or yRange: f = Field(f.values[y, x], f.lat[y, x], f.lon[y, x], f.name, f.unit, f.time, None, f.meta)
    if latLonBounds: a, b, c, d = latLonBounds; f = f.crop(min(a, c), max(a, c), min(b, d), max(b, d))
    return _data(f, info)


loadFile = loadGrid
def listGridFieldsInFile(filename): l = list(_grid(filename).variables); print("\n".join(l)); return l
def listGridLevelsInField(filename, field): v = _grid(filename).variables[field]; l = [f"{x:g} {v.get('levelUnit') or ''}".strip() for x in v["levels"]]; print("\n".join(l)); return l
def listGridTimesInField(filename, field): l = [DateTime(t) for t in _grid(filename).variables[field]["times"]]; print("\n".join(l)); return l
loadGridListFieldsInFile, loadGridListLevelsInField, loadGridListTimesInField = listGridFieldsInFile, listGridLevelsInField, listGridTimesInField


# ---------- VIIRS and other JPSS files
def _granules(file_list): l = [file_list] if isinstance(file_list, (str, Path)) else list(file_list); return sorted(str(x) for x in l)


def loadVIIRSImage(file_list, field, stride=None, xStride=1, yStride=1, **unused):
    """One VIIRS band, such as 'VIIRS-M5-SDR_All/Reflectance', from a granule with its navigation."""
    fs = _granules(file_list)
    if not fs: raise ValueError("File list empty")
    m = re.search(r"VIIRS-([MI]\d+)-SDR", field); out = []
    for p in fs:
        g = _load(p)
        if m and m[1] not in getattr(g, "bands", {}): continue
        out.append(g[m[1]] if m else g[field])
    if not out: raise ValueError(f"{field} is not in those files")
    f = out[0]
    if len(out) > 1: f = Field(np.concatenate([x.values for x in out]), np.concatenate([x.lat for x in out]), np.concatenate([x.lon for x in out]), f.name, f.unit, f.time, f.scan)
    sy, sx = (stride, stride) if stride else (yStride, xStride)
    if (sy, sx) != (1, 1): f = Field(f.values[::sy, ::sx], f.lat[::sy, ::sx], f.lon[::sy, ::sx], f.name, f.unit, f.time)
    return _data(f, {"field": field, "filename": fs[0], "units": f.unit, "datetime": DateTime(f.time), "start-time": DateTime(f.time), "instrument": "VIIRS", "bandNumber": m[1] if m else None})


loadJPSSImage = getVIIRSImage = loadVIIRSImage
def listVIIRSFieldsInFile(filename): l = [f"VIIRS-{b}-SDR_All/{'BrightnessTemperature' if int(b[1:]) > 11 or b in ('I4', 'I5') else 'Reflectance'}" for b in _load(filename).bands]; print("\n".join(l)); return l
def listVIIRSTimesInField(filename, field=None): t = [DateTime(_load(filename).time)]; print(t[0]); return t
listJPSSFieldsInFile = listVIIRSFieldsInFile
def listJPSSTimeInFile(filename, quiet=False): return listVIIRSTimesInField(filename)[0]


def swathToGrid(data, res, mode=1.0): return _data(data.regrid(res / 111195.0), getattr(data, "info", {}))


# ---------- arithmetic and other helpers for data
def _wrap(f, like): return _data(f, getattr(like, "info", {})) if isinstance(f, Field) else f


def mask(f, op, v, useNaN=1):
    """1 where a comparison holds. Elsewhere missing, or 0 when useNaN is 0."""
    import operator as o
    k = {"<": o.lt, "lt": o.lt, "<=": o.le, "le": o.le, ">": o.gt, "gt": o.gt, ">=": o.ge, "ge": o.ge, "==": o.eq, "eq": o.eq, "!=": o.ne, "ne": o.ne}.get(op.lower())
    if k is None: raise ValueError(f"Unknown comparison {op!r}")
    with np.errstate(invalid="ignore"): m = k(np.asarray(f), np.asarray(v) if isinstance(v, (Field, Volume)) else v)
    return f.like(np.where(m, 1.0, np.nan if useNaN else 0.0), f"mask({f.name})", None)


def rescale(f, inlo, inhi, outlo, outhi):
    """Stretches one range of values onto another. Values outside stop at the ends."""
    return f.like(np.clip((np.asarray(f) - inlo) / (inhi - inlo), 0, 1) * (outhi - outlo) + outlo, f.name, None)


def resampleGrid(old, new):
    """Data from one image at the pixels of another."""
    if old.shape == new.shape and np.allclose(old.lat[::40, ::40], new.lat[::40, ::40], atol=.02, equal_nan=True): return old
    from scipy.spatial import cKDTree
    c = np.nanmean(new.lon); k = math.cos(math.radians(float(np.nanmean(new.lat)))); w = lambda o: (o - c + 180) % 360 - 180; ok = np.isfinite(old.lat) & np.isfinite(old.lon); go = np.isfinite(new.lat) & np.isfinite(new.lon)
    step = np.nanmedian(np.hypot(np.diff(old.lat, axis=0)[:, :-1], np.diff(old.lon, axis=0)[:, :-1] * k)); d, i = cKDTree(np.c_[old.lat[ok], w(old.lon[ok]) * k]).query(np.c_[new.lat[go], w(new.lon[go]) * k], distance_upper_bound=max(3 * step, .05), workers=-1); v = np.full(new.shape, np.nan, "f4"); v[go] = np.append(old.values[ok], np.nan)[i]
    return _wrap(new.like(v, old.name, old.unit), old)


def combineRGB(red, green, blue):
    parts = [red, *(resampleGrid(x, red) for x in (green, blue))]; top = [float(np.nanmax(p.values)) if np.isfinite(p.values).any() else 0 for p in parts]; return RGB(*parts, [(0, 255)] * 3 if 1.5 < max(top) <= 255.5 and all(np.nanmin(p.values) >= -.01 for p in parts) else None)
mycombineRGB = combineRGB3 = combineABIRGB = combineRGB


def newName(f, name, copy=0): g = f.like(np.asarray(f).copy(), name, f.unit); return _wrap(g, f)
def newUnit(f, name, unit): return _wrap(f.like(np.asarray(f), name, unit), f)
def noUnit(f): return _wrap(f.like(np.asarray(f), f.name, None), f)
def substitute(f, low, high, new): a = np.asarray(f); return _wrap(f.like(np.where((a >= low) & (a <= high), new, a), f.name, f.unit), f)
def replaceMissing(f, value): return _wrap(f.like(np.nan_to_num(np.asarray(f), nan=value), f.name, f.unit), f)
setMissing = replaceMissing
def substituteWithMissing(f, value): a = np.asarray(f); return _wrap(f.like(np.where(a == value, np.nan, a), f.name, f.unit), f)
def setToMissing(f, value): return substituteWithMissing(f, value)
def maskGrid(f, m, value=0, resample=0): m = resampleGrid(m, f) if resample else m; a = np.asarray(f); return _wrap(f.like(np.where(np.asarray(m) == value, np.nan, a), f.name, f.unit), f)
def sub(a, b): return a - b
def add(a, b): return a + b
def mul(a, b): return a * b
def makeTimeSequence(l): return list(l)
mergeTimeSequences = makeFlatFieldSequence = makeTimeSequence
def _over(l, fn, word): l = list(l); return _wrap(l[-1].like(fn(np.stack([np.asarray(x) for x in l]), 0), f"{word} {l[-1].name}", l[-1].unit), l[-1])
def averageOverTime(l, makeTimes=0): return _over(l, np.nanmean, "Average")
def maxOverTime(l, makeTimes=0): return _over(l, np.nanmax, "Highest")
def minOverTime(l, makeTimes=0): return _over(l, np.nanmin, "Lowest")
def sumOverTime(l, makeTimes=0): return _over(l, np.nansum, "Total")
def timeStepDifference(l, offset=-1): k = abs(offset); return [b - a for a, b in zip(l, l[k:])]
def differenceFromBaseTime(l): return [x - l[0] for x in l]
def applyToRange(fn, data): return _wrap(data.like(np.asarray(fn(np.asarray(data))), data.name, data.unit), data)
applyToRangeValues = applyToRange
def getSliceAtLevel(v, level): p = v.pressure; i = int(np.abs(np.asarray(p) - float(str(level).split()[0])).argmin()); return Field(v.values[i], v.lat, v.lon, f"{v.name} at {p[i]:g} hPa", v.unit, v.time)
def getSliceAtAltitude(v, alt, unit="m"): return v.level(float(_convert(alt, unit, "km")))
def layerDiff(v, top, bottom, unit=None): return getSliceAtLevel(v, top) - getSliceAtLevel(v, bottom)
def layerAverage(v, top, bottom, unit=None): p = np.asarray(v.pressure); m = (p >= float(top)) & (p <= float(bottom)); return Field(np.nanmean(v.values[m], 0), v.lat, v.lon, f"{v.name}, average", v.unit, v.time)
def makeVector(u, v): return _Flow(u, v)
makeFlowVectors = makeTrueVector = makeVector
def windSpeed(u, v=None): u, v = (u.u, u.v) if v is None else (u, v); return np.hypot(u, v)
def GP2Z(gp): return _wrap(gp.like(np.asarray(gp) / 9.80665, "Height", "m"), gp)
def findUnits(d, rangeOnly=True): u = [getattr(d, "unit", None)]; print(u); return u
def getLatLons(d): return [d.lat.ravel(), d.lon.ravel()]
def getDomainSet(d): return d
def describe(*data):
    """Statistics for one or more fields."""
    out = []
    for d in data:
        a = np.asarray(d, "f8"); a = a[np.isfinite(a)]; q = np.percentile(a, [5, 25, 50, 75, 95]) if len(a) else [np.nan] * 5
        out.append("\n".join(f"{k:<12}: {v}" for k, v in (("Name", getattr(d, "name", "")), ("Length", np.size(d)), ("Missing", np.size(d) - len(a)), ("Min", f"{a.min():.6g}" if len(a) else "none"), ("5th", f"{q[0]:.6g}"), ("Median", f"{q[2]:.6g}"), ("95th", f"{q[4]:.6g}"), ("Max", f"{a.max():.6g}" if len(a) else "none"), ("Mean", f"{a.mean():.6g}" if len(a) else "none"), ("Std Dev", f"{a.std():.6g}" if len(a) else "none"), ("Unit", getattr(d, "unit", None)))))
    t = "\n\n".join(out); print(t); return t
def sparkline(*data):
    out = []
    for d in data: a = np.asarray(d, "f8"); h, e = np.histogram(a[np.isfinite(a)], 30); out.append("".join("▁▂▃▄▅▆▇█"[int(x / max(1, h.max()) * 7)] for x in h) + f"  {e[0]:.5g} to {e[-1]:.5g}")
    t = "\n".join(out); print(t); return t


class _Flow:
    def __init__(self, u, v): self.u, self.v, self.name, self.unit, self.time, self.info = u, v, "Wind", u.unit, u.time, getattr(u, "info", {})


# ---------- the sun
def _sun(d, t=None):
    from .sky import sun_height
    return sun_height(d.lat, d.lon, (t.when if isinstance(t, DateTime) else t) or d.time)
def cos_solar_zenith(d, t=None): return _wrap(d.like(_sun(d, t), "Cosine of solar zenith angle", None), d)
getCosSolarZenith = cos_solar_zenith
def getSolarZenith(d, t=None): return _wrap(d.like(np.degrees(np.arccos(np.clip(_sun(d, t), -1, 1))), "Solar zenith angle", "degrees"), d)
def getElevationAngle(d, t=None): return _wrap(d.like(90 - np.asarray(getSolarZenith(d, t)), "Solar elevation angle", "degrees"), d)
def convertDateTimeToJavaUtilDate(t): return t


# ---------- windows and panels
def _color(c):
    if c is None: return None
    if isinstance(c, str):
        from matplotlib.colors import to_hex
        try: return to_hex(c.lower())
        except ValueError: return c if c.startswith("#") else "#ffffff"
    c = [float(x) for x in c][:3]; c = [x / 255 for x in c] if max(c) > 1 else c; return "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in c)


def _station(s):
    from .nexrad import SITES
    from .obs import BALLOONS
    s = s.upper()
    for t in (SITES, BALLOONS):
        for k in (s, "K" + s):
            if k in t: return t[k]["lat"], t[k]["lon"]
    d = W.stations(); r = d[d.id.isin([s, "K" + s])]
    if len(r): return float(r.lat.iloc[0]), float(r.lon.iloc[0])
    raise ValueError(f"No station called {s}")


class _Quiet:
    """Old settings with nothing to act on here are skipped with a note, so a script can go on."""
    _about = "this"
    def __getattr__(self, n):
        if n.startswith("_"): raise AttributeError(n)
        def skip(*a, **k): _note(f"skipped {self._about}.{n}(), which has no counterpart here"); return None
        return skip


class _Layer(_Quiet):
    _about = "layer"
    def __init__(self, display, data, layers): self._d, self._data, self._l, self._label, self._legend, self._scale, self._more = display, data, layers, None, None, None, {}
    def _each(self, k, v):
        for l in self._l: setattr(l, k, v)
    @property
    def _first(self): return self._l[0] if self._l else None
    def setEnhancement(self, name=None, range=None, transparency=None):
        if name is not None: self.setEnhancementTable(name)
        if range is not None: self.setDataRange(*range)
        if transparency is not None: self._each("opacity", 1 - transparency / 100)
    def setEnhancementTable(self, ctName, transparency=None):
        n = ctName.split(">")[-1]; keep = self._first.range if self._first else None; match = n if n in S.TABLES else next((k for k in S.TABLES if k.lower() == n.lower()), n); self._each("cmap", match)
        if keep: self._each("range", keep)
        if transparency is not None: self._each("opacity", 1 - transparency / 100)
    def getEnhancementTable(self): return self._first.cmap
    def setDataRange(self, minRange, maxRange): self._each("range", (minRange, maxRange) if maxRange > minRange else (maxRange, minRange))
    def setLayerVisible(self, visible=True, *a, **k): self._each("visible", bool(k.get("status", visible)))
    def getLayerVisible(self): return bool(self._first and self._first.visible)
    def setLayerLabel(self, label=None, visible=True, font=None, style=None, size=None, color=None):
        if label is not None: self._label = label
        self._more.update({k: v for k, v in (("label_on", visible), ("label_size", size), ("label_color", _color(color))) if v is not None})
        if label and self._l: self._l[0].name = self._text(label)[:90]
    def getLayerLabel(self): return self._label
    def setLayerLabelVisible(self, status): self._more["label_on"] = bool(status)
    def setLayerLabelColor(self, color): self._more["label_color"] = _color(color)
    def setLayerLabelFont(self, fontName=None, style=None, size=None): self._more["label_size"] = size
    def _text(self, s):
        d = self._data[-1] if isinstance(self._data, list) else self._data; t = getattr(d, "time", None); w = DateTime(t) if t else None; i = getattr(d, "info", {}); k = {"timestamp": str(w or ""), "shortname": getattr(d, "name", ""), "longname": i.get("description") or getattr(d, "name", ""), "displayname": self._more.get("kind", "Layer"), "displayunit": getattr(d, "unit", None) or "", "level": f"{i.get('level') or ''}", "datasourcename": i.get("dataset") or i.get("dataSourceName", "")}
        s = re.sub(r"%time:([^%]+)%", lambda m: _java_time(m[1], w.when) if w else "", s); return re.sub(r"%(\w+)%", lambda m: str(k.get(m[1].lower(), m[0])), s)
    def setColorScale(self, visible=True, placement=None, font=None, style=None, size=None, color=None, showUnit=None): self._scale = dict(visible=visible, placement=placement or "Top", size=size, color=_color(color), unit=bool(showUnit))
    def setColorScaleVisible(self, status): self._scale = {**(self._scale or dict(placement="Top", size=None, color=None, unit=False)), "visible": bool(status)}
    def setColorScalePlacement(self, pos): self._scale = {**(self._scale or dict(visible=True, size=None, color=None, unit=False)), "placement": pos}
    def setLegendLabel(self, text): self._legend = text
    def getLegendLabel(self): return self._legend
    def setExtraLegendLabel(self, text): pass
    def getData(self): return self._data
    def getDataAtLocation(self, lat, lon): return [f.at(lat, lon) for f in (self._data if isinstance(self._data, list) else [self._data]) if isinstance(f, Field)]
    def getFrameCount(self): return len(self._data) if isinstance(self._data, list) else 1
    def getDisplayUnit(self): return getattr(self._data, "unit", None)
    def setDisplayUnit(self, unitname):
        fs = self._data if isinstance(self._data, list) else [self._data]; new = [_wrap(f.to(unitname), f) for f in fs]; old = self._first; r = old.range; r = [float(_convert(x, fs[0].unit, unitname)) for x in r] if r else None
        l = W.show(new, cmap=old.cmap, range=r, name=old.name); self._d._p.layers.remove(l); self._d._p.layers[self._d._p.layers.index(old)] = l; self._l[0] = l; self._data = new if isinstance(self._data, list) else new[0]; S._publish()
    def updateGamma(self, g): self._each("gamma", 1 / g if g else 1)
    setGamma = updateGamma
    def setRanges(self, *r): pass
    def doRemove(self):
        for l in self._l: l.remove()
        if self in self._d._layers: self._d._layers.remove(self)
    def setUseAltitudeForVerticalPosition(self, *a): pass
    def setVerticalPosition(self, *a): pass
    def __repr__(self): return f"<Layer {self._first.name if self._l else 'empty'}>"


class _MapLayer(_Quiet):
    _about = "mapLayer"
    def __init__(self, d): self._d = d
    def setLayerVisible(self, visible=True, *a, **k): self._d._maps = bool(k.get("status", visible))
    def setVerticalPosition(self, *a): pass
    def setLayerLabelVisible(self, *a): pass


class _Annotation(_Quiet):
    _about = "annotation"
    def __init__(self, text, layer, **k): self._t, self._l, self._k = text, layer, k
    def getText(self): return self._t
    def getCoordinates(self): return self._k.get("lat"), self._k.get("lon")


TYPES = ["Image Display", "Image Sequence Display", "RGB Composite", "Color-Shaded Plan View", "Color-Filled Contour Plan View", "Contour Plan View", "Wind Barb Plan View", "Vector Plan View", "Streamline Plan View", "Isosurface", "Volume Rendering", "Point Data Plot", "3 Color RGB Image", "Imagery", "Value Plots", "Radar Sweep View in 2D"]
def allLayerTypes(): return list(TYPES)


class _Display(_Quiet):
    """One panel of a window."""
    _about = "panel"
    def __init__(self, panel=None, width=600, height=400): self._p = panel if panel is not None else S.new_map(); self._size, self._layers, self._notes, self._maps, self._view, self._scale, self._back, self._logo = (int(width), int(height)), [], [], True, None, 1.0, "#000000", None
    def _use(self): S.S["active"] = self._p if self._p in S.panels else S.S["active"]
    def createLayer(self, layerType, data, shortname=None):
        """Shows data in this panel."""
        t = layerType.strip().lower(); m = next((x for x in TYPES if x.lower() == t), None)
        if m is None: raise ValueError(f"You did not provide a valid layer type. Valid types include: {', '.join(TYPES)}")
        self._use(); many = isinstance(data, (list, tuple)); data = list(data) if many else data; d = data[-1] if many else data; kind = m
        if not many and isinstance(d, RGB) or many and isinstance(d, RGB): p = [x.parts for x in data] if many else [d.parts]; l = [W.rgb(*([q[i] for q in p] if many else p[0][i] for i in range(3)), ranges=d.ranges, name="RGB Composite")]
        elif "isosurface" in t: v = d; l = [W.isosurface(data, (v.min() + v.max()) / 2, color_by=data, cmap=None)]
        elif "volume" in t: l = [W.volume_render(data)]
        elif isinstance(d, _Flow): l = [W.wind(d.u, d.v, style="flow" if "stream" in t else "barbs", name="Wind")]
        elif "wind" in t or "vector" in t or "streamline" in t: raise ValueError(f"{m} needs makeVector(u, v)")
        elif hasattr(d, "columns"): l = [W.show_stations(d)]
        elif isinstance(d, Volume): l = [W.show(Field(d.values[0], d.lat, d.lon, d.name, d.unit, d.time))]
        elif t == "contour plan view": l = [W.contour(d)]
        else: l = [W.show(data if many else d)]
        x = _Layer(self, data, l); x._more["kind"] = kind; self._layers.append(x); self._frame(); return x
    def createLayerWithShortname(self, layerType, data, shortname): return self.createLayer(layerType, data)
    def getLayers(self): return [_MapLayer(self), *self._layers]
    def getLayer(self, i): return self.getLayers()[i]
    def getMapLayer(self): return _MapLayer(self)
    def setMapLayerVisibility(self, visible=None, **k): self._maps = bool(k.get("status", visible))
    def setMapVisibilityByDescription(self, *a, **k): pass
    def setWireframe(self, *a): pass
    def setProjection(self, projection):
        """A named projection, or the area some data covers."""
        if isinstance(projection, str):
            n = projection.strip(); k = next((x for x in PROJECTIONS if x.lower() == n.lower()), None) or next((x for x in PROJECTIONS if x.split(">")[-1].lower() == n.split(">")[-1].lower()), None)
            if k is None: raise ValueError(f"No projection called {projection!r}. Some names: {', '.join(list(PROJECTIONS)[:8])}. See projectionNames()")
            self._view = list(PROJECTIONS[k])
        else: self.setProjectionFromData(projection); return
        self._scale = 1.0; self._frame()
    def setProjectionFromData(self, data=None):
        d = data if data is not None else self._layers[-1]._data; d = d[-1] if isinstance(d, list) else d; d = getattr(d, "_data", d); d = d.parts[0] if isinstance(d, RGB) else d; from .render import view
        self._view = list(view(d)); self._scale = 1.0; self._frame()
    resetProjection = setProjectionFromData
    def _area(self):
        """South, north, west and east of what this panel shows."""
        from .render import frame_area, view
        v = self._view
        if v is None:
            f = next((x for l in self._layers for x in [l._data[-1] if isinstance(l._data, list) else l._data]), None); f = f.parts[0] if isinstance(f, RGB) else f.u if isinstance(f, _Flow) else f; v = list(view(f)) if isinstance(f, Field) else list(frame_area(self._p, *self._size)) if any(l._s.get("box") for l in self._p.layers) else list(PROJECTIONS["US>CONUS"])
        s, n, w, e = v; k = math.cos(math.radians(max(-80, min(80, (s + n) / 2)))); hw, hh = (e - w) / 2 * k, (n - s) / 2; a = self._size[0] / self._size[1]; hw, hh = (max(hw, hh * a), max(hw, hh * a) / a); hw, hh = hw / self._scale, hh / self._scale; y, x = self._mid if getattr(self, "_mid", None) else ((s + n) / 2, (w + e) / 2)
        hh = min(hh, 88); return max(-89.0, y - hh), min(89.0, y + hh), x - min(180, hw / k), x + min(180, hw / k)
    def _frame(self): self._use(); s, n, w, e = self._area(); W.look_box(s, n, w, e)
    def setCenter(self, lat, lon, scale=1.0): self._mid = (float(lat), float((lon + 180) % 360 - 180)); self._scale = self._scale * float(scale) if scale else self._scale; self._frame()
    center = setCenter
    def setCenterAtStation(self, station, type="X", scale=1.0): self.setCenter(*_station(station), scale=scale)
    def getCenter(self, includeScale=False): s, n, w, e = self._area(); return ((s + n) / 2, (w + e) / 2, self._scale) if includeScale else ((s + n) / 2, (w + e) / 2)
    def setScaleFactor(self, scale): self._scale = float(scale); self._frame()
    def getScaleFactor(self): return self._scale
    def annotate(self, text, lat=None, lon=None, line=None, element=None, font=None, color="red", size=None, style=None, alignment=None, bgColor=None, **k):
        t = re.sub(r"<[^>]+>", "", re.sub(r"<(br|p)\s*/?>", "\n", text)).strip()
        if lat is None and line is None: raise ValueError("You must specify either lat/lon or line/element")
        l = None
        if lat is not None: self._use(); l = W.points(lat, lon, text=t, color=_color(color), size=1, name=f"Text: {t[:30]}", _move=False); self._p.layers[-1]._s["classic"] = True
        n = dict(text=t, lat=lat, lon=lon, line=line, element=element, color=_color(color), size=size or 14, bold="BOLD" in str(style).upper(), back=_color(bgColor)); self._notes.append(n); return _Annotation(t, l, lat=lat, lon=lon)
    def annotateAtStation(self, text, station, type="X", **k): lat, lon = _station(station); return self.annotate(text, lat=lat, lon=lon, **k)
    def getSize(self): return self._size
    def setSize(self, width, height): self._size = (int(width), int(height))
    setFullScreenSize = setSize
    def getFullScreenSize(self): return self._size
    def getDimensions(self): return (0, 0, *self._size)
    def getDisplayType(self): return "MAP"
    def setBackgroundColor(self, color=None): self._back = _color(color) or "#000000"
    def setLogoFile(self, image): self._logo = {**(self._logo or {}), "file": image}
    def setLogo(self, image, position="Lower Left", xOffset=0, yOffset=0, visibility=True, scale=1.0): self._logo = dict(file=image, place=position, x=xOffset, y=yOffset, on=visibility, scale=scale)
    def setLogoVisibility(self, v): self._logo = {**(self._logo or {}), "on": bool(v)}
    def setViewpoint(self, *a): pass
    def getVerticalScaleRange(self): return 0.0, 16000.0
    def setVerticalScaleRange(self, *a): pass
    def getDataAtLocation(self, lat, lon): return [l.getDataAtLocation(lat, lon) for l in self._layers]
    def _picture(self, width=None, height=None, index=None, formatting=None, background=None):
        from .render import scene
        w, h = self._size; w, h = (width, int(h * width / w)) if width and width > 0 and not (height and height > 0) else (int(w * height / h), height) if height and height > 0 and not (width and width > 0) else (width, height) if width and width > 0 else (w, h)
        n = max([l.getFrameCount() for l in self._layers] or [1]); i = n - 1 if index is None else min(max(int(index), 0), n - 1); lab = [dict(text=l._text(l._label or (l._data[i] if isinstance(l._data, list) else l._data).name + " %timestamp%"), size=l._more.get("label_size") or 11, color=l._more.get("label_color") or "#ffffff") for l in self._layers if l._more.get("label_on", True) and l.getLayerVisible()]
        sc = next(({**l._scale, "layer": l._first} for l in reversed(self._layers) if l._scale and l._scale.get("visible") and l._first and l._first._s.get("rgb")), None)
        im = scene([x for x in self._p.layers if not x._s.get("classic")], self._area(), w, h, i, labels=lab, notes=self._notes, outlines=self._maps, scale=sc, background=background or self._back)
        if self._logo and self._logo.get("on", True) and self._logo.get("file"): im = ImageOverlay(image=self._logo["file"], place={"lower left": "LL", "lower right": "LR", "upper left": "UL", "upper right": "UR"}.get(str(self._logo.get("place", "")).lower(), "LL") + f",{self._logo.get('x', 0)},{self._logo.get('y', 0)}")._do(im, self)
        for f in ([] if formatting is None else formatting if isinstance(formatting, (list, tuple)) else [formatting]): im = f._do(im, self) if hasattr(f, "_do") else im
        return im
    def captureImage(self, filename, quality=1.0, formatting=None, ignoreLogo=False, height=-1, width=-1, index=None, bgtransparent=False, createDirectories=False, verbose=True, **k):
        """Saves this panel as a picture: png, jpg, gif, tif or bmp. A .kmz holds the top layer for Google Earth."""
        p = Path(str(filename)).expanduser()
        if createDirectories: p.parent.mkdir(parents=True, exist_ok=True)
        if not p.parent.is_dir(): raise ValueError(f"Directory '{p.parent}' does not exist")
        e = p.suffix.lower()
        if e in (".kmz", ".kml"): self._layers[-1]._first.save(p.with_suffix(".kmz")); return str(p.with_suffix(".kmz"))
        if e not in (".png", ".jpg", ".jpeg", ".gif", ".tif", ".tiff", ".bmp"): raise ValueError(f"Pictures can be saved as png, jpg, gif, tif, bmp or kmz, not {e or 'a name without an ending'}")
        im = self._picture(width, height, None if index in (None, 0) and not any(l.getFrameCount() > 1 for l in self._layers) else index or 0, formatting); im.convert("RGB").save(p, **({"quality": int(quality * 95)} if e in (".jpg", ".jpeg") else {}))
        if verbose: print(f"Saved {p}")
        return str(p)
    def close(self): self._p.close()
    def __repr__(self): return f"<Panel with {len(self._layers)} layers>"


class buildWindow(list):
    """A window of panels: buildWindow(rows=1, cols=2)[0].createLayer(...)"""
    def __init__(self, width=600, height=400, rows=1, cols=1, widgets=True, panelTypes=None): super().__init__(_Display(width=max(50, int(width) // int(cols)), height=max(50, int(height) // int(rows))) for _ in range(int(rows) * int(cols))); _windows.append(self)
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
    def close(self):
        for p in self: p.close()
        if self in _windows: _windows.remove(self)
    def getCurrentTab(self): return self
    def getTabs(self): return [self]
    def getTabCount(self): return 1
    def getTabAtIndex(self, i): return self
    def getDisplays(self): return list(self)
    def getSize(self): return self[0].getSize()
    def createTab(self, *a): return buildWindow()
    def setName(self, n): pass
    def __eq__(self, o): return self is o
    __hash__ = object.__hash__


_windows = []


def _wrapped(p): return next((d for w in _windows for d in w if d._p is p), None)
def activeDisplay():
    p = S.S["active"]; d = _wrapped(p) if p is not None and p in S.panels else None
    if d is None:
        d = _Display(p if p is not None and p in S.panels else None); w = buildWindow.__new__(buildWindow); list.__init__(w, [d]); _windows.append(w)
    return d
def allDisplays(): return [d for w in _windows for d in w if d._p in S.panels]
def firstDisplay(): l = allDisplays(); return l[0] if l else activeDisplay()
def allWindows(): return list(_windows)
def firstWindow(): activeDisplay(); return _windows[0]
def findWindow(display): return next((w for w in _windows if any(d is display for d in w)), None)
def removeAllLayers():
    for d in allDisplays():
        for l in list(d._layers): l.doRemove()
def removeAllData(): _grids.clear()
def boomstick(): W.clear(); _windows.clear(); _grids.clear()
def openBundle(bundle, label="", clear=1, height=-1, width=-1, dataDictionary=None, mode=None, **k):
    """Opens a bundle."""
    from .bundle import open_bundle
    if str(mode or "REPLACE").upper() == "REPLACE" and clear: boomstick()
    n = len(S.panels); open_bundle(bundle, data=dataDictionary); ds = []
    for p in S.panels[n:]:
        d = _Display(p, *(x if x > 0 else y for x, y in ((width, 600), (height, 400)))); d._layers = [_Layer(d, l.fields if l.fields and len(l.fields) > 1 else l.field, [l]) for l in p.layers if l.field is not None]
        if p.view and p.view.get("box"): b = p.view["box"]; d._view = [b[2], b[3], b[0], b[1]]
        ds.append(d)
    w = buildWindow.__new__(buildWindow); list.__init__(w, ds); _windows.append(w); return w


def writeImageAtIndex(fname, idx, params="", quality=1.0): return activeDisplay().captureImage(fname, quality=quality, index=idx)
def writeImage(fname, params="", quality=1.0): return activeDisplay().captureImage(fname, quality=quality)
def writeMovie(file, globalPalette=True, params="", createDirectories=False, rate=.4, **k):
    """Saves the active panel's loop as an animated gif."""
    p = Path(str(file)).expanduser(); d = activeDisplay(); n = max([l.getFrameCount() for l in d._layers] or [1])
    if createDirectories: p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() != ".gif": _note(f"movies are saved as animated gif, so {p.name} becomes {p.with_suffix('.gif').name}"); p = p.with_suffix(".gif")
    f = [d._picture(index=i).convert("RGB") for i in range(n)]; f[0].save(p, save_all=True, append_images=f[1:], duration=int(rate * 1000), loop=0); print(f"Saved {p}"); return str(p)


# ---------- picture formatting
def _where(im, box, place, anchor=None):
    q = [x.strip() for x in str(place or "LL").split(",")]; W_, H_ = im.size; w, h = box; k = q[0].upper(); a = (anchor or k).upper(); dx, dy = (int(float(q[i])) if len(q) > i and q[i] else 0 for i in (1, 2)); x = {"L": 0, "M": W_ / 2, "R": W_}[k[1:2] or "L"]; y = {"U": 0, "M": H_ / 2, "L": H_}[k[0]]
    return int(x + dx - {"L": 0, "M": w / 2, "R": w}[a[1:2] or "L"]), int(y + dy - {"U": 0, "M": h / 2, "L": h}[a[0]])
def _font(size, bold=False):
    from matplotlib import font_manager as fm
    from PIL import ImageFont
    return ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")), int(size))
class _Format:
    def __init__(self, *a, **k): self.a, self.k = a, k
class ImageOverlay(_Format):
    def _do(self, im, d):
        from PIL import Image
        f = self.k.get("image") or (self.a[0] if self.a else None)
        if not f: return im
        o = Image.open(Path(f).expanduser()).convert("RGBA"); t = float(self.k.get("transparency") or 0); o.putalpha(o.getchannel("A").point(lambda x: int(x * (1 - t)))); im = im.convert("RGBA"); im.alpha_composite(o, tuple(max(0, v) for v in _where(im, o.size, self.k.get("place", "LL"), self.k.get("anchor")))); return im
class TextOverlay(_Format):
    def _do(self, im, d):
        from PIL import ImageDraw
        t = str(self.k.get("text") or (self.a[0] if self.a else "")); f = _font(self.k.get("fontSize") or 14); g = ImageDraw.Draw(im); b = g.textbbox((0, 0), t, font=f); g.text(_where(im, (b[2], b[3]), self.k.get("place", "UL"), self.k.get("anchor")), t, fill=_color(self.k.get("color") or "red"), font=f); return im
class Colorbar(_Format):
    def _do(self, im, d):
        from PIL import Image, ImageDraw
        l = next((x for x in d._layers if self.k.get("display") in (None, x) and x._first and x._first._s.get("rgb")), None)
        if l is None: return im
        w, h = int(self.k.get("width") or im.width * .6), int(self.k.get("height") or 14); lut = np.frombuffer(__import__("base64").b64decode(l._first._s["rgb"]), "u1").reshape(1, 256, 3); up = h > w; c = Image.fromarray(lut.copy()).resize((h, w) if up else (w, h)); c = c.rotate(90, expand=True) if up else c; x, y = _where(im, (w, h), self.k.get("place", "LM,0,-30"), self.k.get("anchor")); im = im.convert("RGB"); im.paste(c, (x, y)); g = ImageDraw.Draw(im); lo, hi = l._first.range; v = self.k.get("values"); n = self.k.get("tickMarks"); s = self.k.get("interval"); v = [float(q) for q in (str(v).split(",") if isinstance(v, str) else v)] if v else np.linspace(lo, hi, int(n)).tolist() if n else np.arange(math.ceil(lo / float(s)) * float(s), hi + 1e-9, float(s)).tolist() if s else []; f = _font(self.k.get("fontSize") or 10); u = self.k.get("suffix") or (l._first.field.unit if str(self.k.get("showUnit")).lower() == "true" and l._first.field is not None else "") or ""
        for i, q in enumerate(v): t = f"{q:g}" + (f" {u}" if u and (i == len(v) - 1 or self.k.get("suffixFrequency") == "all") else ""); b = g.textbbox((0, 0), t, font=f); r = (q - lo) / (hi - lo); g.text((x + w + 4, y + h * (1 - r) - b[3] / 2) if up else (x + w * r - b[2] / 2, y + h + 2), t, fill=_color(self.k.get("color") or "black"), font=f)
        return im
class Matte(_Format):
    def _do(self, im, d):
        from PIL import Image
        t, b, l, r = (int(self.k.get(x) or 0) for x in ("top", "bottom", "left", "right")); o = Image.new("RGB", (im.width + l + r, im.height + t + b), _color(self.k.get("background") or "white")); o.paste(im.convert("RGB"), (l, t)); return o
class Resize(_Format):
    def _do(self, im, d):
        w, h = self.k.get("width"), self.k.get("height"); p = lambda v, f: int(float(str(v).rstrip("%")) / 100 * f) if str(v).endswith("%") else int(v); w = p(w, im.width) if w else None; h = p(h, im.height) if h else None; return im.resize((w or int(im.width * h / im.height), h or int(im.height * w / im.width))) if w or h else im
class Clip(_Format):
    def _do(self, im, d): h, v = int(self.k.get("hSpace") or self.k.get("space") or 0), int(self.k.get("vSpace") or self.k.get("space") or 0); t, l, b, r = (int(self.k.get(x) or 0) for x in ("top", "left", "bottom", "right")); return im.crop((max(l, v), max(t, h), im.width - max(r, v), im.height - max(b, h)))
class TransparentBackground(_Format):
    def _do(self, im, d): return im
class NorthLatitude: pass


# ---------- the rest
def getColorTable(name="default"): n = name.split(">")[-1]; return next((k for k in S.TABLES if k.lower() == n.lower()), n)
def colorTableNames(): return list(S.TABLES)
allColorTables = colorTableNames
def projectionNames(): return list(PROJECTIONS)
allProjections = projectionNames
def getProjection(name=""): return name


def importEnhancement(filename, name=None, category=None, overwrite=False):
    """Adds a color table from a file: McIDAS-V .xml, GEMPAK .tbl, plain rows of RGB, or McIDAS-X .et."""
    p = Path(filename).expanduser(); n = name or p.stem
    if p.suffix.lower() == ".xml":
        from .bundle import table_colors
        from .javaxml import parse
        o = parse(p.read_bytes()); o = o[0] if isinstance(o, list) else o; c = table_colors(o); n = name or o.get("Name") or n
        if c is None: raise ValueError(f"{p.name} does not hold a color table")
    elif p.suffix.lower() == ".et": b = np.frombuffer(p.read_bytes(), ">i4"); c = np.stack([b[1 + i * 256:1 + (i + 1) * 256] for i in range(3)], 1) if len(b) >= 769 else None
    else: r = [[float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", l.split("!")[0])] for l in p.read_text(errors="replace").splitlines()]; c = np.array([q[-3:] for q in r if len(q) >= 3])
    if c is None or len(c) < 2: raise ValueError(f"{p.name} does not hold a color table")
    if not overwrite:
        k, i = n, 0
        while n in S.TABLES: i += 1; n = f"{k}_{i}"
    return W.color_table(n, np.asarray(c, float))


def expandpath(p): return os.path.expanduser(os.path.expandvars(str(p)))
def see(obj=None, pattern=None): l = [x for x in (dir(obj) if obj is not None else __all__) if not x.startswith("_") and (not pattern or re.search(pattern.strip(".").replace("*", ".*"), x))]; print("\n".join(l)); return l
def getLogLevel(*a): return logging.getLevelName(logging.getLogger().getEffectiveLevel())
def setLogLevel(level, **k): logging.getLogger().setLevel({"TRACE": 5, "OFF": 60}.get(level.upper(), level.upper()))
def makeLogger(name): return logging.getLogger(name)
def collectGarbage(): import gc; gc.collect()
collect_garbage = collectGarbage
def pause(): pass
def enableAddeDebug(): pass
disableAddeDebug = enableAddeDebug
def isAddeDebugEnabled(defaultValue=False): return False
def setViewSize(width, height): activeDisplay().setSize(width, height)
def performAction(action): _note(f"skipped performAction({action!r}), which has no counterpart here")
def setJythonShellMaxHistoryLength(n): pass
def getJythonShellMaxHistoryLength(): return 100


# ---------- the formulas that come with McIDAS-V (ABI, MSG, AHI, MODIS ...), read from the user's own copy
_formulas = None


def _find_formula(name):
    """A formula such as ABIAirmassRGB, from the McIDAS-V build on this computer."""
    global _formulas
    if _formulas is None:
        _formulas = {}; jar = next(iter(sorted(DIST.glob("mcidasv-*.jar"))), None)
        if jar:
            import zipfile
            with zipfile.ZipFile(jar) as z:
                for f in ("ABIFunctions", "MSGFunctions", "AHIFunctions", "MODISFunctions", "AVHRRFunctions"):
                    try: t = z.read(f"edu/wisc/ssec/mcidasv/resources/python/{f}.py").decode("utf-8", "replace")
                    except KeyError: continue
                    for n in re.findall(r"^def (\w+)\(", t, re.M): _formulas[n] = t
    src = _formulas.get(name)
    if src is None: return None
    from .py2 import to_python3
    ns = _Names(); exec(compile(to_python3(src), f"<{name}>", "exec"), ns); return ns.get(name)


class _Names(dict):
    """The names a script can use: its own, then the old functions, then Weather Studio's, then McIDAS-V's formulas."""
    def __init__(self): super().__init__(__name__="__main__", __builtins__=__builtins__)
    def __missing__(self, k):
        if k in __all__: return globals()[k]
        if k in W.__all__: return getattr(W, k)
        if k == "np": return np
        b = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
        if k in b: return b[k]
        f = _find_formula(k)
        if f is not None: self[k] = f; return f
        raise NameError(f"name {k!r} is not defined")


class _Java(types.ModuleType):
    """A stand-in for Java packages. The few classes scripts commonly import work; others say plainly that they do not."""
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        raise ImportError(f"This script uses the Java class {self.__name__}.{n} directly. Weather Studio runs ordinary Python, so that line needs rewriting")


def _java_modules():
    sun = types.SimpleNamespace(getCosSolarZenith=lambda la, lo, t, out: out.setSamples(_sun_list(la, lo, t)), getSolarZenith=lambda la, lo, t, out: out.setSamples(np.degrees(np.arccos(np.clip(_sun_list(la, lo, t), -1, 1)))))
    def _sun_list(la, lo, t):
        from .sky import sun_height
        return sun_height(np.asarray(la), np.asarray(lo), getattr(t, "when", t))
    known = {"java.lang": dict(System=types.SimpleNamespace(currentTimeMillis=lambda: int(_time.time() * 1000), getProperty=lambda k, d=None: {"user.home": str(Path.home()), "user.name": os.environ.get("USER", "")}.get(k, d), gc=collectGarbage, exit=lambda c=0: sys.exit(c)), Math=math, Exception=Exception, Runtime=None), "java.util": dict(Date=DateTime, ArrayList=list, HashMap=dict), "java.awt": dict(Color=lambda *a: list(a)), "java.io": dict(File=Path), "visad": dict(DateTime=DateTime, FlatField=Data, FunctionType=type(None)), "edu.wisc.ssec.mcidasv.util": dict(SunRelativePosition=sun, SystemState=types.SimpleNamespace(queryOpSysProps=lambda: {"os.name": sys.platform}))}
    out = {}
    for n, v in known.items():
        parts = n.split(".")
        for i in range(1, len(parts) + 1): out.setdefault(".".join(parts[:i]), _Java(".".join(parts[:i]))).__path__ = []
        out[n].__dict__.update(v)
    for n, m in out.items():
        if "." in n: setattr(out[n.rpartition(".")[0]], n.rpartition(".")[2], m)
    return out


class _Finder:
    """Makes other Java packages fail with a message that helps."""
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split(".")[0] in ("java", "javax", "edu", "ucar", "visad"): raise ImportError(f"This script uses the Java package {name} directly. Weather Studio runs ordinary Python, so that line needs rewriting")
        return None


def convert_script(path, save=None):
    """An old McIDAS-V script as Python 3 text. save writes it to a file as well."""
    p = Path(path).expanduser(); t = _top(p, _read(p)); out = "from weather.classic import *\n\n" + t
    if save: q = Path(save).expanduser(); q.write_text(out)
    return out


def _read(p):
    b = p.read_bytes()
    for e in ("utf-8", "cp1252"):
        try: return b.decode(e)
        except UnicodeDecodeError: pass
    return b.decode("latin-1")
def _top(p, s):
    from .py2 import to_python3
    return to_python3(s, p.name)


def run_script(path, **names):
    """Runs an old McIDAS-V script as it is. Extra names, such as imageDir='/tmp', are set before it starts. Returns the names it made."""
    p = Path(path).expanduser(); code = compile(_top(p, _read(p)), str(p), "exec"); ns = _Names(); ns.update(names, __file__=str(p)); mods = _java_modules(); had = {k: sys.modules.get(k) for k in mods}; sys.modules.update(mods); sys.meta_path.append(_Finder); sys.path.insert(0, str(p.resolve().parent)); _told.clear()
    try: exec(code, ns)
    finally:
        sys.path.remove(str(p.resolve().parent)); sys.meta_path.remove(_Finder)
        for k, v in had.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    return {k: v for k, v in ns.items() if not k.startswith("__")}


__all__ = [k for k, v in list(globals().items()) if not k.startswith("_") and k not in ("dt", "json", "logging", "math", "os", "re", "sys", "types", "warnings", "Path", "np", "W", "S", "Grid", "adde", "adde_images", "DIST", "ROOT", "EngineError", "Field", "Volume", "annotations")]
