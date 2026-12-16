"""Himawari over Asia and Australia, and Meteosat over Europe and Africa, read from the files their operators publish."""
import bz2, datetime as dt, re, secrets, struct, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .engine import RUN
from .field import Field, _Nav
from .nexrad import _when

UTC = dt.timezone.utc
AHI = {1: (0.47, "Blue"), 2: (0.51, "Green"), 3: (0.64, "Red"), 4: (0.86, "Vegetation"), 5: (1.6, "Snow and ice"), 6: (2.3, "Particles"), 7: (3.9, "Fire and fog"), 8: (6.2, "High water vapor"), 9: (6.9, "Mid water vapor"), 10: (7.3, "Low water vapor"), 11: (8.6, "Cloud phase"), 12: (9.6, "Ozone"), 13: (10.4, "Clean infrared"), 14: (11.2, "Infrared"), 15: (12.4, "Dirty infrared"), 16: (13.3, "CO2")}
H, C, K = 6.62607015e-34, 299792458.0, 1.380649e-23


def _geos(x, y, height, lon, a, b, sweep):
    """Latitude and longitude of viewing angles (radians) from a satellite fixed over the equator."""
    from pyproj import Proj
    lo, la = Proj(proj="geos", h=height, lon_0=lon, a=a, b=b, sweep=sweep)(*np.meshgrid(x * height, y * height), inverse=True); return la, lo


# ---------- Himawari
def _hsd(data, name=""):
    """One segment of a Himawari Standard Data file: header facts and raw counts."""
    if data[:3] == b"BZh": data = bz2.decompress(data)
    if len(data) < 1000 or data[0] != 1 or data[5] not in (0, 1): raise ValueError(f"{name or 'This'} is not a Himawari file")
    e = "<" if data[5] == 0 else ">"; n = struct.unpack_from(e + "H", data, 3)[0]; at, blocks = 0, {}
    for _ in range(n):
        k = data[at]; size = struct.unpack_from(e + ("I" if k == 10 else "H"), data, at + 1)[0]
        if size < 3: raise ValueError(f"{name or 'This Himawari file'} is damaged")
        blocks[k] = at; at += size
    g = lambda b, off, f: struct.unpack_from(e + f, data, blocks[b] + off); bits, nx, ny, packed = g(2, 3, "HHHB")
    if packed: raise ValueError("Compressed Himawari segments are not supported. Use the files from NOAA's archive")
    lon, cfac, lfac, coff, loff, far, eq, pol = g(3, 3, "dIIffddd"); band, wave, valid, bad, out, gain, const = g(5, 3, "HdHHHdd"); tot, seq, first = g(7, 3, "BBH"); mjd = g(1, 46, "d")[0]
    if len(data) < at + nx * ny * 2: raise ValueError(f"{name or 'This Himawari file'} is not complete")
    return {"satellite": data[6:22].split(b"\0")[0].decode("ascii", "ignore"), "area": data[38:42].decode("ascii", "ignore"), "time": dt.datetime(1858, 11, 17, tzinfo=UTC) + dt.timedelta(days=mjd), "band": band, "wave": wave * 1e-6, "bad": bad, "out": out, "gain": gain, "const": const, "fix": g(5, 35, "ddd") if band > 6 else g(5, 35, "d"), "lon": lon, "cfac": cfac, "lfac": lfac, "coff": coff, "loff": loff, "height": (far - eq) * 1000, "a": eq * 1000, "b": pol * 1000, "first": first, "segment": seq, "of": tot, "counts": np.frombuffer(data, e + "u2", nx * ny, at).reshape(ny, nx)}


def _ahi(parts, k=1):
    """Segments of one band as a Field: brightness temperature in K, or reflectance in percent."""
    parts = sorted(parts, key=lambda p: p["first"]); p = parts[0]
    if len({(q["band"], q["time"].replace(second=0, microsecond=0).strftime("%Y%m%d%H") , q["counts"].shape[1], q["area"][0]) for q in parts}) > 1: raise ValueError("These Himawari files are from different bands, areas or times. Open one set at a time")
    nx = p["counts"].shape[1]; top = p["first"]; bottom = max(q["first"] + q["counts"].shape[0] for q in parts); c = np.full((bottom - top, nx), p["out"], p["counts"].dtype.newbyteorder("="))
    for q in parts: c[q["first"] - top:q["first"] - top + q["counts"].shape[0]] = q["counts"]
    c = c[k // 2::k, k // 2::k]; r = c * p["gain"] + p["const"]; r = np.where((c == p["bad"]) | (c == p["out"]), np.nan, r)
    if p["band"] > 6:
        with np.errstate(all="ignore"): t = H * C / (K * p["wave"] * np.log(2 * H * C ** 2 / (p["wave"] ** 5 * r * 1e6) + 1)); v = p["fix"][0] + p["fix"][1] * t + p["fix"][2] * t * t; v[r <= 0] = np.nan
    else: v = np.maximum(r * p["fix"][0], 0) * 100
    s = np.radians(65536.0); x = (np.arange(nx)[k // 2::k] + 1 - p["coff"]) * s / p["cfac"]; y = -(np.arange(top, bottom)[k // 2::k] - p["loff"]) * s / p["lfac"]; um, use = AHI[p["band"]]
    X, Y = np.cos(x)[None], np.cos(y)[:, None]; far = p["height"] + p["a"]; v[(far * X * Y) ** 2 < (Y ** 2 + (p["a"] / p["b"]) ** 2 * (1 - Y ** 2)) * (far ** 2 - p["a"] ** 2)] = np.nan         # past the edge of the Earth there is only space
    return Field(v, name=f"{p['satellite'].replace('Himawari', 'Himawari-').replace('--', '-')} {um:g} µm {use}", unit="K" if p["band"] > 6 else "%", time=p["time"].strftime("%Y-%m-%dT%H:%M:%SZ"), nav=_Nav(load=lambda: _geos(x, y, p["height"], p["lon"], p["a"], p["b"], "y")))


def read_himawari(paths):
    """Himawari Standard Data files (HS_H08..., HS_H09...), .bz2 or not. Segments of one band are joined. Several bands come back as a Collection."""
    from .data import Collection
    paths = [Path(p) for p in paths]
    with ThreadPoolExecutor(6) as ex: parts = list(ex.map(lambda p: _hsd(p.read_bytes(), p.name), paths))
    sets = {}
    for p in parts: sets.setdefault(p["band"], []).append(p)
    if len(sets) == 1: return _ahi(parts)
    return Collection("Himawari", {f"B{b:02d}": (lambda q=q: _ahi(q)) for b, q in sorted(sets.items())})


def himawari(band, time=None, detail="standard", frames=1, step=10, south=-90, north=90):
    """A Himawari full-disk image for a band (1-16), from NOAA's public archive: the latest, or the last one before a UTC time, back to 2020.

    Give south and north to fetch only the strips between two latitudes, which is quicker. With frames > 1 you get a list, step minutes apart.
    """
    from .data import DETAIL
    if band not in AHI: raise ValueError("AHI bands run from 1 to 16")
    if detail not in DETAIL: raise ValueError("detail can be " + ", ".join(DETAIL))
    if not south < north: raise ValueError("south needs to be less than north")
    if frames > 1 or frames < 1:
        if not 1 < frames <= 48 or step % 10: raise ValueError("frames can be 1 to 48, and step is in tens of minutes")
        t = _when(time) if time is not None else _ahi_latest(dt.datetime.now(UTC), band); 
        with ThreadPoolExecutor(2) as ex: return list(ex.map(lambda i: himawari(band, t - dt.timedelta(minutes=step * i), detail, 1, 10, south, north), range(frames - 1, -1, -1)))
    t = _ahi_latest(_when(time) if time is not None else dt.datetime.now(UTC), band); keys = _ahi_keys(t, band)
    # the ten strips run north to south, each a tenth of the disk: scan angle of a latitude on the center line
    def strip(la): la = np.radians(np.clip(la, -81, 81)); r, a = 42164.0, 6378.137; return np.arctan2(a * np.sin(la), r - a * np.cos(la)) / .1518
    # away from the middle of the disk, latitudes bend toward the equator, so take one strip more on that side
    lo, hi = (int(np.clip(np.floor((1 - strip(x)) * 5), 0, 9)) for x in (north, south)); keys = [k for k in keys if lo - (north < 0) <= int(re.search(r"_S(\d\d)10", k)[1]) - 1 <= hi + (south > 0)]; size = 22000 if band == 3 else 11000 if band in (1, 2, 4) else 5500; k = max(1, int(np.ceil(size / DETAIL[detail])))
    with ThreadPoolExecutor(5) as ex: return _ahi(list(ex.map(lambda q: _hsd(_ahi_get(q, t), q), keys)), k)


def _ahi_host(t): return f"https://noaa-himawari{9 if t >= dt.datetime(2022, 12, 13, 5, tzinfo=UTC) else 8}.s3.amazonaws.com/"


def _ahi_keys(t, band):
    x = urllib.request.urlopen(f"{_ahi_host(t)}?list-type=2&prefix=AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H{9 if '9' in _ahi_host(t) else 8:02d}_{t:%Y%m%d_%H%M}_B{band:02d}_", timeout=40).read().decode(); return re.findall(r"<Key>([^<]+\.DAT\.bz2)</Key>", x)


def _ahi_latest(t, band):
    """The last complete scan at or before a time. Scans start every ten minutes, apart from two a day kept for maintenance."""
    s = t.replace(minute=t.minute // 10 * 10, second=0, microsecond=0)
    for i in range(18):
        q = s - dt.timedelta(minutes=10 * i)
        if len(_ahi_keys(q, band)) == 10: return q
    raise ValueError(f"The archive has no Himawari image in the three hours before {t:%Y-%m-%d %H:%M} UTC")


def _ahi_get(key, t):
    d = RUN / "himawari"; d.mkdir(parents=True, exist_ok=True); p = d / key.split("/")[-1]
    if not p.exists():
        b = urllib.request.urlopen(_ahi_host(t) + key, timeout=180).read(); tmp = p.with_suffix(f".{secrets.token_hex(4)}"); tmp.write_bytes(b); tmp.replace(p)
        for old in sorted(d.glob("*.bz2"), key=lambda q: q.stat().st_mtime)[:-240]: old.unlink(missing_ok=True)
    return p.read_bytes()


# ---------- Meteosat
SEVIRI = {1: ("VIS006", 0.6, "Visible"), 2: ("VIS008", 0.8, "Vegetation"), 3: ("IR_016", 1.6, "Snow and ice"), 4: ("IR_039", 3.9, "Fire and fog"), 5: ("WV_062", 6.2, "High water vapor"), 6: ("WV_073", 7.3, "Low water vapor"), 7: ("IR_087", 8.7, "Cloud phase"), 8: ("IR_097", 9.7, "Ozone"), 9: ("IR_108", 10.8, "Clean infrared"), 10: ("IR_120", 12.0, "Dirty infrared"), 11: ("IR_134", 13.4, "CO2"), 12: ("HRV", 0.7, "Sharp visible")}
# EUMETSAT's published constants. Infrared: wavenumber, alpha, beta. Visible: sunlight in the band (mW/m2/sr/cm-1)
MSG = {321: ("Meteosat-8", {4: (2567.33, .9956, 3.41), 5: (1598.103, .9962, 2.218), 6: (1362.081, .9991, .478), 7: (1149.069, .9996, .179), 8: (1034.343, .9999, .06), 9: (930.647, .9983, .625), 10: (839.66, .9988, .397), 11: (752.387, .9981, .578)}, {12: 78.7599, 1: 65.2296, 2: 73.0127, 3: 62.3715}),
       322: ("Meteosat-9", {4: (2568.832, .9954, 3.438), 5: (1600.548, .9963, 2.185), 6: (1360.330, .9991, .47), 7: (1148.620, .9996, .179), 8: (1035.289, .9999, .056), 9: (931.7, .9983, .64), 10: (836.445, .9988, .408), 11: (751.792, .9981, .561)}, {12: 79.0113, 1: 65.2065, 2: 73.1869, 3: 61.9923}),
       323: ("Meteosat-10", {4: (2547.771, .9915, 2.9002), 5: (1595.621, .9960, 2.0337), 6: (1360.337, .9991, .4340), 7: (1148.130, .9996, .1714), 8: (1034.715, .9999, .0527), 9: (929.842, .9983, .6084), 10: (838.659, .9988, .3882), 11: (750.653, .9982, .5390)}, {12: 78.9416, 1: 65.5148, 2: 73.1807, 3: 62.0208}),
       324: ("Meteosat-11", {4: (2555.280, .9916, 2.9438), 5: (1596.080, .9959, 2.0780), 6: (1361.748, .9990, .4929), 7: (1147.433, .9996, .1731), 8: (1034.851, .9998, .0597), 9: (931.122, .9983, .6256), 10: (839.113, .9988, .4002), 11: (748.585, .9981, .5635)}, {12: 79.0035, 1: 65.2656, 2: 73.1869, 3: 61.9084})}
C1, C2 = 1.19104e-5, 1.43877
HRIT = re.compile(r"[HL]-000-MSG(\d)__-MSG\d_*-(\w{9})-(\w{9})-(\d{12})-([C_E]?)_")


def _hrit(b, name=""):
    """The header records of a Meteosat HRIT file, and where its data starts."""
    if len(b) < 16 or b[0] != 0 or struct.unpack_from(">H", b, 1)[0] != 16: raise ValueError(f"{name or 'This'} is not a Meteosat HRIT file")
    total = struct.unpack_from(">I", b, 4)[0]; at, h = 0, {"start": total}
    while at < total:
        k, n = struct.unpack_from(">BH", b, at)
        if n < 3: raise ValueError(f"{name or 'This HRIT file'} is damaged")
        if k == 1: h["bits"], h["nx"], h["ny"], h["packed"] = struct.unpack_from(">BHHB", b, at + 3)
        if k == 2: h["proj"] = b[at + 3:at + 35].decode("ascii", "ignore"); h["cfac"], h["lfac"], h["coff"], h["loff"] = struct.unpack_from(">iiii", b, at + 35)
        if k == 128: h["craft"], h["channel"], h["segment"], h["from"], h["to"] = struct.unpack_from(">HBHHH", b, at + 3)
        at += n
    return h


def _ten(b, nx, ny):
    """Ten-bit numbers, packed four to five bytes."""
    a = np.frombuffer(b, "u1", nx * ny * 10 // 8).reshape(-1, 5).astype("u2"); return np.stack([a[:, 0] << 2 | a[:, 1] >> 6, (a[:, 1] & 63) << 4 | a[:, 2] >> 4, (a[:, 2] & 15) << 6 | a[:, 3] >> 2, (a[:, 3] & 3) << 8 | a[:, 4]], 1).reshape(ny, nx)


def _slopes(b):
    """Calibration for the 12 channels, from the prologue."""
    at = _hrit(b)["start"] + 60134 + 700 + 326058 + 101 + 72; q = np.frombuffer(b, ">f8", 24, at).reshape(12, 2)
    if not ((q[:, 0] > 0) & (q[:, 0] < 1) & (np.abs(q[:, 1]) < 200)).all(): raise ValueError("The calibration in this Meteosat prologue could not be read")
    return q


def read_meteosat(paths):
    """A Meteosat Second Generation scan from its HRIT files: the prologue (-PRO-) and the segments of each channel.

    Give one file or the folder: the rest of the same scan is found beside it. Compressed segments (-C_) need EUMETSAT's own tool first.
    """
    from .data import Collection
    first = Path(paths[0]); folder = first if first.is_dir() else first.parent; names = [(p, HRIT.match(p.name)) for p in folder.iterdir()]; names = [(p, m) for p, m in names if m]
    if not names: raise ValueError(f"There are no Meteosat HRIT files in {folder}")
    m0 = HRIT.match(first.name); when = m0[4] if m0 else max(m[4] for _, m in names); craft = m0[1] if m0 else next(m[1] for _, m in names if m[4] == when); names = [(p, m) for p, m in names if m[4] == when and m[1] == craft]
    pro = next((p for p, m in names if m[3].startswith("PRO")), None)
    if pro is None: raise ValueError("The prologue file (-PRO-) of this Meteosat scan is missing, and it holds the calibration")
    slopes = _slopes(pro.read_bytes()); sets = {}
    for p, m in names:
        if m[2].strip("_") and not m[3].startswith(("PRO", "EPI")): sets.setdefault(m[2].strip("_"), []).append((p, m[5]))
    if not sets: raise ValueError("This folder has no image segments for that time")
    time = dt.datetime.strptime(when, "%Y%m%d%H%M").strftime("%Y-%m-%dT%H:%M:%SZ"); order = [v[0] for v in SEVIRI.values()]
    c = Collection("Meteosat", {n: (lambda n=n: _seviri(sets[n], slopes, time)) for n in sorted(sets, key=lambda n: order.index(n) if n in order else 99)}); c.time = time; return c


def _seviri(files, slopes, time):
    parts = []
    for p, flag in files:
        b = p.read_bytes(); h = _hrit(b, p.name)
        if flag == "C" or h["packed"]: raise ValueError("These Meteosat segments are compressed. Unpack them with EUMETSAT's Public Wavelet Transform Decompression Software, or ask for uncompressed files")
        if h["bits"] != 10 or len(b) < h["start"] + h["nx"] * h["ny"] * 10 // 8: raise ValueError(f"{p.name} is not complete")
        parts.append((h, _ten(b[h["start"]:], h["nx"], h["ny"])))
    parts.sort(key=lambda q: q[0]["segment"]); h = parts[0][0]; ch, nx, ny = h["channel"], h["nx"], h["ny"]; lo = parts[0][0]["segment"]; n = parts[-1][0]["segment"] - lo + 1; c = np.zeros((n * ny, nx), "u2")
    for g, v in parts: c[(g["segment"] - lo) * ny:(g["segment"] - lo + 1) * ny] = v
    name, ir, sun = MSG.get(h["craft"], MSG[324]); slope, off = slopes[ch - 1]; r = np.where(c == 0, np.nan, c * slope + off); _, um, use = SEVIRI[ch]
    if ch in ir:
        nu, al, be = ir[ch]
        with np.errstate(all="ignore"): v = (C2 * nu / np.log(1 + C1 * nu ** 3 / r) - be) / al; v[r <= 0] = np.nan
    else: d = dt.datetime.fromisoformat(time.replace("Z", "+00:00")).timetuple().tm_yday; v = np.maximum(100 * np.pi * r * (1 - .0167 * np.cos(2 * np.pi * (d - 3) / 365.25)) ** 2 / sun[ch], 0)
    s = np.radians(65536.0); x = (np.arange(nx) + 1 - h["coff"]) * s / h["cfac"]; y = -(np.arange((lo - 1) * ny, (lo - 1 + n) * ny) + 1 - parts[0][0]["loff"] + 0) * s / h["lfac"]; lon = float((re.search(r"\(([-+]?[\d.]+)\)", h["proj"]) or [0, 0])[1])
    v, x, y = v[::-1, ::-1], x[::-1], y[::-1]                     # files run from the south-east corner
    return Field(v, name=f"{name} {um:g} µm {use}", unit="K" if ch in ir else "%", time=time, nav=_Nav(load=lambda: _geos(x, y, 35785831.0, lon, 6378169.0, 6356583.8, "y")))
