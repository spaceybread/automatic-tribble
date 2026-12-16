"""Saves fields as netCDF, or as KMZ for Google Earth."""
import base64, io, zipfile
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np


def save(path, fields, rgb=None, range=None, hide=None, name=None):
    p = Path(path).expanduser()
    if p.suffix.lower() == ".nc": _nc(p, fields)
    elif p.suffix.lower() == ".kmz": _kmz(p, fields, rgb, range, hide, name or fields[-1].name)
    else: raise ValueError("The name needs to end in .nc or .kmz")
    return str(p.resolve())


def _nc(p, fields):
    import xarray as xr
    if len({f.shape for f in fields}) > 1: raise ValueError("These frames have different sizes, so save them one at a time")
    f = fields[0]; va = {"long_name": f.name, "coordinates": "lat lon"}
    if f.unit: va["units"] = f.unit
    ll = {"lat": (("y", "x"), f.lat, {"units": "degrees_north", "standard_name": "latitude"}), "lon": (("y", "x"), f.lon, {"units": "degrees_east", "standard_name": "longitude"})}
    if len(fields) == 1: d = xr.Dataset({"data": (("y", "x"), f.values, va)}, ll, {"time": f.time or ""})
    elif all(np.array_equal(g.lat, f.lat, equal_nan=True) and np.array_equal(g.lon, f.lon, equal_nan=True) for g in fields):
        t = [np.datetime64(g.time.rstrip("Z")).astype("datetime64[ns]") if g.time else np.datetime64("NaT", "ns") for g in fields]; d = xr.Dataset({"data": (("time", "y", "x"), np.stack([g.values for g in fields]), va)}, {**ll, "time": t})
    else: raise ValueError("These frames are in different places, so save them one at a time")
    d.attrs.update(Conventions="CF-1.8", source="McIDAS-V Studio")
    for k in ("lat", "lon"): d[k].encoding["_FillValue"] = None if np.isfinite(d[k].values).all() else np.float32(np.nan); d[k].encoding["coordinates"] = None
    del d["data"].attrs["coordinates"]; d.to_netcdf(p, encoding={"data": {"zlib": True, "complevel": 4}})


def _kmz(p, fields, rgb, range, hide, name):
    from PIL import Image
    lut = np.frombuffer(base64.b64decode(rgb), "u1").reshape(256, 3); lo, hi = range; body = []
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for i, f in enumerate(fields):
            ok = np.isfinite(f.lat) & np.isfinite(f.lon)
            if np.ptp(f.lon[ok]) > 358: from .field import Field; f = Field(f.values, f.lat, np.clip(f.lon, -179.999, 179.999), f.name, f.unit, f.time)
            step = max(0.004, float(np.sqrt(np.ptp(f.lat[ok]) * np.ptp(f.lon[ok]) / 4e6))); g = f.regrid(step); v = g.values; seen = np.isfinite(v) & (v >= hide if hide is not None else True)
            im = np.zeros((*v.shape, 4), "u1"); im[..., :3] = lut[np.clip(np.nan_to_num((v - lo) / (hi - lo)) * 256, 0, 255).astype(int)]; im[..., 3] = seen * 255; b = io.BytesIO(); Image.fromarray(im).save(b, "PNG"); z.writestr(f"image{i}.png", b.getvalue()); h = step / 2
            end = fields[i + 1].time if i + 1 < len(fields) else None; when = f"<TimeSpan><begin>{f.time}</begin>{f'<end>{end}</end>' if end else ''}</TimeSpan>" if f.time and len(fields) > 1 else ""
            body.append(f"<GroundOverlay><name>{escape(f.name)} {f.time or ''}</name>{when}<Icon><href>image{i}.png</href></Icon><LatLonBox><north>{min(90, g.lat.max() + h):.5f}</north><south>{max(-90, g.lat.min() - h):.5f}</south><east>{min(180, g.lon.max() + h):.5f}</east><west>{max(-180, g.lon.min() - h):.5f}</west></LatLonBox></GroundOverlay>")
        z.writestr("doc.kml", f'<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{escape(name)}</name>{"".join(body)}</Document></kml>')
