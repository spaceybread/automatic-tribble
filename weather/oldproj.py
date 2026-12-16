"""Map projections as older files describe them, boiled down to the area they show."""
import numpy as np


def area(p):
    """(south, north, west, east) of a projection object decoded from XML, or None when it cannot be worked out."""
    r = p.get("DefaultMapArea") or (p.get("MapArea") if hasattr(p, "cls") else None)
    if not r: return None
    if len(r.get("_args") or []) == 4: x0, y0, x1, y1 = map(float, r["_args"]); return _corners(p, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    b = r.get("Rect") if isinstance(r.get("Rect"), dict) and r.get("Rect") is not r and r["Rect"].get("Width") else r
    try: x, y, w, h = (float(b.get(k) or 0) for k in ("X", "Y", "Width", "Height"))
    except (TypeError, ValueError): return None
    if w <= 0 or h <= 0: return None
    return _corners(p, x, y, x + w, y + h)


def crs(p):
    """The projection as a PROJ string in km, or "latlon"."""
    g = lambda *k, d=0.0: next((float(p[n]) for n in k if isinstance(p.get(n), (int, float))), d); c = p.cls
    if c in ("LatLonProjection", "McIDASVLatLonProjection", "TrivialMapProjection"): return "latlon"
    if c == "LambertConformal": a = g("ParellelOne", "ParallelOne", d=25.0); return f"+proj=lcc +lat_0={g('OriginLat')} +lon_0={g('OriginLon')} +lat_1={a} +lat_2={g('ParellelTwo', 'ParallelTwo', d=a)} +x_0={g('FalseEasting') * 1000} +y_0={g('FalseNorthing') * 1000} +R=6371229 +units=km"
    if c == "Stereographic": return f"+proj=stere +lat_0={g('TangentLat', 'NaturalOriginLat')} +lon_0={g('TangentLon', 'CentralMeridian')} +k={g('Scale', d=1.0)} +R=6371229 +units=km"
    if c == "LambertAzimuthalEqualArea": return f"+proj=laea +lat_0={g('OriginLat', 'ProjectionLatitudeOrigin')} +lon_0={g('OriginLon', 'LongitudeOfProjectionOrigin')} +R=6371229 +units=km"
    if c == "TransverseMercator": return f"+proj=tmerc +lat_0={g('OriginLat')} +lon_0={g('TangentLon', 'CentralMeridian')} +k={g('Scale', d=.9996)} +R=6371229 +units=km"
    if c == "Mercator": return f"+proj=merc +lon_0={g('OriginLon')} +lat_ts={g('Parellel', 'Parallel')} +R=6371229 +units=km"
    if c == "AlbersEqualArea": return f"+proj=aea +lat_0={g('OriginLat')} +lon_0={g('OriginLon')} +lat_1={g('ParallelOne')} +lat_2={g('ParallelTwo')} +R=6371229 +units=km"
    if c == "VerticalPerspectiveView": return f"+proj=nsper +h={g('Height') * 1000} +lat_0={g('OriginLat')} +lon_0={g('OriginLon')} +R=6371229 +units=km"
    if c == "UtmProjection": z = int(g("Zone", d=1)); return f"+proj=utm +zone={abs(z)} {'' if p.get('North', True) else '+south'} +units=km"
    if c == "FlatEarth": return f"+proj=aeqd +lat_0={g('OriginLat')} +lon_0={g('OriginLon')} +R=6371229 +units=km"
    return None


def to_latlon(p, x, y):
    """Latitude and longitude of projection coordinates (km, or degrees)."""
    c = crs(p); x, y = np.asarray(x, float), np.asarray(y, float)
    if c is None: return None
    if c == "latlon": return y, x
    from pyproj import Proj
    lo, la = Proj(c)(x, y, inverse=True); return np.asarray(la), np.asarray(lo)


def _corners(p, x0, y0, x1, y1):
    t = np.linspace(0, 1, 15); X, Y = (q.ravel() for q in np.meshgrid(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)); r = to_latlon(p, X, Y)
    if r is None: return None
    la, lo = r; ok = np.isfinite(la) & np.isfinite(lo) & (np.abs(la) <= 90)
    if ok.sum() < 9: return None
    la, lo = la[ok], lo[ok]; mid = np.degrees(np.angle(np.exp(1j * np.radians(lo)).mean())); d = (lo - mid + 180) % 360 - 180
    if crs(p) == "latlon": return float(max(-90, y0)), float(min(90, y1)), float(x0), float(min(x1, x0 + 360))
    # a conic map's far corners reach much further than its middle, so judge by the edges' middles
    c = np.argsort(np.abs(X[ok] - (x0 + x1) / 2))[:15]; r = np.argsort(np.abs(Y[ok] - (y0 + y1) / 2))[:15]; return float(la[c].min()), float(la[c].max()), float(mid + d[r].min()), float(mid + d[r].max())
