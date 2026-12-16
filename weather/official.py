"""What the US National Weather Service says: warnings and storm reports, now or past, the severe storm outlook, and its own forecast."""
import datetime as dt, json, urllib.parse
import numpy as np
from .nexrad import _when

UTC = dt.timezone.utc
NWS, IEM = "https://api.weather.gov/", "https://mesonet.agron.iastate.edu/"
COLORS = {"Tornado Warning": "#ff2d2d", "Severe Thunderstorm Warning": "#ffd400", "Flash Flood Warning": "#2ee06a", "Special Marine Warning": "#ff9d3c", "Snow Squall Warning": "#b9a6ff", "Tornado Watch": "#ff9a9a", "Severe Thunderstorm Watch": "#ffe98a", "Flood Warning": "#1fa850"}
RANK = {"Extreme": 0, "Severe": 1, "Moderate": 2, "Minor": 3}
RISKS = {"TSTM": "Thunderstorms, not severe", "MRGL": "Marginal (1 of 5)", "SLGT": "Slight (2 of 5)", "ENH": "Enhanced (3 of 5)", "MDT": "Moderate (4 of 5)", "HIGH": "High (5 of 5)"}
REPORTS = {"tornado": ("TORNADO",), "hail": ("HAIL",), "wind": ("TSTM WND GST", "TSTM WND DMG", "NON-TSTM WND GST", "NON-TSTM WND DMG", "MARINE TSTM WIND"), "flood": ("FLASH FLOOD", "FLOOD", "HEAVY RAIN"), "snow": ("SNOW", "HEAVY SNOW", "BLIZZARD", "ICE STORM", "FREEZING RAIN", "SLEET")}


def _json(url, **q):
    from .obs import _get
    return json.loads(_get(url + ("?" + urllib.parse.urlencode(q) if q else ""), 60))


def _iso(t): return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _rings(g):
    t, c = (g or {}).get("type"), (g or {}).get("coordinates") or []
    return [c] if t == "Polygon" else c if t == "MultiPolygon" else [r for x in g.get("geometries", []) for r in _rings(x)] if t == "GeometryCollection" else []


def inside(geometry, lat, lon):
    """Whether a place is inside a GeoJSON polygon."""
    def hit(r):
        p = np.asarray([q[:2] for q in r], float); x, y = p[:, 0], p[:, 1]; a, b = np.roll(x, 1), np.roll(y, 1); m = (y > lat) != (b > lat)
        return bool(np.sum(lon < (a[m] - x[m]) * (lat - y[m]) / (b[m] - y[m]) + x[m]) % 2)
    lon = (lon + 180) % 360 - 180; return any(hit(p[0]) and not any(hit(h) for h in p[1:]) for p in _rings(geometry) if p and len(p[0]) > 3)


def official_warnings(time=None, lat=None, lon=None, state=None, kind=None):
    """Official US warnings as dicts, worst first: in force now, or at a past UTC time back to 2008 for warnings drawn on a map.

    Give lat and lon, or a two-letter state (now only). Each has event, severity, area, starts, ends, text and shape (GeoJSON, or None for whole counties).
    """
    if (lat is None) != (lon is None): raise ValueError("Give both lat and lon")
    out = []
    if time is None:
        q = {"point": f"{lat:.4f},{(lon + 180) % 360 - 180:.4f}"} if lat is not None else {"area": state.upper()} if state else {}
        for f in _json(NWS + "alerts/active", **q, **({"event": kind} if kind else {})).get("features", []):
            p = f["properties"]; out.append({"event": p["event"], "severity": p["severity"], "urgency": p.get("urgency"), "certainty": p.get("certainty"), "area": p.get("areaDesc") or "", "starts": p.get("onset") or p.get("effective"), "ends": p.get("ends") or p.get("expires"), "headline": p.get("headline"), "advice": p.get("instruction"), "text": p.get("description"), "from": p.get("senderName"), "shape": f.get("geometry")})
    else:
        if state: raise ValueError("For a past time give lat and lon, or nothing for the whole country")
        t = _when(time)
        for f in _json(IEM + "geojson/sbw.geojson", ts=_iso(t)).get("features", []):
            p = f["properties"]; e = p.get("ps") or "Warning"
            if kind and kind.lower() != e.lower(): continue
            if lat is not None and not inside(f.get("geometry"), lat, lon): continue
            tags = [f"{n}: {p[k]}" for n, k in (("tornado", "tornadotag"), ("hail (inches)", "hailtag"), ("wind (mph)", "windtag"), ("damage", "damagetag")) if p.get(k)]
            out.append({"event": ("Tornado Emergency" if p.get("is_emergency") and "Tornado" in e else e), "severity": "Extreme" if "Tornado Warning" in e else "Severe" if e in COLORS else "Moderate", "area": f"Weather office {p.get('wfo')}", "starts": p.get("issue"), "ends": p.get("expire"), "details": "; ".join(tags) or None, "link": p.get("href"), "shape": f.get("geometry")})
    first = list(COLORS); out.sort(key=lambda a: (RANK.get(a["severity"], 4), first.index(a["event"]) if a["event"] in first else -1 if "Emergency" in a["event"] else 99)); return out


def show_warnings(time=None, kind=None, name="Warnings", new=False):
    """Draws the outlines of official US warnings, now or at a past UTC time: tornado red, severe storm yellow, flash flood green."""
    from .session import S, _publish, outlines
    every = official_warnings(time, kind=kind); w = [a for a in every if a["shape"] and _rings(a["shape"])]; sets = {}
    for a in w: sets.setdefault(COLORS.get(a["event"], "#ff2d2d" if "Tornado" in a["event"] else "#c8a27a"), []).append(a)
    if not w: raise ValueError("No warnings with a drawn outline were in force" + (f" at {_when(time):%Y-%m-%d %H:%M} UTC" if time else " just now") + (f". {len(every)} others cover whole counties: see official_warnings()" if every else ""))
    S["hold"] += 1; l = None
    try:
        order = sorted(sets, key=lambda c: c != "#c8a27a" and -1 or 0, reverse=True)
        for c in order: k = {a["event"] for a in sets[c]}; l = outlines({"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": a["shape"], "properties": {}} for a in sets[c]]}, color=c, width=2.4, name=f"{name}: {next(iter(k)) if len(k) == 1 else 'other'}", new=new and l is None)
    finally: S["hold"] -= 1; _publish()
    l.left_out = len(every) - len(w)
    if l.left_out: print(f"{l.left_out} more, such as winter and wind warnings, cover whole counties and have no outline to draw. official_warnings() lists them")
    return l


def storm_reports(start, end=None, states=None, kind=None, lat=None, lon=None, km=200):
    """What people on the ground reported to the US National Weather Service, as a table: tornadoes, hail, wind, floods, snow. Back to 2003.

    Times are UTC. end is 6 hours after start unless given. states is a list such as ['OK', 'KS']; lat, lon and km keep reports near a place. kind is tornado, hail, wind, flood or snow.
    """
    import pandas as pd
    a = _when(start); b = _when(end) if end is not None else a + dt.timedelta(hours=6)
    if not b > a: raise ValueError("end needs to be after start")
    if b - a > dt.timedelta(days=10): raise ValueError("Ask for 10 days or less at a time")
    if kind is not None and kind not in REPORTS: raise ValueError(f"kind can be {', '.join(REPORTS)}")
    q = {"sts": a.strftime("%Y-%m-%dT%H:%MZ"), "ets": b.strftime("%Y-%m-%dT%H:%MZ")}
    if states: q["states"] = ",".join(s.upper() for s in ([states] if isinstance(states, str) else states))
    rows = []
    for f in _json(IEM + "geojson/lsr.geojson", **q).get("features", []):
        p = f["properties"]; n = None
        try: n = float(p.get("magf")) if p.get("magf") is not None else float(p.get("magnitude") or "nan")
        except ValueError: n = float("nan")
        rows.append({"time": pd.Timestamp(p["valid"]), "kind": (p.get("typetext") or "").upper(), "size": n, "unit": p.get("unit"), "lat": float(p["lat"]), "lon": float(p["lon"]), "place": p.get("city"), "county": p.get("county"), "state": p.get("state"), "source": p.get("source"), "remark": p.get("remark")})
    d = pd.DataFrame(rows, columns=["time", "kind", "size", "unit", "lat", "lon", "place", "county", "state", "source", "remark"])
    if kind: d = d[d.kind.isin(REPORTS[kind])]
    if lat is not None and len(d):
        from pyproj import Geod
        d = d.assign(km=Geod(ellps="WGS84").inv(np.full(len(d), lon), np.full(len(d), lat), d.lon.to_numpy(), d.lat.to_numpy())[2] / 1000); d = d[d.km <= km]
    return d.drop_duplicates(["time", "kind", "lat", "lon"]).sort_values("time").reset_index(drop=True)


def show_reports(table, name="Storm reports", new=False):
    """Draws storm_reports(): tornadoes red, hail green, wind blue, floods teal, snow white."""
    from .session import S, _publish, points
    if not len(table): raise ValueError("There were no reports")
    cols = {"tornado": "#ff2d2d", "hail": "#35d04f", "wind": "#4c8dff", "flood": "#25c4b4", "snow": "#ffffff"}; l = None; S["hold"] += 1
    try:
        for k in reversed(list(REPORTS)):
            d = table[table.kind.isin(REPORTS[k])]
            if len(d): l = points(d.lat, d.lon, color=cols[k], size=7 if k == "tornado" else 5, name=f"{name}: {k}", new=new and l is None)
        if l is None: l = points(table.lat, table.lon, color="#ffd23f", size=5, name=name, new=new)
    finally: S["hold"] -= 1; _publish()
    return l


def severe_outlook(day=1, lat=None, lon=None):
    """The US Storm Prediction Center's outlook for severe storms today (1), tomorrow (2) or the day after (3), as dicts from lowest to highest risk."""
    if day not in (1, 2, 3): raise ValueError("day can be 1, 2 or 3")
    out = []
    for f in _json(f"https://www.spc.noaa.gov/products/outlook/day{day}otlk_cat.nolyr.geojson").get("features", []):
        p = f["properties"]
        if p.get("LABEL") in RISKS and _rings(f.get("geometry")): out.append({"risk": p["LABEL"], "name": RISKS[p["LABEL"]], "from": p.get("VALID_ISO"), "to": p.get("EXPIRE_ISO"), "issued": p.get("ISSUE_ISO"), "fill": p.get("fill") or "#c8d0d4", "shape": f["geometry"]})
    out.sort(key=lambda a: list(RISKS).index(a["risk"])); return out if lat is None else [a for a in out if inside(a["shape"], lat, lon)]


def show_outlook(day=1, new=False):
    """Draws the outlook for severe storms, each risk in its own color."""
    from .session import S, _publish, outlines
    o = severe_outlook(day)
    if not o: raise ValueError("The outlook for that day has no area at risk, not even of ordinary thunderstorms")
    S["hold"] += 1; l = None
    try:
        for a in o: l = outlines(a["shape"], color=a["fill"] if a["fill"].startswith("#") else "#c8d0d4", width=2.6, name=f"Outlook: {a['name']}", new=new and l is None)
    finally: S["hold"] -= 1; _publish()
    return l


def official_forecast(lat, lon, hourly=False):
    """The US National Weather Service's own forecast for a place, as a table: the next seven days, or hour by hour."""
    import pandas as pd
    try: p = _json(f"{NWS}points/{lat:.4f},{(lon + 180) % 360 - 180:.4f}")["properties"]; f = _json(p["forecastHourly" if hourly else "forecast"])["properties"]
    except (OSError, KeyError, TypeError) as e:
        if isinstance(e, OSError) and "404" not in str(e): raise
        raise ValueError("The National Weather Service forecasts for the United States only") from None
    d = pd.DataFrame([{"name": q["name"] or None, "start": q["startTime"], "end": q["endTime"], "temperature": q["temperature"], "unit": "°" + q["temperatureUnit"], "rain_chance": (q.get("probabilityOfPrecipitation") or {}).get("value"), "wind": f"{q['windDirection']} {q['windSpeed']}", "short": q["shortForecast"], "text": q.get("detailedForecast") or None} for q in f["periods"]]); d.attrs.update(office=p.get("cwa"), time_zone=p.get("timeZone"), updated=f.get("updateTime")); return d
