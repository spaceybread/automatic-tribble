"""Studio for AI agents, over the Model Context Protocol. It needs no browser and no running Studio: it reads the data itself and answers with numbers and pictures.

Start it with mcp.sh. Add --allow-python to also let agents run their own Python here.
"""
import ast, contextlib, functools, inspect, io, json, re, sys, threading, traceback, warnings
from pathlib import Path
from typing import Annotated, Literal
import numpy as np
from pydantic import Field as Arg
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "exports"
GUIDE = """Weather and satellite data from Weather Studio: live GOES images, NEXRAD radar (live or any date since the 1990s), weather balloons, airport reports, the GFS forecast and its ensemble, lightning, fronts, satellite passes, and local satellite or model files.

Start with: find_place for a name, weather_here for everything at one place, weather_warnings for safety questions, official_forecast for plain US forecasts, tropical_storms_now for hurricanes, look_at_studio when the user means what is on their screen.
Places are latitude and longitude in degrees, with west and south negative. Times are UTC, like 2013-05-20 20:17. Leave the time out for the latest.
Tools that fetch an image return a result_id. Pass it on instead of fetching again: sample_result reads values and areas, calculate does any sum, draw_result redraws, save_result saves the data.
make_map puts many layers on one map, 3-D and loops included. save_map keeps it as a picture, a GIF or a project. open_in_studio puts it on the user's own screen.
Pictures are for showing; quote numbers from the text part. Turn pictures off when you only need numbers. State the data time with any answer, because the newest data can be some minutes old.
Official warnings come first and are passed on unchanged. Everything else here is guidance, not a warning."""
app = MCPServer("weather-studio", title="Weather Studio", instructions=GUIDE, log_level="WARNING")
LOCK, RESULTS, FILES, COUNT = threading.Lock(), {}, {}, [0]
READ = ToolAnnotations(read_only_hint=True, open_world_hint=True)

Lat = Annotated[float, Arg(ge=-90, le=90, description="Latitude in degrees, south negative")]
Lon = Annotated[float, Arg(ge=-180, le=360, description="Longitude in degrees, west negative")]
Near = Annotated[float, Arg(gt=1, le=6000, description="How far around the place to look and draw, in km")]
Time = Annotated[str | None, Arg(description="UTC time such as '2013-05-20 20:17'. Leave out for the latest")]
Pic = Annotated[bool, Arg(description="Include a picture. Turn off when only numbers are needed")]


def _parts(r): return [json.dumps(p, ensure_ascii=False, default=str) if isinstance(p, (dict, list)) else p for p in (r if isinstance(r, tuple) else (r,)) if p is not None]


def tool(annotations=READ):
    """Runs one tool at a time, keeps the protocol stream clean, and turns problems into plain messages."""
    def wrap(f):
        if inspect.iscoroutinefunction(f):                    # tools that report how far they are
            @functools.wraps(f)
            async def run(*a, **k):
                import anyio
                await anyio.to_thread.run_sync(LOCK.acquire)
                try:
                    with contextlib.redirect_stdout(sys.stderr): return _parts(await f(*a, **k))
                except ToolError: raise
                except Exception as e: traceback.print_exc(file=sys.stderr); raise ToolError(f"{e}" or type(e).__name__) from None
                finally: LOCK.release()
            return app.tool(annotations=annotations, structured_output=False)(run)
        @functools.wraps(f)
        def run(*a, **k):
            with LOCK, contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try: r = f(*a, **k)
                except ToolError: raise
                except Exception as e:
                    traceback.print_exc(file=sys.stderr); m = e.args[0] if isinstance(e, KeyError) and e.args else e; raise ToolError(f"{m}" or type(e).__name__) from None
            return _parts(r)
        return app.tool(annotations=annotations, structured_output=False)(run)
    return wrap


def _r(x, n=5): x = float(x); return None if not np.isfinite(x) else float(f"{x:.{n}g}")


def _near(f, lat, lon, km):
    """Which pixels are within a distance of a place."""
    la, lo = np.radians(f.lat), np.radians(f.lon); a, o = np.radians(lat), np.radians(lon)
    with np.errstate(invalid="ignore"): return 2 * 6371 * np.arcsin(np.sqrt(np.clip(np.sin((la - a) / 2) ** 2 + np.cos(a) * np.cos(la) * np.sin((lo - o) / 2) ** 2, 0, 1))) <= km


def _stats(f, where=None):
    ok = np.isfinite(f.values) & np.isfinite(f.lat)
    if where is not None: ok &= where
    if not ok.any(): return {"pixels": 0, "note": "No valid data here"}
    v = np.where(ok, f.values, np.nan); hi, lo = np.unravel_index(np.nanargmax(v), v.shape), np.unravel_index(np.nanargmin(v), v.shape); at = lambda p: {"value": _r(v[p]), "lat": round(float(f.lat[p]), 3), "lon": round(float(f.lon[p]), 3)}
    q = np.nanpercentile(v, [10, 50, 90]); return {"unit": f.unit, "pixels": int(ok.sum()), "highest": at(hi), "lowest": at(lo), "mean": _r(np.nanmean(v)), "percentiles": {"10": _r(q[0]), "50": _r(q[1]), "90": _r(q[2])}}


def _keep(f, **how):
    COUNT[0] += 1; k = f"r{COUNT[0]}"; RESULTS[k] = (f, how)
    while len(RESULTS) > 120 or len(RESULTS) > 1 and sum(x.values.nbytes for x, _ in RESULTS.values()) > 1.5e9: RESULTS.pop(next(iter(RESULTS)))
    return k


def _result(k):
    if k not in RESULTS: raise ToolError(f"There is no result {k!r}. " + (f"Kept results: {', '.join(RESULTS)}" if RESULTS else "Fetch something first"))
    return RESULTS[k]


def _title(f): return f"{f.name}{', ' + f.time[:16].replace('T', ' ') + ' UTC' if f.time else ''}"


def _answer(f, picture, lat=None, lon=None, radius_km=None, how=None, **more):
    """The usual reply: an id, statistics, the value at the place, and a map."""
    from weather.render import map_png
    how = how or {}; d = {"result_id": _keep(f, **how), "name": f.name, "time": f.time, **more}; near = None
    if lat is not None:
        near = _near(f, lat, lon, radius_km); r, c = f.nearest(lat, lon); ok = _near_one(f, r, c, lat, lon); d["at_place"] = {"lat": lat, "lon": lon, "value": _r(f.values[r, c]) if ok else None, "unit": f.unit}; d["within_km"] = radius_km
    d["statistics"] = _stats(f, near); pic = None
    if picture: pic = Image(data=map_png(f, _title(f), lat=lat, lon=lon, radius_km=radius_km, marks=[{"lat": lat, "lon": lon}] if lat is not None else (), **how), format="png")
    return d, pic


def _near_one(f, r, c, lat, lon):
    """False when the nearest pixel is really somewhere else, because the place is outside the data."""
    d = np.hypot(f.lat[r, c] - lat, ((f.lon[r, c] - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) * 111.2; i, j = min(r + 1, f.shape[0] - 1), min(c + 1, f.shape[1] - 1); a, b = max(0, i - 1), max(0, j - 1)
    step = np.hypot(f.lat[i, j] - f.lat[a, b], ((f.lon[i, j] - f.lon[a, b] + 180) % 360 - 180) * np.cos(np.radians(lat))) * 111.2; return bool(d <= max(3, 1.5 * step) if np.isfinite(step) else d < 15)


def _pair(lat, lon):
    if (lat is None) != (lon is None): raise ToolError("Give both lat and lon, or neither")


# ---------- live data
@tool()
def satellite_image(band: Annotated[int, Arg(ge=1, le=16, description="GOES ABI band. 2 visible (daylight only), 7 fire and fog, 8-10 water vapor, 13 clean infrared (day and night)")] = 13,
                    satellite: Literal["east", "west"] = "east", area: Annotated[Literal["conus", "fulldisk", "meso1", "meso2"], Arg(description="conus is the US every 5 minutes, fulldisk the hemisphere every 10, meso are moving storm zones every minute")] = "conus",
                    lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 500, time: Annotated[str | None, Arg(description="UTC time of a past image such as '2022-09-28 19:05', back to 2018. Leave out for the latest")] = None, detail: Literal["quick", "standard", "full"] = "standard", picture: Pic = True):
    """A GOES weather satellite image, live or from any date since 2018: brightness temperature in K for bands 7-16, reflectance in percent for 1-6. Below about 220 K in band 13 means tall storm tops. Give a place to zoom in and get its value."""
    from weather import goes
    _pair(lat, lon); return _answer(goes(band, area, detail=detail, satellite=satellite, time=time), picture, lat, lon, radius_km if lat is not None else None)


@tool()
def himawari_image(band: Annotated[int, Arg(ge=1, le=16, description="Himawari AHI band. 3 visible (daylight only), 7 fire and fog, 8-10 water vapor, 13 clean infrared (day and night)")] = 13, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 800, time: Time = None, detail: Literal["quick", "standard", "full"] = "standard", picture: Pic = True):
    """A Himawari satellite image over Asia, Australia and the western Pacific, live or past, back to 2020. Use satellite_image for the Americas. Brightness temperature in K for bands 7-16, reflectance in percent for 1-6."""
    from weather import himawari
    _pair(lat, lon); r = radius_km / 111.2; box = dict(south=max(-90, lat - r), north=min(90, lat + r)) if lat is not None else {}; return _answer(himawari(band, time, detail, **box), picture, lat, lon, radius_km if lat is not None else None)


@tool()
def polar_pass(lat: Lat, lon: Lon, product: Annotated[Literal["night_lights", "microwave", "soundings", "fires", "infrared", "visible"], Arg(description="night_lights shows city lights and moonlit cloud; microwave sees rain through cloud (ATMS 88 GHz); soundings are temperature and moisture profiles; infrared and visible are the sharpest images")] = "night_lights", time: Time = None, satellite: Literal["NOAA 20", "NOAA 21", "SUOMI NPP"] = "NOAA 20", radius_km: Near = 600, picture: Pic = True):
    """The last pass of a polar weather satellite over a place, live or within a few weeks past. Passes come twice a day and appear about an hour later, so the data can be up to 12 hours old: state its time."""
    from weather import polar
    d = polar({"night_lights": "dnb", "microwave": "atms", "soundings": "nucaps", "infrared": "m15", "visible": "i1"}.get(product, product), lat, lon, time, satellite, **({"day": True} if product == "visible" else {}))
    if product == "night_lights": a = _answer(d["Radiance"], False, lat, lon, radius_km, moon_lit_percent=_r(d.moon, 3)); from weather.render import map_png; v = d["Night view"]; return a[0], Image(data=map_png(v, _title(v), "gray", (0, 1), lat=lat, lon=lon, radius_km=radius_km, marks=[{"lat": lat, "lon": lon}]), format="png") if picture else None
    if product == "microwave": return _answer(d["16"], picture, lat, lon, radius_km, note="Cold spots over land or sea are ice in tall storms; the sea itself looks colder than land")
    if product == "soundings": s = d.sounding(lat, lon); return {"name": s.name, "time": s.time, "levels": len(s.p), "profile": [{"hPa": _r(p, 4), "height_m": _r(z, 4), "temperature_C": _r(t, 3), "dewpoint_C": _r(q, 3)} for p, z, t, q in list(zip(s.p, s.z, s.t, s.td))[::4]], "indices": s.indices}
    if product == "fires":
        from pyproj import Geod
        km = Geod(ellps="WGS84").inv(np.full(len(d), lon), np.full(len(d), lat), d.lon.to_numpy(float), d.lat.to_numpy(float))[2] / 1000 if len(d) else np.zeros(0); q = d[km <= radius_km].assign(km=km[km <= radius_km]).sort_values("power", ascending=False); return {"time": d.time.min().strftime("%Y-%m-%dT%H:%M:%SZ") if len(d) else None, "fires_in_pass": len(d), "within_km": radius_km, "fires_near": len(q), "strongest": [{"lat": _r(r.lat), "lon": _r(r.lon), "power_MW": _r(r.power, 3), "km_away": round(r.km)} for r in q.head(20).itertuples()]}
    return _answer(d, picture, lat, lon, radius_km)


@tool()
def natural_color_picture(lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 1500, time: Time = None, satellite: Literal["east", "west"] = "east", area: Literal["conus", "fulldisk", "meso1", "meso2"] = "conus", detail: Literal["quick", "standard", "full"] = "standard"):
    """The Earth as the eye would see it, with clouds from infrared at night. Live or any date since 2018. Good for smoke, dust, snow, storms and eclipses. Picture only; use satellite_image for values."""
    from weather.archive import image
    from weather.render import rgb_png
    from weather.sky import _eye, sun_height
    _pair(lat, lon); s = image((2, 3, 1, 13), area, time, satellite, detail); d = {"name": f"Natural color, {s[0].name.split()[0]}", "time": s[0].time}
    if lat is not None: h = float(np.degrees(np.arcsin(sun_height(lat, lon, s[0].time)))); d["sun_height_degrees"] = _r(h, 3)
    return d, Image(data=rgb_png(_eye(*s), f"{d['name']}, {s[0].time[:16].replace('T', ' ')} UTC", lat, lon, radius_km if lat is not None else None), format="png")


@tool()
def radar_scan(site: Annotated[str | None, Arg(description="NEXRAD station such as KTLX. Leave out and give lat and lon to use the nearest")] = None, lat: Lat | None = None, lon: Lon | None = None, time: Time = None,
               product: Annotated[Literal["reflectivity", "velocity", "unfolded", "width", "zdr", "correlation", "phase"], Arg(description="reflectivity (dBZ) is rain and hail; velocity (m/s) is wind, negative toward the radar; zdr and correlation help tell rain from hail or debris")] = "reflectivity",
               view: Annotated[Literal["sweep", "composite", "height"], Arg(description="sweep is one tilt, composite the strongest value at any height, height a level cut at height_km")] = "sweep", tilt: Annotated[int, Arg(ge=0, le=20, description="0 is the lowest sweep")] = 0, height_km: Annotated[float, Arg(gt=0, le=20)] = 5, radius_km: Near = 150, picture: Pic = True):
    """A weather radar scan, live or from the archive back to the 1990s. Above 40 dBZ is heavy rain, above 60 usually hail. Velocity is not unfolded, so very strong winds can appear with the wrong sign."""
    from weather.nexrad import PRODUCTS, SITES, radar
    _pair(lat, lon); far = lambda s: np.hypot(s["lat"] - lat, ((s["lon"] - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) * 111.2
    if site is None:
        if lat is None: raise ToolError("Give a site, or lat and lon to find the nearest")
        site = min(SITES, key=lambda k: far(SITES[k]))
        if far(SITES[site]) > 460: raise ToolError(f"The nearest radar, {site}, is {far(SITES[site]):.0f} km away, which is out of range")
    v = radar(site, time); f = v.composite(product) if view == "composite" else v.cappi(height_km, product) if view == "height" else v.get(product, tilt)
    s = {"station": {"id": v.site, "name": v.place, "lat": round(v.lat, 3), "lon": round(v.lon, 3)}, "tilts_degrees": v.tilts(product), "products": v.products}; FILES[f"radar {v.site}"] = v
    return _answer(f, picture, *((lat, lon) if lat is not None else (v.lat, v.lon)), radius_km, {"hide": PRODUCTS[product][5]}, **s)


@tool()
def radar_slice(site: str, start_lat: Lat, start_lon: Lon, end_lat: Lat, end_lon: Lon, time: Time = None, product: Literal["reflectivity", "velocity", "unfolded", "width", "zdr", "correlation", "phase"] = "reflectivity", picture: Pic = True):
    """A vertical slice through a storm between two points, from one radar scan. Shows how tall it is and where the heavy core sits."""
    from weather.nexrad import radar
    from weather.render import chart_png
    from weather.session import _slice_spec
    v = radar(site, time); a, b = (start_lat, start_lon), (end_lat, end_lon); x, z, w = v.slice(a, b, product); d = {"station": v.site, "time": v.time, "length_km": _r(x[-1])}
    if np.isfinite(w).any():
        i, j = np.unravel_index(np.nanargmax(w), w.shape); d["strongest"] = {"value": _r(w[i, j]), "height_km": _r(z[i], 3), "distance_km": _r(x[j], 4)}
        if product == "reflectivity": d["echo_top_km"] = {str(k): _r(z[np.where((w >= k).any(1))[0].max()], 3) for k in (18, 30, 50) if (w >= k).any()}
    else: d["note"] = "No echoes on this line"
    return d, Image(data=chart_png(_slice_spec(v, a, b, product)), format="png") if picture else None


@tool()
def sounding(lat: Lat | None = None, lon: Lon | None = None, station: Annotated[str | None, Arg(description="Balloon station such as KOUN. Leave out and give lat and lon for the nearest")] = None, time: Time = None,
             source: Annotated[Literal["balloon", "forecast"], Arg(description="balloon is measured, normally at 00 and 12 UTC; forecast is the GFS model over the exact place")] = "balloon", levels: Annotated[bool, Arg(description="Also return every level as a table")] = False, picture: Pic = True):
    """The state of the air overhead: temperature, dewpoint and wind with height, plus storm numbers such as CAPE, shear and lifted index, and a Skew-T picture."""
    import weather
    from weather.obs import BALLOONS
    from weather.plots import _skew_spec
    from weather.render import chart_png
    _pair(lat, lon)
    if source == "forecast":
        if lat is None: raise ToolError("A forecast sounding needs lat and lon")
        s = _gfs().sounding(lat, lon, time)
    elif station or lat is not None: s = weather.sounding(station or (lat, lon), time)
    else: raise ToolError("Give a station, or lat and lon")
    z = np.log(s.p); o = np.argsort(z); get = lambda a, q: _r(np.interp(np.log(q), z[o], a[o], np.nan, np.nan), 4); d = {"name": s.name, "time": s.time, "storm_numbers": s.indices, "standard_levels": []}
    for q in (1000, 925, 850, 700, 500, 300, 250, 200):
        if not s.p.min() <= q <= s.p.max(): continue
        u, v = get(s.u, q), get(s.v, q); w = None if u is None or v is None else {"from_degrees": round(float(np.degrees(np.arctan2(-u, -v)) % 360)), "knots": round(float(np.hypot(u, v)))}; d["standard_levels"].append({"hPa": q, "height_m": get(s.z, q), "temperature_C": get(s.t, q), "dewpoint_C": get(s.td, q), "wind": w})
    if levels: d["levels"] = [{k: _r(x) for k, x in r.items()} for r in s.to_pandas().to_dict("records")]
    return d, Image(data=chart_png(_skew_spec(s)), format="png") if picture else None


@tool()
def surface_reports(lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 100, stations: Annotated[list[str] | None, Arg(description="Airport codes such as KMSN")] = None, time: Time = None,
                    states: Annotated[list[str] | None, Arg(description="US states to search, such as ['OK', 'TX']. Required with a past time")] = None, limit: Annotated[int, Arg(ge=1, le=200)] = 25):
    """Airport weather reports (METAR): temperature, dewpoint, wind, pressure and weather, nearest first. Live worldwide, or past times for named US states."""
    import weather
    _pair(lat, lon); t = weather.stations(time, states)
    if stations: want = {x.upper() for x in stations}; t = t[t.id.isin(want | {x[1:] for x in want if len(x) == 4 and x[0] == "K"})]
    if lat is not None: t = t.assign(km=np.hypot(t.lat - lat, ((t.lon - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) * 111.2).sort_values("km"); t = t if stations else t[t.km <= radius_km]
    elif not stations and not states: raise ToolError("Give a place, stations or states")
    if not len(t): return {"reports": [], "note": "No reports match"}
    row = lambda r: {"station": r.id, "time": f"{r.time:%Y-%m-%d %H:%M} UTC", "lat": _r(r.lat), "lon": _r(r.lon), **({"km_away": _r(r.km, 3)} if lat is not None else {}), "temperature_C": _r(r.temperature, 3), "dewpoint_C": _r(r.dewpoint, 3), "wind_from_degrees": _r(r.direction), "wind_knots": _r(r.speed), "pressure_hPa": _r(r.pressure), "cloud_eighths": None if r.sky in (-1, 9) else int(r.sky), "weather": r.weather, "report": r.report}
    return {"found": len(t), "reports": [row(r) for r in t.head(limit).itertuples()]}


# ---------- forecast
FIELDS = {"temperature": ("Temperature_isobaric", "Temperature_height_above_ground"), "humidity": ("Relative_humidity_isobaric", "Relative_humidity_height_above_ground"), "height": ("Geopotential_height_isobaric", None), "wind_east": ("u-component_of_wind_isobaric", "u-component_of_wind_height_above_ground"), "wind_north": ("v-component_of_wind_isobaric", "v-component_of_wind_height_above_ground"), "vertical_motion": ("Vertical_velocity_pressure_isobaric", None)}
Field = Literal["temperature", "humidity", "height", "wind_speed", "wind_east", "wind_north", "vertical_motion"]
Level = Annotated[float | None, Arg(description="Pressure in hPa, such as 500 or 250. Leave out for near the ground (2 m, or 10 m for wind)")]


def _gfs():
    """The forecast, opened again every half hour so it does not go stale."""
    import time
    from weather import gfs
    if "gfs" not in FILES or time.time() - FILES["gfs"][0] > 1800: FILES["gfs"] = (time.time(), gfs())
    return FILES["gfs"][1]


def _which(field, level):
    i = 0 if level is not None else 1
    if field == "wind_speed": return [FIELDS["wind_east"][i], FIELDS["wind_north"][i]]
    n = FIELDS[field][i]
    if n is None: raise ToolError(f"{field} needs a level in hPa, such as 500")
    return [n]


def _level(g, n, level):
    """Level in the file's own unit: Pa, or metres above ground (2 m, 10 m for wind)."""
    return level * 100 if level is not None else 10 if "wind" in n else 2


def _forecast(field, level, when):
    ns = _which(field, level); g = _gfs(); missing = [n for n in ns if n not in g.variables]
    if missing: raise ToolError(f"The forecast has no {missing[0]} right now")
    fs = [g.get(n, level=_level(g, n, level), time=when) for n in ns]
    if len(fs) == 1: return fs[0]
    f = fs[0].like(np.hypot(fs[0].values, fs[1].values), f"Wind speed at {level:g} hPa" if level else "Wind speed at 10 m", fs[0].unit); return f


@tool()
def forecast_map(field: Field, level: Level = None, time: Time = None, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 1500, picture: Pic = True):
    """The GFS weather forecast as a map, worldwide, up to about 16 days ahead. Give a place to zoom in and get its value."""
    _pair(lat, lon); return _answer(_forecast(field, level, time), picture, lat, lon, radius_km if lat is not None else None)


@tool()
def forecast_at(lat: Lat, lon: Lon, field: Field = "temperature", level: Level = None, start: Time = None, hours: Annotated[int, Arg(ge=0, le=384, description="How far to look ahead. 0 gives one time")] = 48):
    """The GFS forecast at one place as a series of values over time."""
    ns = _which(field, level); g = _gfs(); v = g.variables[ns[0]]; i = g._time(v, start); from weather.nexrad import _when; import datetime as dt
    ts = [_when(t) for t in v["times"]]; j = max(k for k, t in enumerate(ts) if t <= ts[i] + dt.timedelta(hours=hours)); a = []
    for n in ns:
        w = g.variables[n]
        if len(w["times"]) != len(v["times"]): raise ToolError("This field uses different times from its partner")
        a.append(g.along(n, lat, lon, (i, j), _level(g, n, level))[:, 0, 0])
    x = a[0] if len(a) == 1 else np.hypot(*a); hi, lo = int(np.nanargmax(x)), int(np.nanargmin(x)); s = lambda k: f"{ts[i + k]:%Y-%m-%d %H:%M} UTC"
    return {"field": field, "level": f"{level:g} hPa" if level else "near the ground", "unit": v.get("unit"), "lat": lat, "lon": lon, "highest": {"time": s(hi), "value": _r(x[hi])}, "lowest": {"time": s(lo), "value": _r(x[lo])}, "values": [[s(k), _r(q)] for k, q in enumerate(x)]}


@tool()
def forecast_section(field: Field, start_lat: Lat, start_lon: Lon, end_lat: Lat, end_lon: Lon, time: Time = None, top_hPa: Annotated[float, Arg(ge=10, le=900)] = 100, picture: Pic = True):
    """A vertical slice through the GFS forecast between two points, from the ground up. Good for jet streams and fronts."""
    from weather.plots import _section_spec
    from weather.render import chart_png
    if field == "wind_speed": raise ToolError("Use wind_east or wind_north for sections")
    s = _section_spec(_gfs(), FIELDS[field][0], (start_lat, start_lon), (end_lat, end_lon), time, None, top_hPa); v = np.array([np.nan if q is None else q for q in s["values"]]).reshape(s["ny"], s["nx"]); y, x = np.linspace(*s["yr"], s["ny"]), np.linspace(*s["xr"], s["nx"]); at = lambda p: {"value": _r(v[p]), "hPa": _r(np.exp(-y[p[0]]), 3), "distance_km": _r(x[p[1]], 4)}
    return {"title": s["title"], "unit": s["unit"], "length_km": _r(x[-1]), "highest": at(np.unravel_index(np.nanargmax(v), v.shape)), "lowest": at(np.unravel_index(np.nanargmin(v), v.shape))}, Image(data=chart_png(s), format="png") if picture else None


# ---------- satellites overhead
@tool()
def hurricane_strength(storm: Annotated[str | None, Arg(description="Official storm: basin, number and year, such as AL092022 (Ian). AL, EP and CP basins. Leave out and give lat and lon for any other storm")] = None, time: Time = None, lat: Lat | None = None, lon: Lon | None = None, picture: Pic = True):
    """How strong a hurricane looks from space at one time, live or past: wind, pressure, category and cloud pattern by McIDAS-V's Advanced Dvorak Technique, with the official wind beside it when there is one. One image only, so it can jump about; good to about 10 to 15 knots. Never present it as a forecast or warning: send people to the National Hurricane Center or their weather service for that. Needs a McIDAS-V build."""
    from weather import adt as run, find_center, storm_image, storm_track
    from weather.dvorak import _place
    from weather.nexrad import _when
    from weather.render import map_png
    import datetime as dt
    _pair(lat, lon)
    if (storm is None) == (lat is None): raise ToolError("Give either storm, or lat and lon")
    t = _when(time) if time else dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=15); tr = None
    if storm:
        tr = storm_track(storm); last = tr.time.iloc[-1].to_pydatetime()
        if time is None or last < t < last + dt.timedelta(hours=6): t = min(t, last)
        lat, lon = _place(tr, t)
    f = storm_image(lat, lon, t); e = run(f, lat, lon, refine=True); d = {"storm": tr.attrs["name"] if tr is not None else None, "time": e.time, "center": {"lat": _r(e.lat, 4), "lon": _r(e.lon, 4), "found_by": e.fix}, "over_land": e.land}
    if not e.land: d.update(wind_kt=_r(e.wind, 3), wind_mph=round(e.wind * 1.15078), pressure_hPa=_r(e.pressure, 4), category=e.category, CI=_r(e.ci, 2), pattern=e.scene)
    if tr is not None: x = tr.time.map(lambda z: z.timestamp()).to_numpy(float); d["official_wind_kt"] = _r(np.interp(_when(e.time).timestamp(), x, tr.wind.to_numpy(float)), 3)
    return d, Image(data=map_png(f, f"{d['storm'] or 'Storm'}, {e.time[:16].replace('T', ' ')} UTC" + ("" if e.land else f", ADT {e.wind:.0f} kt"), lat=e.lat, lon=e.lon, radius_km=500, marks=[{"lat": e.lat, "lon": e.lon}]), format="png") if picture else None


@tool()
def lightning_flashes(lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 500, minutes: Annotated[float, Arg(gt=0, le=180, description="How long before the time to count")] = 15, time: Time = None, satellite: Literal["east", "west"] = "east", picture: Pic = True):
    """Lightning seen by GOES, live or from any date since 2018, over the Americas and nearby oceans between 54 S and 54 N. Counts flashes, inside clouds as well as to the ground. Give a place to count near it and find the closest flash."""
    from weather import flash_density, lightning
    from weather.render import map_png
    _pair(lat, lon); f = lightning(time, minutes, satellite); d = {"satellite": f.attrs["satellite"], "from": f.attrs["start"], "to": f.attrs["end"], "flashes_seen": len(f)}; q = f
    if lat is not None:
        from pyproj import Geod
        km = Geod(ellps="WGS84").inv(np.full(len(f), lon), np.full(len(f), lat), f.lon.to_numpy(), f.lat.to_numpy())[2] / 1000 if len(f) else np.zeros(0); q = f[km <= radius_km]; d.update(within_km=radius_km, flashes_near=len(q)); d["closest"] = {"km": round(float(km.min()), 1), "time": f.time.iloc[int(km.argmin())].strftime("%Y-%m-%dT%H:%M:%SZ")} if len(f) else None
    if not picture or not len(q): return d
    step = max(.02, (radius_km / 5000) if lat is not None else .1); r = radius_km / 111.2; box = dict(south=max(-89, lat - r), north=min(89, lat + r), west=lon - r / max(.2, np.cos(np.radians(lat))), east=lon + r / max(.2, np.cos(np.radians(lat)))) if lat is not None else {}; g = flash_density(q, step, **box); return d, Image(data=map_png(g, f"Lightning, {minutes:g} minutes to {d['to'][:16].replace('T', ' ')} UTC", "inferno", lat=lat, lon=lon, radius_km=radius_km if lat is not None else None, marks=[{"lat": lat, "lon": lon}] if lat is not None else ()), format="png")


@tool()
def ensemble_forecast(lat: Lat, lon: Lon, field: Annotated[Literal["surface temperature", "surface wind", "rain", "pressure", "snow depth", "cape", "water", "height", "temperature", "humidity", "wind"], Arg(description="height, temperature, humidity and wind are aloft and need level_hPa. rain is over over_hours")] = "surface temperature", hours_ahead: Annotated[int, Arg(ge=6, le=360)] = 48, level_hPa: Literal[10, 50, 100, 200, 250, 500, 700, 850, 925, 1000] | None = None,
                      above: Annotated[float | None, Arg(description="Also give the chance of going over this value, in the answer's unit (K, m/s, mm, hPa, m, J/kg, %)")] = None, below: float | None = None, over_hours: Annotated[int, Arg(ge=6, le=240, multiple_of=6)] = 24, radius_km: Near = 1500, picture: Pic = False):
    """How sure a forecast is: 31 runs of the GEFS model at a place, with their mean, range and the chance of passing a limit. Use forecast_at for a single best forecast. The picture maps the chance, or the mean when no limit is given."""
    from weather import ensemble
    from weather.render import map_png
    e = ensemble(field, level_hPa, hours_ahead, over=over_hours); v = e.at(lat, lon); d = {"name": e.name, "unit": e.unit, "valid": e.time, "run": e.run, "members": len(e), "mean": _r(v.mean(), 4), "lowest": _r(v.min(), 4), "highest": _r(v.max(), 4), "middle_half": [_r(x, 4) for x in np.percentile(v, [25, 75])]}; m = np.ones(len(v), bool)
    if above is not None: m &= v > above
    if below is not None: m &= v < below
    if above is not None or below is not None: d["chance_percent"] = round(100 * float(m.mean())); d["limits"] = {"above": above, "below": below}
    if not picture: return d
    f = e.probability(above, below) if "limits" in d else e.mean(); return d, Image(data=map_png(f, f"{f.name}, {e.time[:16].replace('T', ' ')} UTC", *(("YlGnBu", (0, 100)) if "limits" in d else ()), lat=lat, lon=lon, radius_km=radius_km, marks=[{"lat": lat, "lon": lon}]), format="png")


@tool()
def surface_fronts(time: Time = None, picture: Pic = True):
    """Fronts, highs and lows over North America as drawn by the US Weather Prediction Center every three hours, live or past."""
    import tempfile
    import weather
    from weather.session import panels
    keep = list(panels); l = weather.fronts(time, new=True)
    try:
        s = l.shapes; p = lambda q: [round(q[1], 1), round(q[0], 1)]; d = {"valid": l._s["frames"][0]["time"], **{k: [{"pressure_hPa": int(x["t"]) if x["t"] else None, "at": p(x["c"][0])} for x in s if x["k"] == k[:-1]] for k in ("highs", "lows")}, "fronts": [{"kind": x["k"], "from": p(x["c"][0]), "to": p(x["c"][-1]), "points": len(x["c"])} for x in s if x["k"] not in ("high", "low")]}
        if not picture: return d
        weather.look_box(20, 58, -135, -55)
        with tempfile.TemporaryDirectory() as t: return d, Image(data=Path(weather.save_picture(Path(t) / "f.png", 1000, 640)).read_bytes(), format="png")
    finally: panels[:] = keep


@tool()
def satellite_passes(satellite: Annotated[str, Arg(description="Name as on celestrak.org: SUOMI NPP, NOAA 20, NOAA 21, TERRA, AQUA, METOP-C, LANDSAT 9 ...")], lat: Lat, lon: Lon, days: Annotated[float, Arg(gt=0, le=14)] = 2, above_degrees: Annotated[float, Arg(ge=0, lt=90, description="Ignore passes lower in the sky than this")] = 5, start: Time = None):
    """When a satellite passes over a place: rise, highest point and set times, and how high it gets. Uses current orbits, good for about two weeks either side of today."""
    from weather import orbit
    o = orbit(satellite); d = o.passes(lat, lon, days, start, above_degrees); f = lambda t: f"{t:%Y-%m-%d %H:%M:%S} UTC"
    return {"satellite": o.name, "orbit_from": f"{o.epoch:%Y-%m-%d}", "passes": [{"rises": f(r.rises), "highest": f(r.highest), "sets": f(r.sets), "highest_elevation_degrees": r.elevation, "heading": r.heading} for r in d.itertuples()]}


# ---------- files on this computer
def _open(path):
    import weather
    p = str(Path(path).expanduser()) if "://" not in path else path
    if p not in FILES: FILES[p] = weather.load(p)
    return FILES[p]


def _pick(d, item):
    from weather import Field as F
    if isinstance(d, F): return d
    if item is None: raise ToolError(f"Say which item. {json.dumps(_describe(d))[:900]}")
    if hasattr(d, "coords"): f = re.fullmatch(r"\d+(\.\d+)?", item.strip()); return d[float(item) if f else item]
    return d[item]


def _describe(d):
    from weather import Field as F, RadarVolume
    if isinstance(d, F): return {"kind": "image", "name": d.name, "unit": d.unit, "time": d.time, "size": [d.shape[1], d.shape[0]]}
    if isinstance(d, RadarVolume): return {"kind": "radar", "station": d.site, "time": d.time, "items": d.products, "tilts_degrees": d.tilts(d.products[0])}
    if hasattr(d, "coords"): return {"kind": "many channels", "name": d.name, "time": d.time, "channels": len(d.coords), "range": [_r(d.coords.min()), _r(d.coords.max())], "unit": "cm-1" if d.axis == "wavenumber" else "micrometers", "items": list(d.bands) or "any wavenumber in the range, such as 900"}
    if hasattr(d, "variables"): return {"kind": "grid", "items": [{"name": k, "description": v["description"], "unit": v["unit"], "levels": len(v["levels"]), "times": len(v["times"])} for k, v in list(d.variables.items())[:150]]}
    return {"kind": "collection", "items": d.keys()[:200]}


@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def describe_file(path: Annotated[str, Arg(description="Full path on this computer, or an OPeNDAP address")]):
    """Says what is inside a satellite, radar or model file: MODIS, VIIRS, AIRS, CrIS, PACE, GOES ABI, NEXRAD Level II, netCDF, GRIB, HDF and more."""
    return _describe(_open(path))


@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def file_image(path: str, item: Annotated[str | None, Arg(description="A band (B31), wavenumber (900), radar product or variable name, as listed by describe_file")] = None, level: Annotated[float | None, Arg(description="For grids: the level, in the file's own unit")] = None, time: Time = None, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 500, picture: Pic = True):
    """One image from a file on this computer, with statistics and a map."""
    _pair(lat, lon); d = _open(path); f = d.get(item, level=level, time=time) if hasattr(d, "variables") and item else _pick(d, item); return _answer(f, picture, lat, lon, radius_km if lat is not None else None)


@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def file_spectrum(path: str, lat: Lat, lon: Lon, low: Annotated[float | None, Arg(description="Only channels from here up, in the file's unit")] = None, high: float | None = None, picture: Pic = True):
    """The full spectrum at one place from a file with many channels, such as AIRS, CrIS, MODIS or PACE."""
    from weather.render import chart_png
    from weather.session import _n
    d = _open(path)
    if not hasattr(d, "spectrum"): raise ToolError("This file does not hold many channels")
    f = d[0 if d.bands else float(d.coords[len(d.coords) // 2])]; r, c = f.nearest(lat, lon)
    if not _near_one(f, r, c, lat, lon): raise ToolError("That place is outside this file")
    x, y = d.spectrum(pixel=(c, r)); o = np.argsort(x); x, y = x[o], np.asarray(y, float)[o]; k = (x >= (low if low is not None else -np.inf)) & (x <= (high if high is not None else np.inf)); x, y = x[k], y[k]
    if not len(x): raise ToolError("No channels in that range")
    s = max(1, int(np.ceil(len(x) / 400))); unit = {"wavenumber": "cm-1", "channel": "channel"}.get(d.axis, "micrometers"); t = f"{d.name} at {lat:.2f}, {lon:.2f}"
    return {"name": d.name, "time": d.time, "pixel": {"lat": _r(f.lat[r, c]), "lon": _r(f.lon[r, c])}, "x_unit": unit, "y": "brightness temperature (K)" if d.axis != "wavelength" else "value", "channels": len(x), "showing_every": s, "spectrum": [[_r(a, 7), _r(b)] for a, b in zip(x[::s], y[::s])]}, Image(data=chart_png({"kind": "line", "title": t, "x": unit, "y": "", "lines": [{"name": t, "x": _n(x), "y": _n(y)}]}), format="png") if picture else None


STATES = {x[:-3].lower(): x[-2:] for x in "Alabama AL,Alaska AK,Arizona AZ,Arkansas AR,California CA,Colorado CO,Connecticut CT,Delaware DE,Florida FL,Georgia GA,Hawaii HI,Idaho ID,Illinois IL,Indiana IN,Iowa IA,Kansas KS,Kentucky KY,Louisiana LA,Maine ME,Maryland MD,Massachusetts MA,Michigan MI,Minnesota MN,Mississippi MS,Missouri MO,Montana MT,Nebraska NE,Nevada NV,New Hampshire NH,New Jersey NJ,New Mexico NM,New York NY,North Carolina NC,North Dakota ND,Ohio OH,Oklahoma OK,Oregon OR,Pennsylvania PA,Rhode Island RI,South Carolina SC,South Dakota SD,Tennessee TN,Texas TX,Utah UT,Vermont VT,Virginia VA,Washington WA,West Virginia WV,Wisconsin WI,Wyoming WY,Puerto Rico PR".split(",")}


@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def convert_old_work(path: Annotated[str, Arg(description="Full path of a McIDAS-V or IDV bundle (.mcv, .mcvz, .xidv, .zidv), or of a McIDAS-V Jython script (.py)")]):
    """Turns an old McIDAS-V bundle or script into Python for Weather Studio, and lists what could not be carried over. It only reads the file and runs nothing."""
    p = Path(path).expanduser()
    if p.suffix.lower() == ".py": from weather import convert_script; return {"kind": "script", "python": convert_script(p)}
    from weather.bundle import Bundle
    b = Bundle(p); return {"kind": "bundle", "panels": len(b._cells), "not_carried_over": b.notes, "python": b.code()}


# ---------- working with results
@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def sample_result(result_id: str, points: Annotated[list[tuple[float, float]] | None, Arg(description="[lat, lon] pairs to read", max_length=500)] = None, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 100, below: float | None = None, above: float | None = None):
    """Reads values from an earlier result: at points, or statistics within a distance of a place. With below or above it also says how much area passes that limit and counts separate patches."""
    f, _ = _result(result_id); _pair(lat, lon); d = {"name": f.name, "time": f.time, "unit": f.unit}
    if points: d["points"] = [{"lat": a, "lon": o, "value": _r(f.values[p]) if _near_one(f, *p, a, o) else None} for a, o in points for p in [f.nearest(a, o)]]
    w = _near(f, lat, lon, radius_km) if lat is not None else np.isfinite(f.lat); d["statistics"] = _stats(f, w)
    if below is not None or above is not None:
        from scipy.ndimage import label
        with np.errstate(invalid="ignore"): m = w & np.isfinite(f.values) & (f.values < below if below is not None else True) & (f.values > above if above is not None else True)
        k = 111.2 ** 2 * np.cos(np.radians(f.lat)); lo = np.degrees(np.unwrap(np.radians(np.nan_to_num(f.lon)), axis=1)); area = np.abs(np.gradient(f.lat, axis=0) * np.gradient(lo, axis=1) - np.gradient(f.lat, axis=1) * np.gradient(lo, axis=0)) * k
        n = w & np.isfinite(f.values); d["limit"] = {"pixels": int(m.sum()), "share_percent": _r(100 * m.sum() / max(1, n.sum()), 3), "area_km2": _r(np.nansum(area[m]), 3), "separate_patches": int(label(m)[1])}
    return d


@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def draw_result(result_id: str, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 300, color_table: Annotated[str | None, Arg(description="A built-in table such as 'ABI IR Temperature', or a matplotlib name such as 'turbo'")] = None, low: float | None = None, high: float | None = None, contours_from: Annotated[str | None, Arg(description="Another result_id to draw over it as lines")] = None, marks: Annotated[list[dict] | None, Arg(description="Places to circle, each with lat, lon and an optional name")] = None, title: str | None = None):
    """Draws an earlier result again: another area, colors or value range, with contour lines from a second result or marked places."""
    from weather.render import map_png
    f, how = _result(result_id); _pair(lat, lon)
    if (low is None) != (high is None) or low is not None and not high > low: raise ToolError("Give both low and high, with high above low")
    for m in marks or []:
        if not isinstance(m.get("lat"), (int, float)) or not isinstance(m.get("lon"), (int, float)): raise ToolError("Each mark needs a numeric lat and lon")
    return {"result_id": result_id, "name": f.name, "time": f.time}, Image(data=map_png(f, title or _title(f), color_table, (low, high) if low is not None else None, how.get("hide"), lat, lon, radius_km if lat is not None else None, _result(contours_from)[0] if contours_from else None, marks or ()), format="png")


@tool(ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
def save_result(result_id: str, name: Annotated[str, Arg(description="File name ending in .nc (the data), .kmz (Google Earth) or .png (a map)", max_length=120)]):
    """Saves an earlier result in Studio's exports folder and returns the full path. Never overwrites: a number is added if the name is taken."""
    from weather.export import save
    from weather.render import map_png
    from weather.session import _style, _table
    f, how = _result(result_id); n = re.sub(r"[^\w.-]+", "_", Path(name.replace("\\", "/")).name).lstrip("."); p = OUT / n
    if p.suffix.lower() not in (".nc", ".kmz", ".png"): raise ToolError("The name needs to end in .nc, .kmz or .png")
    OUT.mkdir(exist_ok=True); i = 1
    while p.exists(): i += 1; p = OUT / f"{Path(n).stem}_{i}{Path(n).suffix}"
    if p.suffix.lower() == ".png": p.write_bytes(map_png(f, _title(f), hide=how.get("hide")))
    else: c, r = _style(f, None, None); save(p, [f], _table(c)[1], r, how.get("hide"), f.name)
    return {"saved": str(p), "bytes": p.stat().st_size}


@tool(ToolAnnotations(read_only_hint=True, open_world_hint=False))
def find_station(kind: Literal["radar", "balloon"], lat: Lat | None = None, lon: Lon | None = None, text: Annotated[str | None, Arg(description="Part of a name, state or code")] = None, limit: Annotated[int, Arg(ge=1, le=50)] = 5):
    """Looks up radar or weather balloon stations by name, state, or nearness to a place."""
    from weather.nexrad import SITES
    from weather.obs import BALLOONS
    _pair(lat, lon); l = [dict(s) for s in (SITES if kind == "radar" else BALLOONS).values()]
    if text: q = text.strip().lower(); code = STATES.get(q); l = [s for s in l if s["state"] == code or q in f"{s['id']} {s['name']}".lower() or len(q) == 2 and s["state"].lower() == q]
    if lat is not None:
        for s in l: s["km_away"] = _r(np.hypot(s["lat"] - lat, ((s["lon"] - lon + 180) % 360 - 180) * np.cos(np.radians(lat))) * 111.2, 4)
        l.sort(key=lambda s: s["km_away"])
    return l[:limit]


def python_tool():
    space = {}
    @tool(ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True))
    def run_python(code: str):
        """Runs Python on this computer, with weather, numpy and scipy ready. Variables last between calls. The value of the last line is returned, with anything printed. results['r1'] holds earlier results. Set result = a Field to get a result_id for it."""
        from weather import Field as F
        if not space: exec("import numpy as np\nimport weather\nfrom weather import *", space)
        space["results"] = {k: v[0] for k, v in RESULTS.items()}; space.pop("result", None); t = ast.parse(code); last = t.body.pop() if t.body and isinstance(t.body[-1], ast.Expr) else None; out = io.StringIO(); v = None
        with contextlib.redirect_stdout(out):
            exec(compile(t, "<agent>", "exec"), space)
            if last is not None: v = eval(compile(ast.Expression(last.value), "<agent>", "eval"), space)
        d = {"printed": out.getvalue()[-20000:], "value": None if v is None else repr(v)[:8000]}; f = space.get("result", v)
        if isinstance(f, F): d["result_id"] = _keep(f)
        return d


from studio import agent_maps  # noqa: E402
agent_maps.register(sys.modules[__name__])


def _trim(x, names=False):
    """Takes the titles the schema maker adds out again: they only repeat the names, and every agent has to read them."""
    if isinstance(x, list): return [_trim(v) for v in x]
    return {k: _trim(v, k in ("properties", "$defs")) for k, v in x.items() if names or k != "title"} if isinstance(x, dict) else x


for _t in app._tool_manager.list_tools(): _t.parameters = _trim(_t.parameters)


def main():
    if "--allow-python" in sys.argv: python_tool()
    app.run("stdio")


if __name__ == "__main__": main()
