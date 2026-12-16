"""More tools for AI agents: places and warnings, everything about one place at once, maps made of many layers, loops, 3-D, and handing work to a person in Studio."""
import ast, contextlib, datetime as dt, functools, json, math, os, re, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field as Arg
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

UTC = dt.timezone.utc
LOCAL, SAVES = ToolAnnotations(read_only_hint=True, open_world_hint=False), ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
MAPS, COUNT = {}, [0]
Tables = Arg(description="A built-in table such as 'ABI IR Temperature' or 'Base Reflectivity', or a matplotlib name such as 'turbo'. The resource weather://color-tables lists them")


# ---------- arithmetic an agent can write
_FUNCS = {"sqrt": np.sqrt, "abs": np.abs, "log": np.log, "log10": np.log10, "exp": np.exp, "sin": np.sin, "cos": np.cos, "tan": np.tan, "arctan2": np.arctan2, "hypot": np.hypot, "minimum": np.minimum, "maximum": np.maximum, "isfinite": np.isfinite, "floor": np.floor, "round": np.round}
_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power, ast.Mod: np.mod, ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or, ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}


def evaluate(text, names):
    """Works out a formula on arrays. Only arithmetic, comparisons and a few functions: no attributes, indexing or anything else Python can do."""
    if len(text) > 1000: raise ToolError("That formula is too long")
    try: tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as e: raise ToolError(f"The formula could not be read: {e.msg}") from None
    def smooth(a, n=1):
        from scipy.ndimage import gaussian_filter
        if not np.isscalar(n) or not 0 < n <= 50: raise ToolError("smooth(a, n) takes n from 0 to 50 pixels")
        ok = np.isfinite(a); w = gaussian_filter(ok.astype("f4"), n); return np.where(ok, gaussian_filter(np.where(ok, a, 0), n) / np.maximum(w, 1e-6), np.nan)
    def where(c, a, b=np.nan): return np.where(c, a, b)
    fs = {**_FUNCS, "where": where, "clip": lambda a, lo, hi: np.clip(a, lo, hi), "smooth": smooth}
    def go(n, deep=0):
        if deep > 60: raise ToolError("That formula is nested too deeply")
        g = lambda x: go(x, deep + 1)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool): return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in names: return names[n.id]
            if n.id in ("nan", "pi", "e"): return {"nan": np.nan, "pi": math.pi, "e": math.e}[n.id]
            raise ToolError(f"There is no {n.id!r} in this formula. Inputs: {', '.join(names)}")
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = g(n.left), g(n.right)
            if isinstance(n.op, ast.Pow) and (not np.isscalar(b) or abs(b) > 20): raise ToolError("Powers need a plain number up to 20")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp): a = g(n.operand); return -a if isinstance(n.op, ast.USub) else a if isinstance(n.op, ast.UAdd) else np.logical_not(a)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _OPS: return _OPS[type(n.ops[0])](g(n.left), g(n.comparators[0]))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fs and not n.keywords and len(n.args) <= 3: return fs[n.func.id](*map(g, n.args))
        raise ToolError(f"This formula uses something that is not allowed. It can use + - * / ** %, comparisons, & | ~, and {', '.join(fs)}")
    with np.errstate(all="ignore"):
        try: return go(tree)
        except (TypeError, ValueError) as e: raise ToolError(f"The formula could not be worked out: {e}") from None


def onto(f, g):
    """Field f at the pixels of field g, from the nearest ones. Empty where f has none close by."""
    if f.shape == g.shape and np.allclose(f.lat[::37, ::37], g.lat[::37, ::37], atol=1e-3, equal_nan=True) and np.allclose(f.lon[::37, ::37], g.lon[::37, ::37], atol=1e-3, equal_nan=True): return f.values
    from scipy.spatial import cKDTree
    def xyz(la, lo): a, o = np.radians(la), np.radians(lo); return np.c_[np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]
    ok = np.isfinite(f.lat) & np.isfinite(f.lon) & np.isfinite(f.values); to = np.isfinite(g.lat) & np.isfinite(g.lon)
    if not ok.any(): raise ToolError(f"{f.name} has no valid values")
    t = cKDTree(xyz(f.lat[ok], f.lon[ok])); s = t.data[np.random.default_rng(0).integers(0, len(t.data), 1500)]; reach = 1.6 * float(np.percentile(t.query(s, k=2)[0][:, 1], 98)) + 1e-7; d, i = t.query(xyz(g.lat[to], g.lon[to]), distance_upper_bound=reach, workers=-1); out = np.full(g.shape, np.nan, "f4"); out[to] = np.append(f.values[ok], np.nan)[i]; return out


# ---------- layers
class MapLayer(BaseModel):
    """One thing to put on a map. Set `add`, then only the fields that kind needs."""
    model_config = ConfigDict(extra="forbid")
    add: Annotated[Literal["result", "contours", "wind", "fronts", "draw", "points", "lightning", "stations", "storms", "warnings", "reports", "outlook", "storm_track", "fires", "radar_3d", "forecast_3d", "air_paths", "slice"], Arg(description="""What to add:
result: an image from result_id, or a loop from results. contours: lines of result_id at `values`, or `count` of them. wind: GFS wind at level (hPa) as barbs, or eastward and northward parts from results.
fronts: the official analysis at time. draw: your own shape of `kind` through `places`. points: dots at `places` with optional `labels`. lightning: GOES flashes for `minutes` before time. stations: airport reports now.
storms: cells found on one radar (site, time), with arrows. warnings: official US outlines now, or at time. reports: tornado, hail and wind reports for `hours` after time. outlook: today's severe storm risk.
storm_track: an official track, storm such as AL092022. fires: VIIRS fires from the last pass over lat, lon.
radar_3d: a NEXRAD storm (site, time) as mist, or the surface where it reaches `value` dBZ. forecast_3d: the surface where a GFS field has `value` inside lat/lon/radius_km. air_paths: where air from lat, lon at level goes in `hours` (negative for where it came from). slice: a standing vertical slice between two places, through radar (site) or a GFS field.""")]
    result_id: str | None = None
    results: Annotated[list[str] | None, Arg(max_length=48, description="Several result_ids, oldest first, for a loop. For wind: eastward then northward")] = None
    color_table: Annotated[str | None, Tables] = None
    low: float | None = None
    high: float | None = None
    hide_below: Annotated[float | None, Arg(description="Leave out values under this")] = None
    opacity: Annotated[float, Arg(gt=0, le=1)] = 1.0
    color: Annotated[str | None, Arg(description="A color name or #rrggbb, for lines, shapes, dots and surfaces")] = None
    values: Annotated[list[float] | None, Arg(max_length=40, description="Contour values")] = None
    count: Annotated[int, Arg(ge=2, le=40)] = 10
    kind: Literal["cold", "warm", "stationary", "occluded", "trough", "dryline", "squall", "line", "arrow", "area", "high", "low", "text", "mark"] | None = None
    places: Annotated[list[tuple[float, float]] | None, Arg(max_length=2000, description="[lat, lon] pairs")] = None
    labels: Annotated[list[str] | None, Arg(max_length=2000)] = None
    text: str | None = None
    site: Annotated[str | None, Arg(description="NEXRAD station such as KTLX")] = None
    field: Annotated[Literal["temperature", "humidity", "wind_speed", "wind_east", "wind_north", "height"] | None, Arg(description="GFS field for forecast_3d and slice")] = None
    value: Annotated[float | None, Arg(description="For surfaces: dBZ, K, m/s, % or m")] = None
    level: Annotated[float | None, Arg(description="hPa")] = None
    time: Annotated[str | None, Arg(description="UTC, such as '2013-05-20 20:17'. Leave out for the latest")] = None
    lat: Annotated[float | None, Arg(ge=-90, le=90)] = None
    lon: Annotated[float | None, Arg(ge=-180, le=360)] = None
    radius_km: Annotated[float, Arg(gt=10, le=6000)] = 1500
    hours: Annotated[float, Arg(ge=-240, le=240)] = 48
    minutes: Annotated[float, Arg(gt=0, le=180)] = 15
    storm: str | None = None


class View(BaseModel):
    """Where to look. Leave it out to fit what is on the map."""
    model_config = ConfigDict(extra="forbid")
    lat: Annotated[float, Arg(ge=-85, le=85)]
    lon: Annotated[float, Arg(ge=-180, le=360)]
    radius_km: Annotated[float, Arg(gt=2, le=8000)] = 800
    tilt: Annotated[float | None, Arg(ge=0, le=80, description="For 3-D: degrees from straight down. 0 is a plain map")] = None
    turn: Annotated[float | None, Arg(ge=-360, le=360, description="For 3-D: the compass direction at the top of the picture")] = None


GFS3 = {"temperature": "Temperature_isobaric", "humidity": "Relative_humidity_isobaric", "height": "Geopotential_height_isobaric", "wind_east": "u-component_of_wind_isobaric", "wind_north": "v-component_of_wind_isobaric"}


def S_time(t):
    from weather.nexrad import _when
    return _when(t)


def _need(l, *names):
    gone = [n for n in names if getattr(l, n) is None]
    if gone: raise ToolError(f"A {l.add} layer needs {' and '.join(gone)}")


def _box(lat, lon, km): r = km / 111.2; k = max(.15, math.cos(math.radians(lat))); return max(-85.0, lat - r), min(85.0, lat + r), lon - min(179, r / k), lon + min(179, r / k)


def put(l, S):
    """Adds one layer to the active map and says what it was."""
    import weather as W
    rng = None
    if (l.low is None) != (l.high is None) or l.low is not None and not l.high > l.low: raise ToolError("Give both low and high, with high above low")
    if l.low is not None: rng = (l.low, l.high)
    a, extra = l.add, {}
    if a == "result":
        if (l.result_id is None) == (not l.results): raise ToolError("A result layer needs either result_id or results")
        fs = [S._result(k)[0] for k in (l.results or [l.result_id])]; x = W.show(fs if len(fs) > 1 else fs[0], l.color_table, rng); how = S._result((l.results or [l.result_id])[0])[1]; h = l.hide_below if l.hide_below is not None else how.get("hide")
        if h is not None: x.hide_below = h
        extra = {"frames": len(fs)} if len(fs) > 1 else {}
    elif a == "contours":
        if (l.result_id is None) == (not l.results): raise ToolError("A contours layer needs either result_id or results")
        fs = [S._result(k)[0] for k in (l.results or [l.result_id])]; x = W.contour(fs if len(fs) > 1 else fs[0], l.values or l.count, color=l.color or (None if l.color_table else "#ffffff"), cmap=l.color_table)
    elif a == "wind":
        if l.results:
            if len(l.results) != 2: raise ToolError("Wind needs two results: eastward, then northward")
            u, v = (S._result(k)[0] for k in l.results)
        else: _need(l, "level"); g = S._gfs(); u, v = (g.get(GFS3[k], level=l.level * 100, time=l.time) for k in ("wind_east", "wind_north"))
        x = W.wind(u, v, "barbs", f"Wind at {l.level:g} hPa" if l.level and not l.results else "Wind", l.color)
    elif a == "fronts": x = W.fronts(l.time); extra = {"valid": x._s["frames"][0]["time"]}
    elif a == "draw": _need(l, "kind", "places"); x = W.draw(l.kind, l.places, l.text, l.color)
    elif a == "points":
        _need(l, "places")
        if l.labels and len(l.labels) != len(l.places): raise ToolError("labels needs one for each place")
        p = np.array(l.places, float); x = W.points(p[:, 0], p[:, 1], text=l.labels, color=l.color or "#ffd23f", name=l.text or "Places")
    elif a == "lightning": x = W.show_lightning(time=l.time, minutes=l.minutes, satellite="west" if (l.lon or -90) < -115 else "east")
    elif a == "stations": x = W.show_stations()
    elif a == "storms": _need(l, "site"); t = W.find_storms(l.site, l.time); x = W.show_storms(t) if len(t) else None; extra = {"storms": len(t)}
    elif a == "warnings": x = W.show_warnings(l.time); extra = {"not_drawn": f"{x.left_out} more cover whole counties and have no outline. weather_warnings lists them"} if x.left_out else {}
    elif a == "reports": _need(l, "time"); t = W.storm_reports(l.time, f"{S_time(l.time) + dt.timedelta(hours=min(abs(l.hours), 240)):%Y-%m-%d %H:%M}", lat=l.lat, lon=l.lon, km=l.radius_km); x = W.show_reports(t); extra = {"reports": len(t)}
    elif a == "outlook": x = W.show_outlook()
    elif a == "storm_track": _need(l, "storm"); x = W.show_track(l.storm); extra = {"storm": x.name}
    elif a == "fires": _need(l, "lat", "lon"); t = W.polar("fires", l.lat, l.lon, l.time); x = W.show_fires(t); extra = {"fires": len(t)}
    elif a == "radar_3d": _need(l, "site"); s = W.radar(l.site, l.time); x = W.isosurface(s, l.value, color=l.color, opacity=l.opacity) if l.value is not None else W.volume_render(s, cmap=l.color_table); extra = {"time": s.time}
    elif a in ("forecast_3d", "air_paths", "slice"):
        if a == "air_paths":
            _need(l, "lat", "lon"); p = W.trajectories(S._gfs(), (l.lat, l.lon), level=l.level or 700, hours=l.hours, start=l.time, spread=100); x = W.show_paths(p); k = p.lat[0], p.lon[0], p.pressure[0]; extra = {"from_hour": float(p.hours[0]), "to_hour": float(p.hours[-1]), "ends_at": {"lat": round(float(k[0][-1]), 2), "lon": round(float((k[1][-1] + 180) % 360 - 180), 2), "hPa": round(float(k[2][-1]))}}
        elif a == "slice":
            _need(l, "places")
            if len(l.places) != 2: raise ToolError("A slice runs between two places")
            if l.site: c = W.radar(l.site, l.time).curtain(*l.places)
            else:
                _need(l, "field"); g = S._gfs()
                if l.field == "wind_speed": u, v = (g.curtain(GFS3[k], *l.places, time=l.time) for k in ("wind_east", "wind_north")); u.values, u.name = np.hypot(u.values, v.values), "Wind speed"; c = u
                else: c = g.curtain(GFS3[l.field], *l.places, time=l.time)
            x = W.show_curtain(c, l.color_table, rng, l.hide_below)
        else:
            _need(l, "field", "value", "lat", "lon"); g = S._gfs(); s, n, w, e = _box(l.lat, l.lon, min(l.radius_km, 4000)); b = dict(south=s, north=n, west=w, east=e, time=l.time); v = W.isosurface
            V = np.hypot(*(g.volume(GFS3[k], **b) for k in ("wind_east", "wind_north"))) if l.field == "wind_speed" else g.volume(GFS3[l.field], **b); x = v(V, l.value, color=l.color, opacity=l.opacity, color_by=None if l.color or l.field == "temperature" else g.volume(GFS3["temperature"], **b), cmap=l.color_table); extra = {"valid": V.time}
    if x is None: return {"added": None, "name": f"No storms were found on {l.site}"}
    if l.opacity < 1: x.opacity = l.opacity
    return {"added": a, "name": x.name, **extra}


def register(S):
    """Adds these tools to the server module S, which holds the results, the lock and the helpers."""
    tool, _r, Lat, Lon, Near, Time, Pic = S.tool, S._r, S.Lat, S.Lon, S.Near, S.Time, S.Pic

    def shot(m, width=1000, height=640, gif=False):
        import tempfile
        import weather as W
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / ("m.gif" if gif else "m.png"); v = m["view"]; W.save_picture(p, width, height, panel=m["panel"], tilt=v.tilt if v else None, turn=v.turn if v else None, title=m["title"]); return p.read_bytes()

    @contextlib.contextmanager
    def empty():
        """An empty map to draw one picture on, leaving everything else as it was."""
        from weather.session import Panel, S as state, panels
        keep, act, p = list(panels), state["active"], Panel(); panels.append(p); state["active"] = p
        try: yield p
        finally: panels[:] = keep; state["active"] = act

    def studio(code, wait=90):
        """Runs one fixed line in the user's running Studio and gives back what it printed."""
        from websockets.sync.client import connect
        from weather.engine import RUN
        port, key = int(os.environ.get("STUDIO_PORT", 8780)), RUN / "token"
        if not key.exists(): raise ConnectionError("no Studio")
        try:
            with connect(f"ws://127.0.0.1:{port}/api/ws", open_timeout=5, max_size=None) as ws:
                ws.send(key.read_text().strip()); ws.send(json.dumps({"op": "run", "code": code, "ref": 1, "history": False})); mine, bad, said, reply, idle, end = None, None, "", False, False, dt.datetime.now() + dt.timedelta(seconds=wait)
                while not (reply and idle):
                    if dt.datetime.now() > end: raise ToolError("Studio is busy with something else. Try again when it has finished")
                    q = json.loads(ws.recv(timeout=wait))
                    if q["type"] == "sent" and q["ref"] == 1: mine = q["id"]
                    elif q["type"] == "kernel" and mine and q["id"] == mine:
                        if q["kind"] == "error": bad = q["content"]["evalue"]
                        if q["kind"] == "stream": said += q["content"]["text"]
                        reply |= q["kind"] == "execute_reply"; idle |= q["kind"] == "status" and q["content"]["execution_state"] == "idle"
        except TimeoutError: raise ToolError("Studio is busy with something else. Try again when it has finished") from None
        except OSError: raise ConnectionError("no Studio") from None
        if bad: raise ToolError(f"Studio could not do that: {bad}")
        return said

    def the_map(k):
        if k not in MAPS: raise ToolError(f"There is no map {k!r}. " + (f"Kept maps: {', '.join(MAPS)}" if MAPS else "Make one with make_map first"))
        return MAPS[k]

    # ---------- places and warnings
    @tool()
    def find_place(name: Annotated[str, Arg(min_length=2, max_length=100, description="A town, city, lake, mountain or region, with a state or country after a comma if you know it: 'Moore, Oklahoma'")]):
        """Turns a place name into latitude and longitude. Use it whenever you only have a name. The name is looked up with Open-Meteo's public service. Several places can share a name, so check the region."""
        from weather.obs import _get
        first, _, rest = name.partition(","); x = json.loads(_get("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": first.strip(), "count": 30, "language": "en"}), 25)).get("results") or []; w = rest.strip().lower(); code = {v.lower(): k for k, v in S.STATES.items()}
        if w: near = [q for q in x if any(w in str(q.get(k, "")).lower() or code.get(w, "\0") == str(q.get(k, "")).lower() for k in ("admin1", "admin2", "country", "country_code"))]; x = near or x
        if not x: raise ToolError(f"No place called {name!r} was found")
        return [{"name": q["name"], "region": q.get("admin1"), "country": q.get("country"), "lat": q["latitude"], "lon": q["longitude"], "elevation_m": q.get("elevation"), "people": q.get("population"), "time_zone": q.get("timezone")} for q in x[:6]]

    @tool()
    def weather_warnings(lat: Lat | None = None, lon: Lon | None = None, state: Annotated[str | None, Arg(description="US state or its two-letter code, instead of a place. Only for now, not the past")] = None, time: Annotated[str | None, Arg(description="A past UTC time, back to 2008, for the storm and flood warnings in force then. Leave out for now")] = None, event: Annotated[str | None, Arg(description="Only this kind, such as 'Tornado Warning'")] = None, limit: Annotated[int, Arg(ge=1, le=60)] = 20):
        """Official watches, warnings and advisories in the United States, worst first: in force right now, or at a past time. Check this first in any question about safety or dangerous weather, and pass on what it says unchanged."""
        from weather import official_warnings
        S._pair(lat, lon); c = None
        if lat is None and state is None and time is None and event is None: raise ToolError("Give lat and lon, or a state")
        if state:
            c = S.STATES.get(state.strip().lower(), state.strip().upper())
            if not re.fullmatch(r"[A-Z]{2}", c): raise ToolError(f"{state!r} is not a US state")
        try: l = official_warnings(time, lat, lon, c, event)
        except OSError as e: raise ToolError("The National Weather Service covers the United States only. For other countries, send people to their own weather service" if re.search(r"answered 40[04]", str(e)) else str(e)) from None
        n = {}
        for a in l: n[a["event"]] = n.get(a["event"], 0) + 1
        short = lambda a: {k: (v[:600] if k == "advice" else v[:300] if k == "area" else v) for k, v in a.items() if v is not None and k not in ("shape", "text")}
        return {"at" if time else "checked": f"{S_time(time) if time else dt.datetime.now(UTC):%Y-%m-%d %H:%M} UTC", "in_force": len(l), "by_kind": n, "warnings": [short(a) for a in l[:limit]]}

    @tool()
    def official_forecast(lat: Lat, lon: Lon, hourly: Annotated[bool, Arg(description="Hour by hour for two days, instead of seven days in words")] = False):
        """The US National Weather Service's own forecast for a place, written by forecasters. Prefer it over model output for plain 'will it rain' questions in the United States; add ensemble_forecast to show how sure it is."""
        import weather as W
        f = W.official_forecast(lat, lon, hourly); return {**f.attrs, "periods": [{k: v for k, v in q.items() if v is not None and v == v} for q in f.head(48).to_dict("records")]}

    @tool()
    def severe_outlook(day: Annotated[int, Arg(ge=1, le=3, description="1 is today, 2 tomorrow")] = 1, lat: Lat | None = None, lon: Lon | None = None, picture: Pic = True):
        """The US Storm Prediction Center's risk of severe thunderstorms for today or the next two days: the risk at a place, and a map."""
        import weather as W
        S._pair(lat, lon); o = W.severe_outlook(day); d = {"day": day, "from": o[0]["from"] if o else None, "to": o[0]["to"] if o else None, "highest_risk_anywhere": o[-1]["name"] if o else "No thunderstorms expected"}
        if lat is not None: from weather.official import inside; q = [a for a in o if inside(a["shape"], lat, lon)]; d["risk_here"] = q[-1]["name"] if q else "Below any risk area"
        if not picture or not o: return d
        with empty() as p: W.show_outlook(day); W.look_box(23, 51, -126, -66); return d, Image(data=shot({"panel": p, "view": None, "title": f"Severe storm outlook, day {day}"}), format="png")

    @tool()
    def storm_reports(start: Annotated[str, Arg(description="UTC, such as '2013-05-20 19:00'. Back to 2003")], hours: Annotated[float, Arg(gt=0, le=240)] = 6, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 200, state: str | None = None, kind: Literal["tornado", "hail", "wind", "flood", "snow"] | None = None, limit: Annotated[int, Arg(ge=1, le=100)] = 40):
        """What people on the ground reported to the US National Weather Service: tornadoes, hail size, wind damage, floods and snow depth. This is what really happened, so use it to check what radar and satellite suggest."""
        import weather as W
        S._pair(lat, lon); a = S_time(start); c = S.STATES.get(state.strip().lower(), state.strip().upper()) if state else None; t = W.storm_reports(a, a + dt.timedelta(hours=hours), [c] if c else None, kind, lat, lon, radius_km); t = t.sort_values("size", ascending=False, na_position="last") if kind else t
        return {"reports": len(t), "by_kind": t.kind.value_counts().to_dict(), "showing": [{k: (f"{v:%Y-%m-%d %H:%M} UTC" if k == "time" else round(v, 1) if k == "km" else (v or "")[:300] if k == "remark" else v) for k, v in q.items() if v is not None and v == v} for q in t.head(limit).to_dict("records")]}

    @tool()
    def find_storms(site: Annotated[str, Arg(description="NEXRAD station such as KTLX. find_station gives the nearest to a place")], time: Time = None, lat: Lat | None = None, lon: Lon | None = None, picture: Pic = True):
        """Finds the separate storms on one radar, live or past: position, strength, height, which way and how fast each moves, and how strongly the wind turns in it. Give a place to learn which are heading for it and when. A spin of 40 knots or more is a strongly rotating storm, which may or may not hold a tornado: only official warnings say whether people should act."""
        import weather as W
        from weather.storms import arrival, way
        S._pair(lat, lon); vs = W.radar(site, time, 3); t = W.find_storms(vs); l = []
        for i, q in enumerate(t.itertuples(), 1):
            e = {"storm": i, "lat": q.lat, "lon": q.lon, "strongest_dBZ": q.dBZ, "top_km": _r(q.top_km) if q.top_km is not None else None, "core_km2": q.area_km2}
            if q.speed_kt is not None and q.speed_kt == q.speed_kt: e["moving"] = f"{way(q.toward)} at {q.speed_kt:.0f} kt" if q.toward is not None and q.toward == q.toward else "hardly at all"
            if q.spin_kt is not None and q.spin_kt == q.spin_kt: e["rotation"] = {"spin_kt": _r(q.spin_kt), "lat": _r(q.turn_lat), "lon": _r(q.turn_lon), "way": "counterclockwise" if q.turning > 0 else "clockwise"}
            if lat is not None:
                k = arrival(q, lat, lon); e["for_the_place"] = {"closest_in_minutes": k[0], "passing_km_away": k[1]} if k and k[0] <= 240 else "Not heading there"
            l.append(e)
        d = {"radar": t.attrs["site"], "time": t.attrs["time"], "motion_from_minutes": t.attrs["minutes"], "storms": l}
        if not l: d["note"] = "No storm cores of 45 dBZ or more. There may still be lighter rain"
        if not picture or not l: return d
        with empty() as p: W.show(vs[-1]); W.show_storms(t); lo = [x for x in (t.lon.min(), t.lon.max(), lon) if x is not None]; la = [x for x in (t.lat.min(), t.lat.max(), lat) if x is not None]; W.look_box(min(la) - .4, max(la) + .4, min(lo) - .5, max(lo) + .5); return d, Image(data=shot({"panel": p, "view": None, "title": f"Storms seen by {t.attrs['site']}"}), format="png")

    @tool(LOCAL)
    def find_patches(result_id: str, above: float | None = None, below: float | None = None, smallest_km2: Annotated[float, Arg(ge=0)] = 100, limit: Annotated[int, Arg(ge=1, le=50)] = 10):
        """Finds separate areas in any result that pass a limit, largest first: each one's middle, size and extreme value. For cold cloud tops, heavy rain, strong wind, high chances, or the output of calculate."""
        from scipy.ndimage import label
        if above is None and below is None: raise ToolError("Give above, below or both")
        f, _ = S._result(result_id); v = f.values
        with np.errstate(invalid="ignore"): m = np.isfinite(v) & np.isfinite(f.lat) & (v > above if above is not None else True) & (v < below if below is not None else True)
        la, lo = f.lat.astype("f8"), np.degrees(np.unwrap(np.radians(np.nan_to_num(f.lon.astype("f8"))), axis=1)); area = np.abs(np.gradient(la, axis=0) * np.gradient(lo, axis=1) - np.gradient(la, axis=1) * np.gradient(lo, axis=0)) * 111.195 ** 2 * np.cos(np.radians(la)); ids, n = label(m, np.ones((3, 3)))
        if not n: return {"name": f.name, "time": f.time, "patches": 0}
        w = np.where(m, np.nan_to_num(area), 0); size = np.bincount(ids.ravel(), w.ravel(), n + 1); size[0] = 0; o = [i for i in np.argsort(-size) if size[i] >= smallest_km2 and i]; out = []
        for i in o[:limit]:
            k = ids == i; q = np.where(k, v, np.nan); p = np.unravel_index(np.nanargmin(q) if above is None else np.nanargmax(q), q.shape); s = w[k].sum(); out.append({"lat": _r((la[k] * w[k]).sum() / s), "lon": _r(((lo[k] * w[k]).sum() / s + 180) % 360 - 180), "area_km2": _r(s, 3), "extreme": {"value": _r(v[p]), "lat": _r(la[p]), "lon": _r((lo[p] + 180) % 360 - 180)}, "average": _r(np.nanmean(q))})
        return {"name": f.name, "time": f.time, "unit": f.unit, "patches": len(o), "total_area_km2": _r(size[o].sum(), 3), "largest": out}

    @tool()
    def tropical_storms_now():
        """Every tropical storm and hurricane the US National Hurricane Center is following right now, with position, strength and movement. The id works as `storm` in the hurricane tools."""
        from weather.obs import _get
        x = json.loads(_get("https://www.nhc.noaa.gov/CurrentStorms.json", 25)).get("activeStorms", []); kinds = {"HU": "Hurricane", "TS": "Tropical storm", "TD": "Tropical depression", "MH": "Major hurricane", "PTC": "Post-tropical cyclone", "STS": "Subtropical storm", "STD": "Subtropical depression"}
        return {"checked": f"{dt.datetime.now(UTC):%Y-%m-%d %H:%M} UTC", "covers": "Atlantic, East and Central Pacific", "storms": [{"id": s["id"].upper(), "name": s["name"], "kind": kinds.get(s.get("classification"), s.get("classification")), "wind_kt": s.get("intensity"), "pressure_hPa": s.get("pressure"), "lat": s.get("latitudeNumeric"), "lon": s.get("longitudeNumeric"), "moving_toward_degrees": s.get("movementDir"), "moving_mph": s.get("movementSpeed"), "updated": s.get("lastUpdate"), "advisory": (s.get("publicAdvisory") or {}).get("url")} for s in x]}

    @tool()
    def weather_here(lat: Lat, lon: Lon, hours_ahead: Annotated[int, Arg(ge=12, le=168, description="How far to look ahead. The first call after a new forecast can take half a minute")] = 24):
        """Everything about the weather at one place, in one call: official warnings (US), the nearest airport report, cloud-top temperature from satellite, the nearest radar's rain, lightning close by, and the range of 31 forecasts. Start here for 'what is the weather in ...' questions, then use the single tools for detail. Parts with no data say so."""
        import weather as W
        from pyproj import Geod
        G = Geod(ellps="WGS84"); lo = (lon + 180) % 360 - 180; way = lambda a: ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"][int(((a % 360) + 22.5) // 45) % 8]
        def warn(): return [{k: a[k] for k in ("event", "severity", "headline", "ends")} for a in W.official_warnings(lat=lat, lon=lo)]
        def report():
            t = W.stations(); a, _, d = G.inv(np.full(len(t), lo), np.full(len(t), lat), t.lon.to_numpy(), t.lat.to_numpy()); d = np.where(np.isfinite(d) & t.temperature.notna(), d, np.inf); i = int(np.argmin(d)); r = t.iloc[i]
            if d[i] > 300e3: return "No airport reports within 300 km"
            return {"station": r.id, "km_away": round(d[i] / 1000), "time": f"{r.time:%Y-%m-%d %H:%M} UTC", "temperature_C": _r(r.temperature), "dewpoint_C": _r(r.dewpoint), "wind_from_degrees": _r(r.direction), "wind_kt": _r(r.speed), "pressure_hPa": _r(r.pressure), "weather": r.weather or None, "report": r.report}
        def clouds():
            f = W.himawari(13, detail="standard", south=max(-80, lat - 4), north=min(80, lat + 4)) if 75 < lo or lo < -170 else W.goes(13, "fulldisk" if not (20 < lat < 48 and -120 < lo < -66) else "conus", satellite="west" if lo < -115 else "east") if lo < -20 else None
            if f is None: return "No live satellite covers this place"
            r, c = f.nearest(lat, lo)
            if not S._near_one(f, r, c, lat, lo): return "Outside this satellite's view"
            k = S._near(f, lat, lo, 50); return {"satellite": f.name, "time": f.time, "cloud_top_or_ground_K": _r(f.values[r, c]), "coldest_within_50_km_K": _r(np.nanmin(f.values[k])) if np.isfinite(f.values[k]).any() else None, "hint": "Below 220 K means tall storm clouds; within a few degrees of the ground temperature means clear sky or low cloud"}
        def rain():
            from weather.nexrad import SITES
            s = min(SITES.values(), key=lambda q: G.inv(q["lon"], q["lat"], lo, lat)[2]); far = G.inv(s["lon"], s["lat"], lo, lat)[2] / 1000
            if far > 250: return "No weather radar within 250 km"
            v = W.radar(s["id"]); f = v.composite(size=min(300, far + 110), step=1.0); k = S._near(f, lat, lo, 100) & np.isfinite(f.values); z = np.where(k, f.values, np.nan); here = S._near(f, lat, lo, 5) & np.isfinite(f.values); d = {"radar": s["id"], "time": v.time, "strongest_within_5_km_dBZ": _r(np.nanmax(np.where(here, f.values, np.nan))) if here.any() else None, "hint": "20 is light rain, 40 heavy, 55 and over suggests hail. Nothing at 5 to 15 may be insects or ground"}; wet = k & (f.values >= 20)
            if wet.any(): a, _, m = G.inv(np.full(wet.sum(), lo), np.full(wet.sum(), lat), f.lon[wet], f.lat[wet]); i = int(m.argmin()); d["nearest_rain"] = {"km": round(m[i] / 1000), "direction": way(a[i]), "dBZ": _r(f.values[wet][i])}; j = int(np.argmax(f.values[wet])); d["strongest_within_100_km"] = {"dBZ": _r(f.values[wet][j]), "km": round(m[j] / 1000), "direction": way(a[j])}
            else: d["nearest_rain"] = "None within 100 km"
            return d
        def flashes():
            if not (-55 < lat < 55 and -165 < lo < -25): return "Outside the lightning mappers' view"
            f = W.lightning(minutes=15, satellite="west" if lo < -115 else "east"); d = G.inv(np.full(len(f), lo), np.full(len(f), lat), f.lon.to_numpy(), f.lat.to_numpy())[2] / 1000; return {"until": f.attrs["end"], "flashes_within_50_km_in_15_minutes": int((d < 50).sum()), "closest_km": round(float(d.min())) if len(d) else None}
        def ahead():
            e = [W.ensemble("surface temperature", time=h) for h in range(6, hours_ahead + 1, 6 if hours_ahead <= 72 else 12)]; t = np.array([x.at(lat, lo) for x in e]) - 273.15; hi, lw = t.max(0), t.min(0); d = {"run": e[0].run, "until": e[-1].time, "warmest_C": {"likely": _r(hi.mean(), 3), "range": [_r(hi.min(), 3), _r(hi.max(), 3)]}, "coldest_C": {"likely": _r(lw.mean(), 3), "range": [_r(lw.min(), 3), _r(lw.max(), 3)]}, "rain": []}
            for h in range(24, max(24, hours_ahead) + 1, 24): q = W.ensemble("rain", time=h); v = q.at(lat, lo); d["rain"].append({"24_hours_to": q.time, "chance_over_1_mm_percent": round(100 * float((v > 1).mean())), "likely_mm": _r(np.median(v), 2), "highest_mm": _r(v.max(), 2)})
            return d
        jobs = {"warnings": warn, "airport_report": report, "satellite": clouds, "radar": rain, "lightning": flashes, "forecast_from_31_runs": ahead}; out = {"lat": lat, "lon": lo, "asked": f"{dt.datetime.now(UTC):%Y-%m-%d %H:%M} UTC"}
        def safe(f):
            try: return f()
            except Exception as e: return f"Not available: {e}"[:300]
        with ThreadPoolExecutor(6) as ex: got = {k: ex.submit(safe, f) for k, f in jobs.items()}; out.update({k: v.result() for k, v in got.items()})
        if isinstance(out["warnings"], str): out["warnings"] = "Not available here. Official warnings are only known for the United States"
        return out

    # ---------- time
    @tool()
    def satellite_loop(band: Annotated[int, Arg(ge=1, le=16)] = 13, lat: Lat | None = None, lon: Lon | None = None, time: Annotated[str | None, Arg(description="When the loop ends, UTC. Leave out for now")] = None, frames: Annotated[int, Arg(ge=2, le=24)] = 8, minutes_apart: Annotated[int, Arg(ge=1, le=180)] = 15, satellite: Literal["east", "west", "himawari"] = "east", area: Literal["conus", "fulldisk", "meso1", "meso2"] = "conus", detail: Literal["quick", "standard", "full"] = "standard", radius_km: Annotated[float, Arg(gt=1, le=1000, description="For the coldest and warmest values near the place")] = 50):
        """Several satellite images in a row, live or past, with how the value at a place changes: quickly falling cloud-top temperatures mean a growing storm. Give the result_ids to make_map for a moving map. Himawari needs steps of 10 minutes and ignores area."""
        import weather as W
        S._pair(lat, lon)
        if satellite == "himawari":
            if minutes_apart % 10: raise ToolError("Himawari images are 10 minutes apart")
            fs = W.himawari(band, time, detail, frames, minutes_apart, *((max(-90, lat - 10), min(90, lat + 10)) if lat is not None else ()))
        else: fs = W.goes(band, area, frames=frames, detail=detail, satellite=satellite, time=time or f"{dt.datetime.now(UTC) - dt.timedelta(minutes=12):%Y-%m-%d %H:%M}", step=minutes_apart)
        ids = [S._keep(f) for f in fs]; d = {"name": fs[-1].name, "unit": fs[-1].unit, "results": ids, "times": [f.time for f in fs]}
        if lat is not None:
            at = []
            for f in fs: r, c = f.nearest(lat, lon); k = S._near(f, lat, lon, radius_km) & np.isfinite(f.values); at.append({"time": f.time, "here": _r(f.values[r, c]) if S._near_one(f, r, c, lat, lon) else None, "lowest_near": _r(f.values[k].min()) if k.any() else None, "highest_near": _r(f.values[k].max()) if k.any() else None})
            d["at_place"] = at; q = [a["lowest_near"] for a in at]
            if None not in (q[0], q[-1]): d["change_of_lowest_per_hour"] = _r((q[-1] - q[0]) / max(1e-6, (S_when(fs[-1].time) - S_when(fs[0].time)).total_seconds() / 3600), 3)
        return d

    from weather.nexrad import _when as S_when

    @tool()
    def radar_loop(site: Annotated[str, Arg(description="NEXRAD station such as KTLX")], lat: Lat | None = None, lon: Lon | None = None, time: Annotated[str | None, Arg(description="When the loop ends, UTC. Leave out for now")] = None, frames: Annotated[int, Arg(ge=2, le=24)] = 8, product: Literal["reflectivity", "velocity", "unfolded", "width", "zdr", "correlation", "phase", "composite"] = "reflectivity", tilt: Annotated[int, Arg(ge=0, le=20)] = 0, radius_km: Annotated[float, Arg(gt=1, le=300)] = 30):
        """The last several scans of one radar, live or back to 1991, with the strongest value near a place in each. Give the result_ids to make_map for a moving map."""
        import weather as W
        S._pair(lat, lon); vs = W.radar(site, time, frames); fs = [v.composite() if product == "composite" else v.get(product, tilt) for v in vs]; ids = [S._keep(f) for f in fs]; d = {"station": vs[-1].site, "product": product, "unit": fs[-1].unit, "results": ids, "times": [f.time for f in fs]}
        if lat is not None: d["highest_near"] = [{"time": f.time, "value": _r(f.values[k].max()) if k.any() else None} for f in fs for k in [S._near(f, lat, lon, radius_km) & np.isfinite(f.values)]]
        return d

    @tool()
    async def hurricane_history(storm: Annotated[str, Arg(description="Official storm, such as AL092022 (Ian)")], ctx: Context, start: Time = None, end: Time = None, hours: Annotated[float, Arg(ge=1, le=24, description="Time between estimates")] = 6, strength: Annotated[bool, Arg(description="Also estimate strength from satellite images. Needs a McIDAS-V build and 5 to 15 seconds for each time")] = False):
        """A hurricane's official track and winds, and if asked, ADT strength estimates that follow it through time, each building on the last. At most 40 estimates in one call."""
        import anyio
        import weather as W
        from weather.render import chart_png
        def track():
            t = W.storm_track(storm); m = np.ones(len(t), bool)
            if start: m &= (t.time >= S_when(start)).to_numpy()
            if end: m &= (t.time <= S_when(end)).to_numpy()
            return t, t[m]
        t, q = await anyio.to_thread.run_sync(track)
        if not len(q): raise ToolError(f"The track runs from {t.time.iloc[0]:%Y-%m-%d %H:%M} to {t.time.iloc[-1]:%Y-%m-%d %H:%M} UTC")
        p = t.loc[t.wind.idxmax()]; d = {"storm": t.attrs["storm"], "name": t.attrs["name"], "strongest": {"time": f"{p.time:%Y-%m-%d %H:%M} UTC", "wind_kt": _r(p.wind), "pressure_hPa": _r(p.pressure), "lat": _r(p.lat), "lon": _r(p.lon), "category": W.dvorak.category(p.wind)}, "official_track": [{"time": f"{r.time:%Y-%m-%d %H:%M}", "lat": _r(r.lat), "lon": _r(r.lon), "wind_kt": _r(r.wind), "pressure_hPa": _r(r.pressure), "status": r.status} for r in q.itertuples()]}
        if not strength: return d
        a, b = (S_when(x) if x else y.to_pydatetime() for x, y in ((start, q.time.iloc[0]), (end, q.time.iloc[-1]))); n = int((b - a).total_seconds() // (hours * 3600)) + 1
        if n > 40: raise ToolError(f"That is {n} estimates, and 40 is the most in one call. Use more hours between them, or a shorter span")
        def follow():
            done = [0]
            def tick(_): done[0] += 1; anyio.from_thread.run(ctx.report_progress, done[0], n, f"{done[0]} of {n} images")
            return W.dvorak.analyze_storm(storm, a, b, hours, progress=tick)
        e = await anyio.to_thread.run_sync(follow); d["estimates"] = [{"time": f"{r.time:%Y-%m-%d %H:%M}", "wind_kt": _r(r.wind), "pressure_hPa": _r(r.pressure), "CI": _r(r.ci), "pattern": r.scene, "official_wind_kt": _r(r.official_wind)} for r in e.itertuples()]; d["left_out"] = e.attrs["missed"]
        import weather.session as Z; keep, got = Z._chart, []
        Z._chart = got.append
        try: W.plot_storm(e)
        finally: Z._chart = keep
        return d, Image(data=chart_png(got[0]), format="png")

    # ---------- sums
    @tool(LOCAL)
    def calculate(formula: Annotated[str, Arg(description="Such as 'a - b', 'where(a < 220, b)', '(a - b) / (a + b)', 'smooth(hypot(u, v), 3)' or '(a < 235) & (b > 40)'. Comparisons give 1 and 0")], inputs: Annotated[dict[str, str], Arg(description="Names in the formula and the result_ids they stand for: {'a': 'r1', 'b': 'r4'}")], name: Annotated[str | None, Arg(max_length=100)] = None, unit: str | None = None, lat: Lat | None = None, lon: Lon | None = None, radius_km: Near = 500, picture: Pic = True):
        """Works out any formula on earlier results, even from different instruments: the others are first brought to the pixels of the first one. So radar can be masked by cloud temperature, or a forecast subtracted from what the satellite saw."""
        S._pair(lat, lon)
        if not inputs or len(inputs) > 8 or any(not re.fullmatch(r"[A-Za-z]\w{0,20}", k) for k in inputs): raise ToolError("inputs needs 1 to 8 simple names, such as {'a': 'r1'}")
        fs = {k: S._result(v)[0] for k, v in inputs.items()}; first = next(iter(fs.values())); v = np.asarray(evaluate(formula, {k: onto(f, first) for k, f in fs.items()}), "f4")
        if v.shape != first.shape: raise ToolError("The formula gives a single number. Use at least one input in it")
        miss = np.any([~np.isfinite(onto(f, first)) for f in fs.values()], 0) if v.size and set(np.unique(v[np.isfinite(v)])[:3]) <= {0.0, 1.0} else np.zeros(v.shape, bool); g = first.like(np.where(miss, np.nan, v), name or formula, unit); ts = {f.time for f in fs.values()}
        return S._answer(g, picture, lat, lon, radius_km if lat is not None else None, note=None if len(ts) < 2 else f"These inputs are from different times: {', '.join(sorted(map(str, ts)))}")

    @tool(LOCAL)
    def kept_results():
        """Lists the results and maps from earlier calls that can still be used."""
        return {"results": [{"result_id": k, "name": f.name, "time": f.time, "unit": f.unit, "size": list(f.shape[::-1])} for k, (f, _) in S.RESULTS.items()], "maps": [{"map_id": k, "layers": [l.name for l in m["panel"].layers]} for k, m in MAPS.items()]}

    # ---------- maps
    @tool()
    def make_map(layers: Annotated[list[MapLayer], Arg(min_length=1, max_length=12, description="Bottom first")], view: View | None = None, title: Annotated[str | None, Arg(max_length=120)] = None, onto_map: Annotated[str | None, Arg(description="Start from an earlier map_id and add to it")] = None, picture: Pic = True):
        """Makes one map from many layers: images, contours, wind, fronts, lightning, stations, tracks, your own drawings, and 3-D storms, surfaces, air paths and slices. Fetch images first and refer to them by result_id; the other layers fetch themselves. Then save_map keeps it, and open_in_studio puts it in front of the user."""
        import weather as W
        from weather.session import Panel, S as state, panels
        keep, act = list(panels), state["active"]; p = Panel(); p.layers = list(the_map(onto_map)["panel"].layers) if onto_map else []; panels.append(p); state["active"] = p
        try:
            said = [put(l, S) for l in layers]; v = view or (the_map(onto_map)["view"] if onto_map else None)
            if v: s, n, w, e = _box(v.lat, v.lon, v.radius_km); W.look_box(s, n, w, e)
            m = {"panel": p, "view": v, "title": title or (the_map(onto_map)["title"] if onto_map else None)}; pic = Image(data=shot(m), format="png") if picture else None
        finally: panels[:] = keep; state["active"] = act
        COUNT[0] += 1; k = f"m{COUNT[0]}"; MAPS[k] = m
        while len(MAPS) > 12: MAPS.pop(next(iter(MAPS)))
        f = max(len(l._s["frames"]) for l in p.layers); return {"map_id": k, "title": m["title"], "layers": said, "frames": f, **({"note": "The picture shows the last frame. Save it as .gif, or open it in Studio, to see it move"} if f > 1 else {})}, pic

    def free(name, ends):
        n = re.sub(r"[^\w.-]+", "_", Path(name.replace("\\", "/")).name).lstrip("."); p = S.OUT / n; i = 1
        if p.suffix.lower() not in ends: raise ToolError(f"The name needs to end in {', '.join(ends)}")
        S.OUT.mkdir(exist_ok=True)
        while p.exists(): i += 1; p = S.OUT / f"{Path(n).stem}_{i}{Path(n).suffix}"
        return p

    def project(m, p):
        from weather.project import save_project
        from weather.session import S as state, panels
        keep, act = list(panels), state["active"]; panels[:] = [m["panel"]]; state["active"] = m["panel"]; v = m["view"]
        if v: k = math.cos(math.radians(v.lat)); m["panel"].view = {"n": 1, "lat": v.lat, "lon": v.lon, "zoom": float(np.clip(math.log2(1000 * 360 * 111.2 * k / (512 * 2 * v.radius_km)), 0, 14)), "tilt": float(v.tilt or (55 if any(l._s.get("box") for l in m["panel"].layers) else 0)), "turn": float(v.turn or 0)}
        try: return save_project(p)
        finally: panels[:] = keep; state["active"] = act

    @tool(SAVES)
    def save_map(map_id: str, name: Annotated[str, Arg(max_length=120, description="Ending in .png (a picture), .gif (a moving loop) or .weather (a project that opens in Weather Studio with every layer and its data)")], width: Annotated[int, Arg(ge=200, le=4000)] = 1400, height: Annotated[int, Arg(ge=200, le=4000)] = 900):
        """Saves a map from make_map in Studio's exports folder and returns the full path. Never overwrites."""
        m = the_map(map_id); p = free(name, (".png", ".gif", ".weather"))
        if p.suffix.lower() == ".weather": project(m, p)
        else: p.write_bytes(shot(m, width, height, p.suffix.lower() == ".gif"))
        return {"saved": str(p), "bytes": p.stat().st_size}

    @tool(SAVES)
    def open_in_studio(map_id: str):
        """Puts a map from make_map on the user's screen, as a new map in their running Weather Studio, where they can zoom, play and change it. What they already have open stays. Use it when the user wants to see or work with a map themselves."""
        m = the_map(map_id); p = free(f"from_agent_{map_id}.weather", (".weather",)); project(m, p)
        try: studio(f"open_project({str(p)!r}, add=True)")
        except ConnectionError: raise ToolError(f"Weather Studio is not running. Ask the user to start it with ./studio.sh. The map is already saved at {p}, which Studio can open") from None
        return {"opened": True, "project": str(p), "note": "It is a new map in the user's Studio. They can save it or close it"}

    @tool(LOCAL)
    def look_at_studio(picture: Pic = True):
        """Sees what the user has on the maps in their running Weather Studio: every layer, with its data as a result_id, and each map as a map_id. Use it when they say 'this map', 'what I have open' or 'what am I looking at'. It reads maps only, never their notebook, and changes nothing."""
        import tempfile
        import weather as W
        from weather.session import S as state, panels
        with tempfile.TemporaryDirectory(prefix="studio-look") as t:
            p = Path(t) / "now.weather"
            try: n = studio(f"print('maps', len(panels)); panels and save_project({str(p)!r}, _page=False)")
            except ConnectionError: raise ToolError("Weather Studio is not running, so there is nothing to look at. The user can start it with ./studio.sh") from None
            if not p.exists(): return {"maps": [], "note": "Studio is running, with no maps open"}
            keep, act = list(panels), state["active"]
            try: W.open_project(p, add=True); new = [q for q in panels if q not in keep]; on = state["active"]
            finally: panels[:] = keep; state["active"] = act
        out, pics = [], []
        for q in new:
            v = q.view or {}; w = View(lat=float(np.clip(v["lat"], -85, 85)), lon=float((v["lon"] + 180) % 360 - 180), radius_km=float(np.clip(1000 * 360 * 111.2 * max(.1, math.cos(math.radians(v["lat"]))) / (1024 * 2 ** v["zoom"]), 3, 8000)), tilt=min(80.0, v.get("tilt") or 0) or None, turn=v.get("turn")) if "zoom" in v else None
            COUNT[0] += 1; k = f"m{COUNT[0]}"; MAPS[k] = {"panel": q, "view": w, "title": None}; ls = []
            for l in q.layers:
                e = {"name": l.name, "kind": l._s["kind"], "showing": l._s["visible"], "unit": l._s.get("unit")}
                if l.fields and l._s["kind"] == "image": ids = [S._keep(f, **({"hide": l._s["hide"]} if l._s.get("hide") is not None else {})) for f in l.fields]; e.update(**({"result_id": ids[0]} if len(ids) == 1 else {"results": ids}), time=l.fields[-1].time, color_table=l._s.get("cmap"), range=l._s.get("range"))
                ls.append(e)
            out.append({"map_id": k, "active": q is on, "center": {"lat": _r(w.lat), "lon": _r(w.lon), "radius_km": _r(w.radius_km, 3)} if w else None, "layers": ls})
            if picture and q.layers and (q is on or len(new) == 1): pics.append(Image(data=shot(MAPS[k]), format="png"))
        while len(MAPS) > 12: MAPS.pop(next(iter(MAPS)))
        return ({"maps": out}, *pics)

    # ---------- things to read, and ready-made requests
    app = S.app

    @app.resource("weather://color-tables", name="Color tables", mime_type="application/json", description="Names of every built-in color table, by group")
    def color_tables():
        from weather.session import TABLES
        g = {}
        for t in TABLES.values(): g.setdefault(t["cat"].replace(">", " / "), []).append(t["name"])
        return json.dumps({**g, "Others": "Any matplotlib name works too, such as turbo, viridis, RdBu_r, magma or gray"}, ensure_ascii=False)

    @app.resource("weather://examples", name="Examples in Python", mime_type="application/json", description="The gallery: what each example shows and its code, for users who want to do it themselves in Studio")
    def gallery(): return json.dumps([{k: e[k] for k in ("group", "name", "about", "code")} for e in json.loads((S.ROOT / "studio" / "data" / "examples.json").read_text())], ensure_ascii=False)

    @app.resource("weather://coverage", name="What Weather Studio can and cannot do", mime_type="text/markdown")
    def coverage(): return (S.ROOT / "COVERAGE.md").read_text()

    @app.prompt(title="Weather briefing", description="What is happening at a place, how sure the forecast is, and what to watch")
    def weather_briefing(place: str) -> str:
        return f"Give me a weather briefing for {place}. Find the place, then use weather_here, and official_forecast and severe_outlook if it is in the United States. If anything is going on (warnings, rain, lightning, tall clouds), look closer with find_storms, radar_loop or satellite_loop and make one map with make_map that shows it, with official fronts if it is in North America. Say what is measured, what is forecast and how sure the 31 forecasts are. Give times in UTC and local time. Put official warnings first and word for word."

    @app.prompt(title="Look back at a storm", description="A case study of past weather, with maps and numbers")
    def storm_case_study(event: str, when: str = "") -> str:
        return f"Make a short case study of {event}{', ' + when if when else ''}. Work out the place and the time in UTC. Use radar (reflectivity and unfolded velocity), a vertical slice or a 3-D view of the strongest storm, satellite images before and after, lightning if it was after 2018, the nearest balloon sounding before it, the fronts of the day, the warnings in force then, and the storm reports from people on the ground. Make two or three maps with make_map. Explain what the numbers show, and what they cannot show."

    @app.prompt(title="Hurricane report", description="Track, strength and structure of one hurricane")
    def hurricane_report(storm: str) -> str:
        return f"Report on the hurricane {storm}. If it is active, find its id with tropical_storms_now. Use hurricane_history for the track, hurricane_strength at its strongest, and a map with the storm's infrared image, its track and the lightning around it. Compare the satellite estimate with the official wind. This is for understanding only: send people to the National Hurricane Center for warnings."
