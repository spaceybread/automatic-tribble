"""Agent tools that combine things: places, warnings, formulas, maps, loops and handing over to Studio. Nothing is fetched."""
import asyncio, json, os, re, subprocess, sys, threading
from pathlib import Path
import numpy as np
import pytest
from mcp import Client
import weather as W
from weather.engine import spawn
from studio import agent_maps as M, mcp_server as A
from test_mcp import call

la, lo = np.meshgrid(np.linspace(45, 30, 150), np.linspace(-105, -85, 200), indexing="ij")


def field(v=None, name="Cloud", unit="K", t="2024-05-06T00:00:00Z", at=(la, lo)): return W.Field(250 - 50 * np.exp(-((at[0] - 38) ** 2 + (at[1] + 95) ** 2) / 8) if v is None else v, *at, name, unit, t)
@pytest.fixture(autouse=True)
def tidy(tmp_path, monkeypatch): monkeypatch.setattr(A, "OUT", tmp_path / "exports"); A.RESULTS.clear(); M.MAPS.clear()
def listed():
    async def go():
        async with Client(A.app) as c: return (await c.list_tools()).tools, (await c.list_prompts()).prompts, (await c.list_resources()).resources, [(await c.read_resource(u)).contents[0].text for u in ("weather://color-tables", "weather://examples", "weather://coverage")], (await c.get_prompt("weather_briefing", {"place": "Madison"})).messages[0].content.text
    return asyncio.run(go())


def test_what_an_agent_sees_first():
    t, p, r, texts, brief = listed(); names = {x.name for x in t}; assert {"find_place", "weather_here", "weather_warnings", "make_map", "calculate", "open_in_studio"} <= names and len(p) == 3 and len(r) == 3 and all(len(x) > 500 for x in texts) and "Madison" in brief; s = json.dumps([x.input_schema for x in t]); assert not re.search(r'"title": "', s) and "title" in next(x for x in t if x.name == "make_map").input_schema["properties"]
    for x in t:
        for w in re.findall(r"\b(?:%s)\b" % "|".join(["combine_results"]), x.description): pytest.fail(f"{x.name} mentions {w}, which is gone")
    for w in re.findall(r"\b[a-z]+_[a-z_]+\b", A.GUIDE + brief): assert w in names | {"result_id"}, w


# ---------- formulas
def test_formulas_give_the_right_numbers():
    a, b = np.array([1., 4, np.nan]), np.array([2., 2, 2]); e = lambda t: M.evaluate(t, {"a": a, "b": b}); assert np.allclose(e("sqrt(a) * b - 1 / 2"), [1.5, 3.5, np.nan], equal_nan=True) and np.allclose(e("where((a > 2) & (b < 3), a, -b ** 2)"), [-4, 4, -4]) and np.allclose(e("clip(a, 2, 3)")[:2], [2, 3]) and e("~(a > 2)").tolist() == [True, False, True]
@pytest.mark.parametrize("bad", ["__import__('os')", "a.values", "a[0]", "(lambda: 1)()", "open('x')", "[x for x in a]", "a if b else a", "'text'", "a ** 900", "a ** b", "c + 1", "a +", "smooth(a, 0)", "f'{a}'", "a" + "+a" * 600, "sqrt(a, b, a, b)", "(a := 1)"])
def test_formulas_can_do_nothing_else(bad):
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError): M.evaluate(bad, {"a": np.ones(3), "b": np.ones(3)})
def test_inputs_from_different_grids():
    """A coarse field is brought to the pixels of the first input, and left empty where it has no data."""
    g = np.meshgrid(np.linspace(40, 36, 9), np.linspace(-98, -92, 13), indexing="ij"); k, r = A._keep(field()), A._keep(field(g[0] * 10, "Rain", "mm", "2024-05-06T01:00:00Z", g)); x, d, pic = call("calculate", formula="where(c < 230, r)", inputs={"c": k, "r": r}, name="Rain under cold cloud", unit="mm"); assert not x.is_error and pic and "different times" in d["note"]; f = A.RESULTS[d["result_id"]][0]; assert f.shape == (150, 200) and f.at(38, -95) == pytest.approx(380, abs=3) and np.isnan(f.at(38, -101)) and np.isnan(f.at(44, -95))
    assert call("calculate", formula="1 + 1", inputs={"a": k})[0].is_error and "simple names" in call("calculate", formula="a", inputs={"a b": k})[1]


# ---------- maps
def test_one_map_from_many_layers(tmp_path):
    k = A._keep(field()); r, d, pic = call("make_map", layers=[{"add": "result", "result_id": k, "color_table": "gray_r", "low": 200, "high": 250}, {"add": "contours", "result_id": k, "values": [220, 240]}, {"add": "draw", "kind": "cold", "places": [[42, -100], [38, -97], [33, -99]]}, {"add": "points", "places": [[38, -95]], "labels": ["Here"]}], view={"lat": 38, "lon": -95, "radius_km": 600}, title="My storm"); assert not r.is_error and len(pic) == 1 and [x["added"] for x in d["layers"]] == ["result", "contours", "draw", "points"] and d["title"] == "My storm" and not W.panels
    r, e, _ = call("make_map", layers=[{"add": "draw", "kind": "low", "places": [[42, -100]], "text": "1002"}], onto_map=d["map_id"], picture=False); assert len(M.MAPS[e["map_id"]]["panel"].layers) >= 4 and e["map_id"] != d["map_id"]
    for n in ("a.png", "a.weather", "a.png"): s = call("save_map", map_id=d["map_id"], name=n)[1]; assert Path(s["saved"]).exists()
    assert s["saved"].endswith("a_2.png"); W.open_project(tmp_path / "exports" / "a.weather"); assert [l._s["kind"] for l in W.panels[0].layers] == ["image", "contour", "drawing", "points"] and W.panels[0].view["lat"] == 38
def test_a_loop_becomes_a_gif():
    from PIL import Image
    ks = [A._keep(field(la * 0 + 200 + 20 * i, t=f"2024-05-06T0{i}:00:00Z")) for i in range(3)]; d = call("make_map", layers=[{"add": "result", "results": ks, "low": 190, "high": 260}], picture=False)[1]; assert d["frames"] == 3 and "gif" in d["note"]; s = call("save_map", map_id=d["map_id"], name="l.gif", width=300, height=200)[1]; assert Image.open(s["saved"]).n_frames == 3
@pytest.mark.parametrize("layer, word", [({"add": "result"}, "either result_id"), ({"add": "result", "result_id": "r99"}, "no result"), ({"add": "draw", "kind": "cold", "places": [[40, -90]]}, "at least 2"), ({"add": "slice", "places": [[1, 2]]}, "two places"), ({"add": "radar_3d"}, "needs site"), ({"add": "banana"}, "banana|Input should"), ({"add": "points", "places": [[1, 2]], "labels": ["a", "b"]}, "one for each"), ({"add": "points", "places": [[1, 2]], "colour": "red"}, "colour|Extra")])
def test_map_mistakes_are_explained_and_leave_nothing(layer, word): r, d, _ = call("make_map", layers=[layer]); assert r.is_error and re.search(word, d) and not W.panels and not M.MAPS
def test_file_names_stay_in_the_folder(tmp_path): k = A._keep(field()); m = call("make_map", layers=[{"add": "result", "result_id": k}], picture=False)[1]["map_id"]; s = call("save_map", map_id=m, name="../../.ssh/x.png")[1]; assert Path(s["saved"]).parent == tmp_path / "exports"; assert call("save_map", map_id=m, name="x.sh")[0].is_error
def test_results_are_dropped_by_size(monkeypatch):
    big = field(np.zeros((150, 200))); object.__setattr__(big, "values", np.broadcast_to(np.float32(0), (20000, 20000))); ks = [A._keep(big) for _ in range(3)]; assert ks[0] not in A.RESULTS and ks[-1] in A.RESULTS


# ---------- places and warnings
def test_places(monkeypatch):
    from weather import obs; x = {"results": [{"name": "Moore", "admin1": s, "country": "United States", "country_code": "US", "latitude": 35.3, "longitude": -97.5} for s in ("Idaho", "Oklahoma")]}; monkeypatch.setattr(obs, "_get", lambda *a, **k: json.dumps(x).encode())
    for q in ("Moore, Oklahoma", "Moore, OK"): d = call("find_place", name=q)[1]; assert [p["region"] for p in d] == ["Oklahoma"]
    assert len(call("find_place", name="Moore")[1]) == 2
def test_warnings_are_sorted_and_whole(monkeypatch):
    from weather import official as O; asked = []; w = lambda e, v: {"properties": {"event": e, "severity": v, "urgency": "Immediate", "certainty": "Observed", "areaDesc": "Dane", "instruction": "TAKE COVER NOW", "headline": e, "senderName": "NWS"}, "geometry": None}; monkeypatch.setattr(O, "_json", lambda u, **q: asked.append(q) or {"features": [w("Wind Advisory", "Moderate"), w("Tornado Warning", "Extreme")]}); d = call("weather_warnings", state="Wisconsin")[1]; assert d["warnings"][0]["event"] == "Tornado Warning" and d["warnings"][0]["advice"] == "TAKE COVER NOW" and asked[0] == {"area": "WI"}; assert call("weather_warnings")[0].is_error and "not a US state" in call("weather_warnings", state="Bavaria")[1]
    def gone(u, **q): raise OSError("api.weather.gov answered 404. It may be busy")
    monkeypatch.setattr(O, "_json", gone); assert "United States only" in call("weather_warnings", lat=48.8, lon=2.3)[1]
def test_patches(): k = A._keep(field()); d = call("find_patches", result_id=k, below=225)[1]; p = d["largest"][0]; assert d["patches"] == 1 and p["lat"] == pytest.approx(38, abs=.1) and p["lon"] == pytest.approx(-95, abs=.1) and p["extreme"]["value"] == pytest.approx(200, abs=1); r = np.sqrt(8 * np.log(2)); assert p["area_km2"] == pytest.approx(np.pi * r ** 2 * 111.2 ** 2 * np.cos(np.radians(38)), rel=.05); assert call("find_patches", result_id=k, below=100)[1]["patches"] == 0 and call("find_patches", result_id=k)[0].is_error
def test_storms_for_a_place(monkeypatch):
    from test_storms import scan; v = [scan([(40, 30, 62, 14)], "2020-01-01T00:00:00Z"), scan([(55, 30, 62, 14)], "2020-01-01T00:15:00Z")]; monkeypatch.setattr(W, "radar", lambda *a, **k: v); r, d, pic = call("find_storms", site="KTLX", lat=35.27, lon=-96.0); assert not r.is_error and pic and d["storms"][0]["moving"].startswith("east at") and 25 < d["storms"][0]["for_the_place"]["closest_in_minutes"] < 50 and not W.panels
def test_one_place_survives_missing_parts(monkeypatch):
    import pandas as pd; down = lambda *a, **k: (_ for _ in ()).throw(OSError("down")); monkeypatch.setattr("weather.obs._get", down)
    for n in ("goes", "radar", "lightning", "ensemble"): monkeypatch.setattr(W, n, down)
    monkeypatch.setattr(W, "stations", lambda: pd.DataFrame({"id": ["KBAD", "KMSN"], "time": pd.to_datetime(["2024-05-06", "2024-05-06"], utc=True), "lat": [np.nan, 43.1], "lon": [-89., -89.3], "temperature": [1., 20.], "dewpoint": [1., 10.], "direction": [np.nan, np.nan], "speed": [5., 5.], "pressure": [np.nan, np.nan], "weather": ["", "-RA"], "report": ["x", "y"]})); r, d, _ = call("weather_here", lat=43.07, lon=-89.4); assert not r.is_error and d["airport_report"]["station"] == "KMSN" and d["airport_report"]["pressure_hPa"] is None and "down" in d["radar"] and "Not available" in d["warnings"]


def test_hurricane_history(monkeypatch):
    from weather import dvorak; from test_hurricanes import DECK; monkeypatch.setattr(dvorak, "_deck", lambda s: DECK); d = call("hurricane_history", storm="AL092022", start="2022-09-26 05:00")[1]; assert d["name"] == "Ian" and len(d["official_track"]) == 2 and d["strongest"]["category"] == "Category 3"; assert "40 is the most" in call("hurricane_history", storm="AL092022", strength=True, hours=1, start="2022-09-25 00:00", end="2022-09-27 00:00")[1]
def test_progress_is_reported(monkeypatch):
    import pandas as pd; from weather import dvorak; from test_hurricanes import DECK; monkeypatch.setattr(dvorak, "_deck", lambda s: DECK); said = []
    def follow(storm, a, b, h, progress): [progress(None) for _ in range(3)]; q = pd.DataFrame({"time": pd.to_datetime(["2022-09-26 00:00", "2022-09-26 06:00"], utc=True), "wind": [60., 80], "pressure": [990., 980], "ci": [4., 5], "scene": ["Eye"] * 2, "official_wind": [60., 80]}); q.attrs["missed"] = []; return q
    monkeypatch.setattr(dvorak, "analyze_storm", follow)
    async def hear(done, total, message): said.append((done, total))
    async def go():
        async with Client(A.app) as c: return await c.call_tool("hurricane_history", {"storm": "AL092022", "strength": True}, progress_callback=hear)
    r = asyncio.run(go()); assert not r.is_error and [x[0] for x in said] == [1, 2, 3] and said[0][1] == 3 and any(x.type == "image" for x in r.content)


# ---------- handing over
def test_studio_not_running(monkeypatch): monkeypatch.setenv("STUDIO_PORT", "9"); (W.engine.RUN / "token").parent.mkdir(parents=True, exist_ok=True); (W.engine.RUN / "token").write_text("x"); k = A._keep(field()); m = call("make_map", layers=[{"add": "result", "result_id": k}], picture=False)[1]["map_id"]; r, d, _ = call("open_in_studio", map_id=m); (W.engine.RUN / "token").unlink(); assert r.is_error and "not running" in d and "already saved" in d
def test_a_map_lands_in_a_running_studio(tmp_path, monkeypatch):
    """The whole way: a real Studio, its kernel, and the agent's map in its session."""
    import socket, time; from websockets.sync.client import connect
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    run = tmp_path / "run"; p = spawn([sys.executable, "-m", "studio.server"], env={**os.environ, "PYTHONPATH": str(A.ROOT), "STUDIO_PORT": str(port), "STUDIO_RUN": str(run), "STUDIO_NOTEBOOKS": str(tmp_path / "books"), "PYTHONUNBUFFERED": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        while "Weather Studio:" not in (line := p.stdout.readline()): assert line or p.poll() is None, "Studio did not start"
        threading.Thread(target=p.stdout.read, daemon=True).start(); monkeypatch.setenv("STUDIO_PORT", str(port)); monkeypatch.setattr(W.engine, "RUN", run); k = A._keep(field()); m = call("make_map", layers=[{"add": "result", "result_id": k}], view={"lat": 38, "lon": -95}, picture=False)[1]["map_id"]; r, d, _ = call("open_in_studio", map_id=m); assert not r.is_error, d
        with connect(f"ws://127.0.0.1:{port}/api/ws") as ws:
            ws.send((run / "token").read_text()); end = time.time() + 20
            while (q := json.loads(ws.recv(timeout=20)))["type"] != "session" or not q["state"]["panels"]: assert time.time() < end
        assert q["state"]["panels"][0]["layers"][0]["name"] == "Cloud" and q["state"]["panels"][0]["view"]["lat"] == 38
        # and back again: the agent sees what is on the screen, with its data
        M.MAPS.clear(); A.RESULTS.clear(); r, d, pic = call("look_at_studio"); assert not r.is_error and len(pic) == 1 and d["maps"][0]["layers"][0]["name"] == "Cloud" and d["maps"][0]["center"]["lat"] == 38; f = A.RESULTS[d["maps"][0]["layers"][0]["result_id"]][0]; assert f.at(38, -95) == pytest.approx(200, abs=1) and d["maps"][0]["map_id"] in M.MAPS and not W.panels
    finally: p.terminate(); p.wait(20)


def test_programs_still_start_after_map_geometry_in_threads():
    """PROJ used in a finished thread breaks starting programs the usual way, which is how the data engine once failed for agents."""
    code = """
import subprocess, sys, threading
from pyproj import Proj
from weather.engine import spawn
for _ in range(4): t = threading.Thread(target=lambda: Proj(proj='aeqd', lat_0=1, lon_0=2)(3, 4)); t.start(); t.join()
p = spawn([sys.executable, '-c', 'print(5)'], stdout=subprocess.PIPE, text=True); print(p.communicate()[0].strip(), p.returncode)
"""
    r = spawn([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONPATH": str(A.ROOT)}); assert r.communicate()[0].split()[-2:] == ["5", "0"]
