"""The agent tools, through a real MCP client in memory. No internet needed."""
import asyncio, base64, json
import numpy as np
import pytest
from mcp import Client
from weather import Field
from studio import mcp_server as A


def call(tool, /, **k):
    async def go():
        async with Client(A.app) as c: return await c.call_tool(tool, k)
    r = asyncio.run(go()); text = [x.text for x in r.content if x.type == "text"]; return r, (json.loads(text[0]) if text and not r.is_error else text[0] if text else None), [x for x in r.content if x.type == "image"]


@pytest.fixture
def spot(tmp_path, monkeypatch):
    """A field that is 280 K with one 200 K square, about 111 by 84 km, at 43 N 89 W."""
    la, lo = np.meshgrid(np.linspace(48, 38, 201), np.linspace(-94, -84, 201), indexing="ij"); v = np.full(la.shape, 280.0); v[(abs(la - 43) < .5) & (abs(lo + 89) < .5)] = 200
    monkeypatch.setattr(A, "OUT", tmp_path / "exports"); A.RESULTS.clear(); return A._keep(Field(v, la, lo, "Test", "K", "2020-01-01T00:00:00Z"))


def test_every_tool_explains_itself():
    async def go():
        async with Client(A.app) as c: return (await c.list_tools()).tools
    t = asyncio.run(go()); assert len(t) >= 17 and all(x.description and len(x.description) > 40 for x in t) and "run_python" not in {x.name for x in t}
def test_sampling(spot):
    _, d, _ = call("sample_result", result_id=spot, points=[[43, -89], [46, -92], [0, 0]], below=220); assert [p["value"] for p in d["points"]] == [200, 280, None]
    assert d["limit"]["separate_patches"] == 1 and d["limit"]["area_km2"] == pytest.approx(19 * 19 * 5.56 * 4.07, rel=.03)
def test_statistics_near_a_place(spot):
    _, d, _ = call("sample_result", result_id=spot, lat=46, lon=-92, radius_km=50); assert d["statistics"]["lowest"]["value"] == 280
def test_combining(spot):
    _, d, im = call("calculate", formula="a - b", inputs={"a": spot, "b": spot}); assert d["statistics"]["mean"] == 0 and d["result_id"] != spot and base64.b64decode(im[0].data)[:4] == b"\x89PNG"
def test_drawing(spot): _, d, im = call("draw_result", result_id=spot, lat=43, lon=-89, radius_km=200, marks=[{"lat": 43, "lon": -89, "name": "x"}], contours_from=spot); assert len(im) == 1
@pytest.mark.parametrize("n", ["a.nc", "b.kmz", "c.png"])
def test_saving_stays_in_exports_and_never_overwrites(spot, n):
    for want in (n, n.replace(".", "_2.")):
        _, d, _ = call("save_result", result_id=spot, name="../../" + n); p = A.Path(d["saved"]); assert p.name == want and p.parent == A.OUT.resolve() and p.stat().st_size == d["bytes"]
def test_mistakes_are_explained(spot):
    for a, k, w in (("save_result", dict(result_id=spot, name="x.sh"), "end in .nc"), ("sample_result", dict(result_id="r999"), "no result"), ("satellite_image", dict(lat=43), "both lat and lon"), ("sounding", {}, "station"), ("forecast_map", dict(field="height"), "needs a level"), ("file_image", dict(path="/nope.nc"), "No file"), ("satellite_image", dict(band=99), "16"), ("draw_result", dict(result_id=spot, marks=[{"a": 1}]), "numeric")):
        r, t, _ = call(a, **k); assert r.is_error and w in t, (a, t)
def test_finding_stations(): assert {s["state"] for s in call("find_station", kind="radar", text="Wisconsin")[1]} == {"WI"} and call("find_station", kind="balloon", lat=35.2, lon=-97.4, limit=1)[1][0]["id"] == "KOUN"
def test_map_keeps_the_date_line_together():
    from weather import render
    la, lo = np.meshgrid(np.linspace(10, 0, 50), np.linspace(170, 190, 50), indexing="ij"); s, n, w, e = render.view(Field(np.ones((50, 50)), la, lo)); assert e - w < 22 and np.isfinite(render.to_grid(Field(np.ones((50, 50)), la, lo), (s, n, w, e), 100)).mean() > .95
def test_old_work_is_converted_not_run(tmp_path):
    (tmp_path / "a.py").write_text("import os\nos.remove('/nope')\nprint 1/2\n"); d = call("convert_old_work", path=str(tmp_path / "a.py"))[1]; assert d["kind"] == "script" and "div(1, 2)" in d["python"]
    from test_bundle import choice, lst, make, obj
    d = call("convert_old_work", path=str(make(tmp_path, [obj("ColorPlanViewControl", DataChoices=lst(choice("Temperature_isobaric")))])))[1]; assert d["kind"] == "bundle" and "Best" in d["python"] and d["not_carried_over"]
def listed():
    async def go():
        async with Client(A.app) as c: return (await c.list_tools()).tools
    return asyncio.run(go())
def test_every_kind_of_pass_is_one_that_exists(monkeypatch):
    import weather; from weather import leo; asked = []; monkeypatch.setattr(weather, "polar", lambda p, *a, **k: asked.append(p) or (_ for _ in ()).throw(ValueError("stop here"))); kinds = next(t for t in listed() if t.name == "polar_pass").input_schema["properties"]["product"]["enum"]
    for k in kinds: call("polar_pass", lat=1.0, lon=2.0, product=k)
    assert len(kinds) == 6 and len(set(asked)) == 6 and set(asked) <= set(leo.PRODUCTS)
