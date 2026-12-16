import datetime as dt, json, zipfile
import numpy as np
import pytest
from weather import Field, obs, plots, export
from weather.orbit import Orbit, circle, edges, sight_range

ISS = ("1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927", "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537")


def warm():
    p = np.array([1000, 950, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100.0]); z = 44330 * (1 - (p / 1013.25) ** 0.1903)
    return obs.Sounding(p, [30, 26, 22, 19, 16, 8, -1, -12, -26, -43, -53, -60, -62, -65], [22, 20, 18, 14, 8, -4, -15, -28, -40, -55, -65, -70, -75, -80], np.linspace(0, 60, 14), np.linspace(10, 20, 14), z, "Test", 35, -97, "2020-06-01T00:00:00Z")


def test_sounding_sorts_and_drops_bad_levels():
    s = obs.Sounding([500, 1000, 850, 850, 700, 400], [-10, 25, np.nan, 15, 5, -30], [-20, 20, 1, 10, 0, -40], [0] * 6, [0] * 6, [5500, 100, 1500, 1500, 3000, 7000], "x"); assert s.p.tolist() == [1000, 850, 700, 500, 400] and s.t[1] == 15
def test_storm_numbers():
    i = warm().indices; assert 1500 < i["Surface CAPE (J/kg)"] < 5000 and i["Lifted index (°C)"] < -3 and 32 < i["Shear, lowest 6 km (kt)"] < 37
def test_rising_air_starts_at_the_surface_and_cools():
    p = warm().parcel; assert p[0] == pytest.approx(30, abs=.01) and (np.diff(p) < 0).all()
def test_cloudy_air_cools_slower_than_dry():
    t = plots._moist(np.linspace(1000, 500, 101), 20); assert 20 - t[-1] == pytest.approx(27.3, abs=1.5)
def test_moist_lines_agree_with_metpy():
    import metpy.calc as M
    from metpy.units import units as U
    p = np.linspace(1000, 300, 141); assert plots._moist(p, 20) == pytest.approx(M.moist_lapse(p * U.hPa, 20 * U.degC, 1000 * U.hPa).to("degC").m, abs=0.6)
@pytest.mark.parametrize("r,n", [("METAR KGNG 160514Z AUTO 26012KT 10SM CLR M02/M03 A3022", 0), ("KEGE 160512Z 28021G27KT 2SM -SN BR FEW012 BKN028 OVC033 M02/M03", 8), ("KXYZ 1SM FG VV002 01/01", 9), ("KOUN 10SM 20/10 RMK CLR OVC010", -1), ("EGLL 9999 SCT030 10/08", 4)])
def test_cloud_cover(r, n): assert obs._cover(r) == n
def test_past_stations_need_states():
    with pytest.raises(ValueError, match="name the states"): obs.stations("2013-05-20")
def test_station_names():
    with pytest.raises(ValueError, match="four letters"): obs.sounding("../x")


def test_orbit_position():
    """The space station's published test elements: 51.64 degrees is as far north as it goes, about 350 km up in 2008."""
    o = Orbit(*ISS); t = [o.epoch + dt.timedelta(seconds=20 * i) for i in range(300)]; la, lo, h = o.at(t)
    assert la.max() == pytest.approx(51.8, abs=0.1) and 335 < h.min() < h.max() < 375
    lat, lon = la[40], lo[40]; e, _ = o.look(lat, lon, t); assert e.argmax() == 40 and e.max() > 89.5
def test_old_elements_are_refused():
    with pytest.raises(ValueError, match="too far"): Orbit(*ISS).at("2020-01-01")
def test_passes_are_above_the_limit():
    o = Orbit(*ISS); d = o.passes(43, -89.4, days=1, time=o.epoch, above=10); assert 2 <= len(d) <= 8 and (d.elevation >= 10).all() and (d.sets > d.rises).all()
def test_sight_range(): assert sight_range(830, 0) == pytest.approx(3095, abs=40)
def test_swath_is_as_wide_as_asked():
    from pyproj import Geod
    la, lo = np.linspace(0, 20, 21), np.full(21, 30.0); (a, b), (c, d) = edges(la, lo, 3000); assert Geod(ellps="WGS84").inv(b[5], a[5], d[5], c[5])[2] / 1000 == pytest.approx(3000, rel=0.01) and b[5] < 30 < d[5]
def test_ring_distance():
    from pyproj import Geod
    la, lo = circle(43, -89, 500); assert Geod(ellps="WGS84").inv(-89, 43, lo[33], la[33])[2] == pytest.approx(5e5, abs=1)
def test_line_is_cut_at_the_date_line():
    from weather import session as S
    l = S.line([0, 0, 0, 0], [170, 178, -176, -168]); parts = json.loads((S.BLOBS / l._s["frames"][0]["lines"]).read_bytes()); S.clear()
    assert len(parts) == 2 and all(abs(b[0] - a[0]) < 20 for p in parts for a, b in zip(p["xy"], p["xy"][1:]))


class Plane:
    """A grid whose value is its latitude plus ten times its level number, on an even 1 degree grid."""
    variables = {"T": {"name": "T", "description": "Temp", "unit": "K", "levels": [1000.0, 500.0, 100.0], "levelUnit": "hPa", "times": ["2020-01-01T00:00:00Z", "2020-01-01T06:00:00Z", "2020-01-01T12:00:00Z"], "nx": 360, "ny": 181}}
def grid(monkeypatch):
    from weather import data
    g = data.Grid.__new__(data.Grid); g._id, g.variables = "x", Plane.variables; g._geo = {(181, 360): (np.linspace(90, -90, 181), np.arange(360.0), True)}; box = {}
    def engine(op, **a):
        t, z, y, x = (np.arange(a[k][0], a[k][1] + 1) for k in "tzyx"); box["v"] = (90.0 - y)[None, None, :, None] + 10 * z[None, :, None, None] + 100 * t[:, None, None, None] + np.zeros(len(x)); return {"values": "", "shape": box["v"].shape}
    monkeypatch.setattr(data, "engine", engine); monkeypatch.setattr(data, "read", lambda p, s: box["v"]); return g
def test_places_between_grid_points(monkeypatch):
    a = grid(monkeypatch).along("T", [10.25, 45.5, -3], [359.5, -0.5, 179.9], (0, 1)); assert a.shape == (2, 3, 3) and a[0, 0] == pytest.approx([10.25, 45.5, -3]) and a[1, 2] == pytest.approx([130.25, 165.5, 117])
def test_section_follows_pressure(monkeypatch):
    s = plots._section_spec(grid(monkeypatch), "T", (40, -100), (20, -100), time=0, top=100); v = np.array(s["values"]).reshape(s["ny"], s["nx"])
    assert v[0, 0] == pytest.approx(40, abs=.01) and v[-1, 0] == pytest.approx(60, abs=.01) and v[0, -1] == pytest.approx(20, abs=.01)
    mid = int(round((np.log(1000) - np.log(500)) / np.log(10) * (s["ny"] - 1))); assert v[mid, 0] == pytest.approx(50, abs=.3) and [l for _, l in s["yt"]][0] == "1000"
def test_time_outside_the_data(monkeypatch):
    with pytest.raises(ValueError, match="runs from"): grid(monkeypatch).get("T", time="2021-01-01")


def spot():
    la, lo = np.meshgrid(np.linspace(50, 40, 101), np.linspace(-100, -90, 101), indexing="ij"); v = np.zeros((101, 101)); v[18:23, 68:73] = 100; return Field(v, la, lo, "a <b> & c", "K", "2020-01-01T00:00:00Z")
def test_kmz_puts_things_in_the_right_place(tmp_path):
    import re
    from PIL import Image
    rgb = __import__("base64").b64encode(np.repeat(np.arange(256, dtype="u1"), 3).tobytes()).decode(); p = export.save(tmp_path / "x.kmz", [spot()], rgb, (0, 100), 50); z = zipfile.ZipFile(p); k = z.read("doc.kml").decode(); __import__("xml.dom.minidom").dom.minidom.parseString(k)
    n, s, e, w = (float(re.search(f"<{q}>([^<]+)", k)[1]) for q in ("north", "south", "east", "west")); a = np.asarray(Image.open(z.open("image0.png")))[..., 3]; r, c = np.where(a)
    assert n - (r.mean() + .5) / a.shape[0] * (n - s) == pytest.approx(48, abs=.06) and w + (c.mean() + .5) / a.shape[1] * (e - w) == pytest.approx(-93, abs=.06)
def test_netcdf_round_trip(tmp_path):
    import xarray as xr
    f = spot(); d = xr.open_dataset(export.save(tmp_path / "x.nc", [f])); assert np.array_equal(d["data"].values, f.values) and np.allclose(d.lat.values, f.lat) and d["data"].units == "K"
def test_other_endings_are_refused(tmp_path):
    with pytest.raises(ValueError, match=".nc or .kmz"): export.save(tmp_path / "x.tif", [spot()])
