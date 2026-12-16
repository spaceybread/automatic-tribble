"""Unfolded velocity, lightning, fronts, drawing, ensembles and weather symbols. Nothing is fetched."""
import datetime as dt, io, json
import numpy as np
import pytest
import weather as W
from weather import drawing as D, gefs as E, glm as G, session as S
from weather.nexrad import unfold
from weather.plots import symbol


@pytest.mark.parametrize("limit", [12, 20, 28])
def test_unfolding_recovers_known_winds(limit):
    """A strong steady wind with a tornado-like vortex, noise and gaps, folded by the radar's limit."""
    rng = np.random.default_rng(0); a, r = np.meshgrid(np.radians(np.arange(0, 360, .5)), np.arange(2, 200, .5), indexing="ij"); x, y = r * np.sin(a), r * np.cos(a); d = np.hypot(x - 60, y - 20); vt = np.where(d < 3, 40 * d / 3, 120 / np.maximum(d, .1)); sp = 25 + r / 7; u, v = sp * .8 - vt * (y - 20) / np.maximum(d, .1), sp * .6 + vt * (x - 60) / np.maximum(d, .1)
    seen = u * np.sin(a) + v * np.cos(a) + rng.normal(0, 1, a.shape); seen[np.sin(x / 9) + np.cos(y / 11) < -.9] = np.nan; got = unfold((seen + limit) % (2 * limit) - limit, limit); ok = np.isfinite(seen); assert (np.isfinite(got) == ok).all() and (np.abs(got - seen)[ok] < .01).mean() > .995
def test_unfolding_leaves_calm_and_empty_sweeps_alone(): v = np.random.default_rng(1).normal(0, 3, (360, 200)).astype("f4"); assert np.array_equal(unfold(v, 26), v); e = np.full((360, 50), np.nan, "f4"); assert np.isnan(unfold(e, 26)).all()
def test_unfolding_takes_a_limit_for_each_ray(): v = np.sin(np.radians(np.arange(360)))[:, None] * np.linspace(5, 45, 200); l = np.where(np.arange(360) < 180, 20., 26.); f = (v + l[:, None]) % (2 * l[:, None]) - l[:, None]; assert np.allclose(unfold(f, l), v, atol=1e-3)


def flashes(): t = dt.datetime(2024, 5, 6, 0, 0, tzinfo=dt.timezone.utc); import pandas as pd; d = pd.DataFrame({"time": pd.to_datetime([t - dt.timedelta(minutes=m) for m in (1, 2, 7, 14)], utc=True), "lat": [35., 35.01, 36, 37], "lon": [-97., -97.01, -98, -99], "energy": [1.] * 4, "area": [80.] * 4}); d.attrs.update(minutes=15., end="2024-05-06T00:00:00Z", satellite="GOES-16"); return d
def test_lightning_layers_and_loops():
    pts = lambda l, i: json.loads((S.BLOBS / l._s["frames"][i]["points"]).read_bytes()); l = W.show_lightning(flashes()); assert [p["v"] for p in pts(l, 0)] == [1, 2, 7, 14] and l.range == (0, 15); l = W.show_lightning(flashes(), frames=3); assert [len(pts(l, i)) for i in range(3)] == [1, 1, 2] and l._s["frames"][-1]["time"] == "2024-05-06T00:00:00Z"
def test_flash_density_counts_every_flash(): f = W.flash_density(flashes(), step=.5); area = (.5 * 111.195) ** 2 * np.cos(np.radians(f.lat)); assert np.nansum(f.values * area) / 60 * 15 == pytest.approx(4, rel=1e-3); assert f.at(35.1, -97.1) != f.at(36, -98)
def test_reading_a_lightning_file(monkeypatch, tmp_path):
    import h5py; b = io.BytesIO()
    with h5py.File(b, "w") as h:
        h.attrs["time_coverage_start"] = b"2024-05-06T00:00:00.0Z"; h["flash_quality_flag"] = np.array([0, 1, 0], "i2")
        for k, v in (("lat", [35., 36, 37]), ("lon", [-97., -98, -99])): h["flash_" + k] = np.array(v, "f4")
        for k in ("energy", "area", "time_offset_of_first_event"): q = h.create_dataset("flash_" + k, data=np.array([-2, 1, 100], "i2")); q.attrs["scale_factor"] = np.array([.5], "f4"); q.attrs["add_offset"] = np.array([1.], "f4"); q.attrs["_Unsigned"] = b"true"
    monkeypatch.setattr(G, "RUN", tmp_path); monkeypatch.setattr(G.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b.getvalue())); a = G._one(16, "x/OR_GLM_s1_e2.nc"); assert a[:, 1].tolist() == [35, 37] and a[0, 3] == 65534 * .5 + 1 and a[1, 0] == dt.datetime(2024, 5, 6, tzinfo=dt.timezone.utc).timestamp() + 51


NEW = "VALID 121612Z\nHIGHS 1029 4231200 1030 4491160\nLOWS 1004 3711004\nWARM 4180994 4190987\n4140974\nCOLD WK 3711005 3601016 3601016 3551032\nTROF 3001026 3151028\n$$\n123\nOTHER 4180994 4190987\n"
def test_bulletins_new_and_old(): v, s = D.read_bulletin(NEW); assert v == "121612" and [x["k"] for x in s] == ["high", "high", "low", "warm", "cold", "trough"] and s[0]["c"] == [[-120, 42.3]] and s[0]["t"] == "1029" and len(s[3]["c"]) == 3 and len(s[4]["c"]) == 3; s = D.read_bulletin("VALID 102915Z\nHIGHS 1031 3993 1022 31131\nSTNRY 44102 4499\n")[1]; assert s[1]["c"] == [[-131, 31]] and s[2]["c"] == [[-102, 44], [-99, 44]]
def test_the_newest_fine_bulletin_is_used(monkeypatch):
    from weather import obs
    t = "CODED SURFACE FRONTAL POSITIONS\n" + NEW + "CODED SURFACE FRONTAL POSITIONS\nVALID 121612Z\nHIGHS 1029 4212\n" + "CODED SURFACE FRONTAL POSITIONS\n" + NEW.replace("121612", "121609"); monkeypatch.setattr(obs, "_get", lambda *a, **k: t.encode()); l = W.fronts("2026-12-16 13:00", frames=2); assert [f["time"][:13] for f in l._s["frames"]] == ["2026-12-16T09", "2026-12-16T12"] and len(l.shapes) == 6
def test_drawing_changing_and_erasing():
    l = W.draw("cold", [(42, -100), (38, -101), (34, -104)]); assert W.draw("low", (41, -99), "1002") is l and [s["k"] for s in l.shapes] == ["cold", "low"]; xy = np.array(l.shapes[0]["xy"]); assert len(xy) > 20 and all(np.abs(xy - p).sum(1).min() < .01 for p in l.shapes[0]["c"]) and xy[:, 1].min() > 33.9 and xy[:, 1].max() < 42.1
    l.flip(0); assert l.shapes[0]["c"][0] == [-104, 34]; l.move(1, [(40, -98)]); assert l.shapes[1]["c"] == [[-98, 40]] and l.shapes[1]["t"] == "1002"; l.erase(0); assert len(l.shapes) == 1; l.erase(0); assert not W.panels[0].layers
def test_drawing_over_the_date_line(): c = W.draw("line", [(50, 170), (52, -175)]).shapes[0]["c"]; assert abs(c[0][0] - c[1][0]) == 15
@pytest.mark.parametrize("a, word", [(("tornado", [(1, 2)]), "no shape"), (("cold", [(1, 2)]), "at least 2"), (("area", [(1, 2), (2, 3)]), "at least 3"), (("text", (1, 2)), "words"), (("low", (-100, 40)), "lat runs")])
def test_drawing_mistakes(a, word):
    with pytest.raises(ValueError, match=word): W.draw(*a)


def make(): la, lo = E.np.linspace(90, -90, 361), np.arange(0, 360, .5); return W.Ensemble(np.stack([np.broadcast_to(la[:, None] * 2 + 273 + i, (361, 720)) for i in range(31)]), "Temperature at 2 m", "K", "2024-05-06T00:00:00Z", "r")
def test_ensemble_numbers():
    e = make(); assert e.mean().at(10, -50) == pytest.approx(273 + 20 + 15) and e.spread().at(10, 20) == pytest.approx(np.arange(31).std(ddof=1), rel=1e-5) and e.at(10.25, -50.2) == pytest.approx(273 + 20.5 + np.arange(31), abs=1e-3); p = e.probability(above=273 + 20 + 9.5); assert p.at(10, 0) == pytest.approx(100 * 21 / 31, rel=1e-5) and p.unit == "%" and e.probability(above=290, below=295).at(10, 0) < 100; f = e.member(0); assert f.lon.min() == -180 and f.lon.max() == 180; assert e.to("degC").mean().at(10, 0) == pytest.approx(34.85, abs=.01)
def test_spaghetti_is_one_layer(): l = W.spaghetti(make(), 300); d = json.loads((S.BLOBS / l._s["frames"][0]["lines"]).read_bytes()); assert len(W.panels[0].layers) == 2 and {f["z"] for f in d} == set(range(31)); assert W.panels[0].layers[1].name.startswith("Mean")
def test_ensemble_times_and_rain(monkeypatch):
    asked = []; monkeypatch.setattr(E, "_field", lambda *a: asked.append(a) or np.ones((361, 720), "f4")); e = W.ensemble("rain", run="2024-05-06 00:00", time=48, over=12); assert e.time == "2024-05-08T00:00:00Z" and e.values.max() == 2 and {a[2] for a in asked} == {42, 48} and len(asked) == 62; assert W.ensemble("wind", 850, run="2024-05-06", time=24).values.max() == pytest.approx(2 ** .5); d = W.plume(40, -90, "surface temperature", 48, 12, run="2024-05-06"); assert d.shape == (5, 31)
    for k, w in ((dict(what="fog"), "no ensemble"), (dict(level=333), "levels"), (dict(run="2019-01-01"), "start on"), (dict(run="2024-05-06", time=500), "covers"), (dict(what="rain", run="2024-05-06", time=6), "less than")):
        with pytest.raises(ValueError, match=w): W.ensemble(**k)


def test_weather_symbols(): got = [symbol(c) for c in ("-RA", "+TSRA", "FG", "-SN", "-RA BR")]; assert all(got) and len(set(got)) == 4 and symbol("") is None and symbol(float("nan")) is None
def test_loops_of_contours_and_wind():
    la, lo = np.meshgrid(np.linspace(50, 30, 60), np.linspace(-110, -80, 80), indexing="ij"); fs = [W.Field(260 + la + k, la, lo, "T", "K", f"2024-05-06T0{k}:00:00Z") for k in range(3)]; l = W.contour(fs, [300, 305]); assert len(l._s["frames"]) == 3 and len(W.panels[0].layers) == 1 and len(l.fields) == 3; w = W.wind(fs, fs, "barbs"); assert len(w._s["frames"]) == 3 and len(W.panels[0].layers) == 2
