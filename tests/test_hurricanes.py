"""Hurricane tracks, and ADT on storms made here. The estimates need a McIDAS-V build."""
import datetime as dt
import numpy as np
import pytest
import weather as W
from weather import dvorak as A
from weather.engine import engine

DECK = """AL, 09, 2022092600,   , BEST,   0, 180N,  820W,  60,  990, TS,  34, NEQ,   60,   60,   40,   50, 1008,  180,  20,  75,   0,   L,   0,    ,   0,   0,        IAN, M,
AL, 09, 2022092600,   , BEST,   0, 180N,  820W,  60,  990, TS,  50, NEQ,   20,   20,    0,    0, 1008,  180,  20,  75,   0,   L,   0,    ,   0,   0,        IAN, M,
AL, 09, 2022092606,   , BEST,   0, 190N,  830W,  80,  980, HU,  34, NEQ,   60,   60,   40,   50, 1008,  180,  20,  75,   0,   L,   0,    ,   0,   0,        IAN, M,
AL, 09, 2022092612,   , BEST,   0, 200N,  840W, 100,  960, HU,  34, NEQ,   60,   60,   40,   50, 1008,  180,  20,  75,   0,   L,   0,    ,   0,   0,        IAN, M,
"""


def storm(eye=True, time="2022-09-26T06:00:00Z", lat=19.0, lon=-83.0, cold=200.0, unit="K"):
    """An infrared image of a round storm over open sea, with or without a warm eye, about 4 km to a pixel."""
    la, lo = np.meshgrid(np.arange(lat + 5, lat - 5, -.036), np.arange(lon - 5.5, lon + 5.5, .038), indexing="ij"); d = np.hypot(la - lat, (lo - lon) * np.cos(np.radians(lat))) * 111.2; v = np.where(d < 260, cold + 4 * np.sin(np.arctan2(la - lat, lo - lon) * 3) * (d / 260), cold + (d - 260) * .35); v = np.minimum(v, 296); v = np.where(d < 16, 290 - (d / 16) ** 4 * 60, v) if eye else v; return W.Field(v, la, lo, "GOES-16 10.3 µm Clean infrared", unit, time)


def test_the_official_track(monkeypatch):
    monkeypatch.setattr(A, "_deck", lambda s: DECK); t = W.storm_track("AL092022"); assert len(t) == 3 and t.attrs["name"] == "Ian" and t.lat[1] == 19 and t.lon[1] == -83 and t.wind[2] == 100 and t.pressure[0] == 990; assert A._place(t, A._when("2022-09-26 03:00")) == pytest.approx((18.5, -82.5)); W.show_track("AL092022"); assert len(W.panels[0].layers) == 2
    with pytest.raises(ValueError, match="track runs"): A._place(t, A._when("2022-09-27"))
def test_names_and_classes():
    assert [A.category(k) for k in (30, 50, 64, 100, 140)] == ["Tropical depression", "Tropical storm", "Category 1", "Category 3", "Category 5"]
    for s in ("IAN", "WP162022"):
        with pytest.raises(ValueError): W.storm_track(s)
def test_the_image_is_cut_round_the_storm():
    v, a, o = A._window(storm(), 19, -83); assert v.shape == (200, 200) and a[100, 100] == pytest.approx(19, abs=.03) and o[100, 100] == pytest.approx(-83, abs=.03) and a[0, 0] > a[-1, 0] and o[0, 0] < o[0, -1] and v[100, 100] > 280 > v[100, 130]
    f = storm(); g = W.Field(np.repeat(np.repeat(f.values, 2, 0), 2, 1), np.repeat(np.repeat(f.lat, 2, 0), 2, 1) + 0, np.repeat(np.repeat(f.lon, 2, 0), 2, 1), f.name, "K", f.time); assert A._window(g, 19, -83)[0].shape == (200, 200)
    for bad, w in ((storm(unit="%"), "infrared"), (storm().crop(18.8, 20, -84, -82), "missing|edge")):
        with pytest.raises(ValueError, match=w): A._window(bad, 19, -83)
    with pytest.raises(ValueError, match="cover|edge"): A._window(storm(), 40, -83)
def test_across_the_date_line(): v, a, o = A._window(storm(lat=19, lon=179.9), 19, 179.9); assert np.ptp(o[o < 900]) < 20
def test_the_satellite_angle(): assert A._angle("GOES-16", 0, -75.2) == pytest.approx(0, abs=1e-6) and 25 < A._angle("GOES-16", 26, -82) < 35


needs = pytest.mark.skipif(not engine.ready(), reason="no McIDAS-V build")
@needs
def test_an_eye_makes_a_strong_hurricane():
    e = W.adt(storm(cold=198), 19, -83); assert e.scene == "Eye" and e.wind > 100 and e.pressure < 965 and 5.5 < e.ci <= 8 and e.eye > 5 and e.cloud < -60 and "ADVANCED DVORAK TECHNIQUE" in e.text; w = W.adt(storm(cold=225), 19, -83); assert w.wind < e.wind - 20
@needs
def test_without_an_eye_it_is_weaker_and_the_scene_is_its_own_choice(): e = W.adt(storm(eye=False), 19, -83); assert e.scene not in A.EYES and e.wind < 80; f = W.adt(storm(eye=False), 19, -83, scene="eye"); assert f.scene == "Eye" and f.wind != e.wind
@needs
def test_land_gives_no_estimate(): f = storm(lat=33, lon=-97); e = W.adt(f, 33, -97); assert e.land and e.category is None and W.adt(f, 33, -97, land=False).wind > 60
@needs
def test_the_center_is_found_from_a_poor_guess():
    """Real storms have spiral bands, and those are what gives the center away."""
    f = storm(); x, y = (f.lon + 83) * np.cos(np.radians(19)), f.lat - 19; d, th = np.hypot(x, y) * 111.2, np.arctan2(y, x); g = f.where(True); g.values = np.where(d > 20, f.values + 14 * (np.cos(2 * (th + np.log(np.maximum(d, 5)) * 2.5)) + 1) * np.clip((d - 30) / 60, 0, 1), f.values).astype("f4"); a, o, how = W.find_center(g, 19.25, -82.8, {"initial": 6.0}); assert abs(a - 19) < .1 and abs(o + 83) < .1 and "ring" in how; e = W.Field(g.values, g.lat, g.lon - 142.1, "Himawari-9 10.4 µm", "K", g.time); a, o, how = W.find_center(e, 19.25, 135.1, {"initial": 6.0}); assert abs(a - 19) < .1 and abs(o - 134.9) < .1 and "ring" in how; assert W.find_center(g, 19.25, -82.8, {"initial": 2.0}) == (19.25, -82.8, "Given")
@needs
def test_following_a_storm(monkeypatch):
    """The history holds back sudden jumps: a storm that grows an eye overnight does not become a Category 5 at once."""
    monkeypatch.setattr(A, "_deck", lambda s: DECK); monkeypatch.setattr(A, "storm_image", lambda la, lo, t, s=None: storm(eye=t.hour >= 6, time=t.strftime("%Y-%m-%dT%H:%M:%SZ"), lat=la, lon=lo, cold=198)); q = W.analyze_storm("AL092022", hours=3, progress=False); assert len(q) == 5 and not q.attrs["missed"] and q.wind.iloc[0] == pytest.approx(60, abs=6) and q.ci.is_monotonic_increasing and q.ci.iloc[2] < q.t.max() and q.official_wind.tolist() == [60, 70, 80, 90, 100]; alone = W.adt(storm(cold=198), 19, -83); assert q.wind.iloc[2] < alone.wind; W.plot_storm(q)
def test_missing_images_are_left_out(monkeypatch):
    monkeypatch.setattr(A, "_deck", lambda s: DECK); monkeypatch.setattr(A, "storm_image", lambda *a: (_ for _ in ()).throw(OSError("archive is down")))
    with pytest.raises(ValueError, match="archive is down"): W.analyze_storm("AL092022", progress=False)
