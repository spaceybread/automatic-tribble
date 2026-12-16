"""Three dimensions: shapes of known size, winds of known speed."""
import json
import numpy as np
import pytest
import weather as W
from weather import Volume, session as S, solid


def ball(radius=3.0, n=41, spread=.1):
    """Distance from a point 8 km up at 40 N 100 W, in km, on a grid about 11 x 8.5 km across."""
    z = np.linspace(2, 14, n); la, lo = np.linspace(40 - spread, 40 + spread, n), np.linspace(-100 - spread, -100 + spread, n); Z, Y, X = np.meshgrid(z - 8, (la - 40) * 111.195, (lo + 100) * 111.195 * np.cos(np.radians(40)), indexing="ij"); return Volume(-np.sqrt(X ** 2 + Y ** 2 + Z ** 2), z, la, lo, "ball", "km")


def test_a_ball_has_the_right_size_and_place():
    p, t = solid.surface_of(ball(), -3); x, y, z = (p[:, 0] + 100) * 111.195 * np.cos(np.radians(40)), (p[:, 1] - 40) * 111.195, p[:, 2] / 1000 - 8; r = np.sqrt(x * x + y * y + z * z); assert r.min() > 2.97 and r.max() < 3.03 and len(t) > 500
def test_surfaces_face_outward():
    p, t = solid.surface_of(ball(), -3); out = np.c_[(p[:, 0] + 100) * np.cos(np.radians(40)) * 111.195, (p[:, 1] - 40) * 111.195, p[:, 2] / 1000 - 8]; out /= np.linalg.norm(out, axis=1)[:, None]; assert (out * p[:, 3:6]).sum(1).min() > .97
    e = out * 3; a, b, c = (e[t[:, i]] for i in range(3)); n = np.cross(b - a, c - a); assert ((n * e[t].mean(1)).sum(1) > 0).mean() > .999
def test_color_by_is_read_on_the_surface():
    b = ball(); h = b.like(np.broadcast_to(b.height[:, None, None], b.shape), "height", "km"); p, _ = solid.surface_of(b, -3, h); assert p[:, 6] == pytest.approx(p[:, 2] / 1000, abs=.02)
def test_a_value_it_never_reaches_is_explained():
    with pytest.raises(ValueError, match="never crosses 5"): solid.surface_of(ball(), 5)
def test_a_tiny_core_survives_smoothing(): v = ball(); a = np.zeros(v.shape, "f4"); a[20, 20, 20] = 60; assert len(solid.surface_of(v.like(a), 50, smooth=1)[1]) > 0
def test_missing_data_makes_no_wall():
    v = ball(); a = v.values.copy(); a[:, :, :20] = np.nan; p, _ = solid.surface_of(v.like(a), -3); assert p[:, 0].min() > -100.01


def test_volumes_do_arithmetic():
    u = ball(); u.name, u.unit = "u-component of wind", "m/s"; s = np.hypot(u, u); assert s.name == "Wind speed" and s.unit == "m/s" and (u > -3).dtype == bool and (u * 2).unit is None
    with pytest.raises(ValueError, match="different sizes"): u + ball(n=11)
def test_levels_are_sorted_and_interpolated():
    v = Volume(np.arange(3)[::-1, None, None] * np.ones((3, 4, 4)), [10, 5, 0], np.arange(4), np.arange(4)); assert v.height[0] == 0 and v.level(2.5).mean() == pytest.approx(.5) and np.isnan(v.level(11).values).all()
def test_terrain_following_heights():
    h = np.stack([np.full((4, 4), z) + np.arange(4) for z in (0., 5., 10.)]); v = Volume(h, h, np.arange(4), np.arange(4)); assert v.level(6).values[:, 1:] == pytest.approx(6)
def test_bad_shapes():
    with pytest.raises(ValueError, match="3-D"): Volume(np.zeros((3, 3)), [1], [1], [1])
    with pytest.raises(ValueError, match="height"): Volume(np.zeros((3, 3, 3)), [1, 2], range(3), range(3))
def test_units(): assert Volume(np.full((2, 2, 2), 273.15), [0, 1], [0, 1], [0, 1], unit="K").to("celsius").mean() == pytest.approx(0, abs=1e-3)
def test_standard_atmosphere(): assert solid.standard_height([1013.25, 500, 250, 100]) == pytest.approx([0, 5.57, 10.36, 16.18], abs=.03)


def test_layers_and_their_settings():
    l = W.isosurface(ball(), -3, color="orange"); assert l.color == "#ffa500" and l._s["box"][5] > 10.9; l.color = "red"; l.stretch = 12; st = S.state()["panels"][0]; assert st["stretch"] == 12 and st["layers"][0]["color"] == "#ff0000" and st["layers"][0]["frames"][0]["faces"]
    m = W.volume_render(ball(), density=2); f = m._s["frames"][0]; assert (S.BLOBS / f["grid"]).stat().st_size == 2 * f["nx"] * f["ny"] * f["nz"] and m.density == 2
    for bad in (lambda: W.isosurface(ball(), -3, color="not a color"), lambda: W.volume_render(ball(), solid="x"), lambda: W.volume_render(ball(), range=(2, 1)), lambda: W.stretch(0)):
        with pytest.raises(ValueError): bad()
    with pytest.raises(TypeError): W.isosurface(np.zeros((3, 3, 3)), 1)
def test_a_loop_may_have_empty_frames(): l = W.isosurface([ball(), ball() - 50, ball()], -3); assert len(l._s["frames"]) == 3 and (S.BLOBS / l._s["frames"][1]["faces"]).stat().st_size == 0


class Wind:
    """A world forecast where the wind is the same everywhere: 20 m/s east, 5 m/s north, rising 0.1 Pa/s."""
    def __init__(self, u=20., v=5., w=-.1): self.uvw = u, v, w
    def make(self, monkeypatch):
        from weather import data
        L = [100000., 85000., 70000., 50000., 30000., 20000., 10000.]; T = [f"2024-01-0{1 + i // 4}T{i % 4 * 6:02d}:00:00Z" for i in range(13)]; names = ["u-component_of_wind_isobaric", "v-component_of_wind_isobaric", "Vertical_velocity_pressure_isobaric"]; g = data.Grid.__new__(data.Grid); g._id = "w"; g.variables = {n: {"name": n, "description": n, "unit": "m/s", "levels": L, "levelUnit": "Pa", "times": T, "nx": 360, "ny": 181} for n in names}; g._geo = {(181, 360): (np.linspace(90, -90, 181), np.arange(360.), True)}
        def engine(op, **a): k = [a[x][1] - a[x][0] + 1 for x in "tzyx"]; assert 0 <= a["x"][0] <= a["x"][1] < 360 and 0 <= a["y"][0] <= a["y"][1] < 181; return {"values": np.full(k, self.uvw[names.index(a["variable"])], "f4"), "shape": k}
        monkeypatch.setattr(data, "engine", engine); monkeypatch.setattr(data, "read", lambda p, s: p); return g


def test_air_moves_with_the_wind(monkeypatch):
    p = W.trajectories(Wind(v=0.).make(monkeypatch), (0, 10), level=700, hours=24); assert p.lon[0, -1] - 10 == pytest.approx(20 * 86400 / 6371008.8 * 180 / np.pi, rel=1e-3) and p.pressure[0, -1] == pytest.approx(700 - .1 * 86400 / 100, rel=1e-3) and len(p.hours) == 25
def test_there_and_back(monkeypatch):
    g = Wind().make(monkeypatch); a = W.trajectories(g, (40, 175), level=500, hours=36, start="2024-01-01 06:00"); b = W.trajectories(g, (a.lat[0, -1], a.lon[0, -1]), level=a.pressure[0, -1], hours=-36, start="2024-01-02 18:00"); assert abs(b.lat[0, -1] - 40) < .01 and abs((b.lon[0, -1] - 175 + 180) % 360 - 180) < .01 and b.pressure[0, -1] == pytest.approx(500, abs=.1)
def test_paths_are_drawn_and_tabulated(monkeypatch):
    p = W.trajectories(Wind().make(monkeypatch), [(40, -90), (0, 179)], level=[850, 500], hours=12, spread=50); assert len(p) == 36 and len(p.to_pandas()) == 36 * 13 and p.to_pandas().lon.between(-180, 180).all(); l = W.show_paths(p); assert l._s["frames"][0]["n"] == 36
    with pytest.raises(ValueError, match="color_by"): W.show_paths(p, "taste")
    with pytest.raises(ValueError, match="too short"): W.trajectories(Wind().make(monkeypatch), (0, 0), hours=200)
def test_a_block_of_a_forecast(monkeypatch):
    v = Wind().make(monkeypatch).volume("u-component_of_wind_isobaric", south=30, north=50, west=-10, east=10, top=200); assert v.shape == (6, 21, 21) and v.lon.min() == -10 and v.lon.max() == 10 and v.height[0] < .2 and v.height[-1] == pytest.approx(11.77, abs=.1); assert Wind().make(monkeypatch).volume("u-component_of_wind_isobaric").shape == (7, 181, 361)
    with pytest.raises(ValueError, match="all of south"): Wind().make(monkeypatch).volume("u-component_of_wind_isobaric", south=3)


def test_flights():
    W.fly([(35, -98, 5), (36, 170, 8, 70, 120)]); f = S.state()["panels"][0]["flight"]; assert f["stops"][0] == [35, -98, 5, 65, 0] and f["stops"][1] == [36, 170, 8, 70, 120]; W.fly(around=(35, -98)); assert S.state()["panels"][0]["flight"]["n"] == 2 and len(S.state()["panels"][0]["flight"]["stops"]) == 13
    W.fly(along=[(0, 0), (0, 5), (5, 5)]); s = S.state()["panels"][0]["flight"]["stops"]; assert s[0][4] == pytest.approx(80, abs=12) and s[-1][0] == 5
    for bad in (dict(), dict(stops=[(1, 2)]), dict(around=(1, 2), stops=[(1, 2, 3)] * 2), dict(around=(1, 2), seconds=0)):
        with pytest.raises(ValueError): W.fly(**bad)
def test_a_radar_scan_in_3d():
    from test_radar import fake
    v = fake(els=(0.5, 1.5, 3.0, 6.0, 12.0), value=lambda el, az, j: 40.0); s = v.volume(size=60, step=2); assert s.shape[1:] == (61, 61) and np.nanmax(s.values) == pytest.approx(40, abs=.01); assert W.volume_render(v)._s["cmap"] == "Base Reflectivity"
