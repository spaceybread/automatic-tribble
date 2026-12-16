import ast, json
import numpy as np
import pytest
import weather
from weather import Field, archive, sky
from studio import server as S

EX = json.loads((S.ROOT / "studio" / "data" / "examples.json").read_text())


@pytest.mark.parametrize("e", EX, ids=lambda e: e["name"])
def test_examples_never_hide_a_command(e):
    """They share one session, so an example that assigns `ring` would break the next one that calls ring()."""
    names = {n.id for n in ast.walk(ast.parse(e["code"])) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}; assert not names & set(weather.__all__) and e["about"]
def test_the_sun(): assert sky.sun_height(23.44, 0, "2024-06-20 12:02") == pytest.approx(1, abs=2e-3) and sky.sun_height(0, 180, "2024-03-20 12:00") < -.99 and abs(sky.sun_height(0, -90, "2024-03-20 12:07")) < .02
def test_which_satellite():
    f = lambda s, t: archive.craft(s, archive._when(t)); assert [f("east", "2024-01-01"), f("east", "2026-01-01"), f("west", "2022-01-15"), f("west", "2024-01-01")] == [16, 19, 17, 18]
    with pytest.raises(ValueError, match="start on"): f("west", "2017-01-01")
def test_cloud_winds_find_a_known_shift():
    """A pattern moved 3 pixels east and 2 north in 5 minutes."""
    from scipy.ndimage import gaussian_filter
    z = gaussian_filter(np.random.default_rng(1).normal(size=(240, 260)), 3); z = 230 + 12 * z / z.std(); la, lo = np.meshgrid(np.arange(160) * -.02 + 40, np.arange(180) * .02 - 90, indexing="ij")
    a = Field(z[40:200, 40:220], la, lo, "a", "K", "2024-01-01T00:00:00Z"); b = Field(z[42:202, 37:217], la, lo, "b", "K", "2024-01-01T00:05:00Z"); u, v = weather.cloud_winds(a, b, colder=400)
    assert np.isfinite(u.values).mean() > .6 and np.nanmedian(v.values) == pytest.approx(2 * .02 * 111195 / 300, rel=.06) and np.nanmedian(u.values) == pytest.approx(3 * .02 * 111195 * np.cos(np.radians(38.4)) / 300, rel=.06)
def test_night_is_dark_and_day_is_not():
    la, lo = np.meshgrid(np.linspace(5, -5, 11), np.linspace(-5, 5, 11), indexing="ij"); f = lambda v, t: Field(np.full((11, 11), float(v)), la, lo, "x", "%", t); day, night = ([x.mean() for x in sky._eye(f(40, t), f(40, t), f(40, t), f(295, t))] for t in ("2024-03-20T12:00:00Z", "2024-03-20T00:00:00Z")); assert min(day) > .6 and max(night) < .1
def test_a_loop_of_color():
    la, lo = np.meshgrid(np.linspace(5, -5, 11), np.linspace(-5, 5, 11), indexing="ij"); f = [Field(np.random.rand(11, 11), la, lo, "x", None, f"2024-01-01T0{i}:00:00Z") for i in range(3)]; l = weather.rgb(f, f, f, ranges=[(0, 1)] * 3); assert len(l._s["frames"]) == 3 and len(l._s["frames"][2]["values"]) == 3; weather.clear()
def test_look():
    weather.look(40, -90, zoom=5); weather.look(41, -90); p = weather.session.state()["panels"][-1]["view"]; assert p["n"] == 2 and p["lat"] == 41; weather.clear()
    with pytest.raises(ValueError): weather.look(95, 0)
