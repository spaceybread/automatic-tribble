"""Pictures saved without a browser, 3-D included."""
import numpy as np
import pytest
from PIL import Image
import weather as W
from weather.render3d import Camera

z = np.linspace(0, 14, 30); Z, Y, X = np.meshgrid((z - 7) * 1.2, np.linspace(-8, 8, 40), np.linspace(-8, 8, 40), indexing="ij"); BALL = W.Volume(60 - 6 * np.sqrt(X ** 2 + Y ** 2 + Z ** 2), z, np.linspace(38, 42, 40), np.linspace(-98, -92, 40), "Ball", "dBZ", "2024-05-06T00:00:00Z")


def grab(tmp_path, **k): p = W.save_picture(tmp_path / "a.png", 400, 300, **k); return np.asarray(Image.open(p).convert("RGB")).astype(int)
def orange(a): return (a[..., 0] > 110) & (a[..., 2] < 90) & (a[..., 0] - a[..., 2] > 60)


def test_the_camera_keeps_everything_in_view_and_in_order():
    c = Camera((38, 42, -98, -92), 14, 400, 300, 55, -18, 5); x, y, d = c.see(*np.array([(o, a, h) for o in (-98, -92) for a in (38, 42) for h in (0, 14)], float).T); assert x.min() >= 0 and x.max() <= 400 and y.min() >= 0 and y.max() <= 300 and (d > 0).all()
    assert c.see(-95, 40, 10)[1] < c.see(-95, 40, 0)[1] and c.see(-95, 38, 0)[2] < c.see(-95, 42, 0)[2]          # up is up, south is nearer
    o, r = c.rays(); i, j = 120, 250; p = o + r[i, j] * 1000; lon, lat, h = c.lon0 + p[0] / c.kx, c.lat0 + p[1] / 111.195, p[2] / c.ex; assert np.allclose(c.see(lon, lat, h), (j + .5, i + .5, 1000), atol=1e-6)
    east = Camera((38, 42, -98, -92), 14, 400, 300, 55, 90, 5); assert east.see(-92, 40, 0)[1] < east.see(-98, 40, 0)[1]


def test_a_surface_is_round_lit_and_where_it_should_be(tmp_path):
    W.isosurface(BALL, 30, color="orange"); m = orange(grab(tmp_path)); y, x = np.where(m); assert 4000 < m.sum() < 60000; box = (np.ptp(x) + 1) * (np.ptp(y) + 1); assert .7 < m.sum() / box < .85        # a filled oval, no holes
    top = orange(grab(tmp_path, tilt=0, turn=0)); y, x = np.where(top); assert abs(x.mean() - 200) < 6 and abs(y.mean() - 150) < 6 and .74 < top.sum() / ((np.ptp(x) + 1) * (np.ptp(y) + 1)) < .82


def test_near_things_hide_far_ones(tmp_path):
    W.isosurface(BALL, 30, color="orange"); W.path3d([38, 42], [-95, -95], [7, 7], color="#00ff00", width=8); W.look_box(37.9, 42.1, -98.2, -91.8); a = grab(tmp_path); green = (a[..., 1] > 200) & (a[..., 0] < 80); alone = green.sum(); W.layer("Ball 30 dBZ").visible = False; W.look_box(37.9, 42.1, -98.2, -91.8); a = grab(tmp_path); assert alone < .75 * ((a[..., 1] > 200) & (a[..., 0] < 80)).sum()


def test_see_through_layers_let_the_ground_show(tmp_path):
    f = W.Field(np.zeros((50, 50)), np.linspace(45, 35, 50)[:, None] * np.ones((1, 50)), np.linspace(-102, -88, 50) * np.ones((50, 1)), "Flat", "K"); W.show(f, cmap="Blues", range=(-10, 0)); l = W.isosurface(BALL, 30, color="red"); W.look_box(36, 44, -101, -89); full = grab(tmp_path); l.opacity = .4; half = grab(tmp_path); l.visible = False; mid = np.s_[130:170, 180:220]; assert full[mid][..., 2].mean() < half[mid][..., 2].mean()


def test_mist_has_its_own_colors_and_a_loop_becomes_a_gif(tmp_path):
    W.volume_render(BALL, range=(0, 60), density=2); a = grab(tmp_path); s = a.max(-1) - a.min(-1); mid = s[90:210, 130:270]; assert (mid > 60).mean() > .5 and (s[-30:, :40] > 60).mean() == 0; W.clear(); W.volume_render([BALL, BALL.like(BALL.values - 25)], range=(0, 60)); g = Image.open(W.save_picture(tmp_path / "l.gif", 200, 150)); assert g.n_frames == 2


def test_flat_maps_follow_look(tmp_path):
    la, lo = np.meshgrid(np.linspace(60, 20, 80), np.linspace(-120, -60, 120), indexing="ij"); W.show(W.Field(np.where(lo < -90, 0.0, 1.0), la, lo, "Halves", "K"), cmap="coolwarm", range=(0, 1)); W.look(40, -90, zoom=5); a = grab(tmp_path); assert a[150, 80, 2] > 150 > a[150, 80, 0] and a[150, 320, 0] > 150 > a[150, 320, 2]


def test_an_old_script_can_save_three_dimensions(tmp_path):
    from weather import classic
    p = classic.buildWindow(width=400, height=300)[0]; p._use(); W.isosurface(BALL, 30, color="orange"); p.captureImage(str(tmp_path / "c.png"), verbose=False); assert orange(np.asarray(Image.open(tmp_path / "c.png").convert("RGB")).astype(int)).sum() > 3000


def test_mistakes(tmp_path):
    with pytest.raises(ValueError, match="nothing on the map"): W.save_picture(tmp_path / "a.png")
    W.isosurface(BALL, 30)
    with pytest.raises(ValueError, match="end in"): W.save_picture(tmp_path / "a.bmp")
