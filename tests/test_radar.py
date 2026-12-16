import gzip
from types import SimpleNamespace as NS
import numpy as np
import pytest
from weather import nexrad as R


def fake(els=(0.5, 1.5, 3.0, 6.0), n=360, gates=400, start=40.0, value=lambda el, az, j: el * 10, skip=()):
    """A radar volume without a file. Values come from value(elevation, azimuth, gate)."""
    v = R.RadarVolume.__new__(R.RadarVolume); v.site, v.time, v.lat, v.lon, v.alt = "KTLX", "2020-01-01T00:00:00Z", 35.0, -97.0, 0.3
    v.products, v._made, v._navs, v._sweeps = ["reflectivity"], {}, {}, []
    for el in els:
        sw = []
        for i in range(n):
            az = (start + i * 360 / n) % 360
            if i in skip: continue
            sw.append((NS(az_angle=az, el_angle=el), {b"REF": (NS(first_gate=0.0, gate_width=0.5), np.full(gates, value(el, az, 0), "f4"))}))
        v._sweeps.append(sw)
    return v


def test_beam_matches_published_heights():
    s, h = R.beam(np.array([100.0, 200.0]), 0.5)                  # 4/3 earth radius: about 1.46 km at 100 km, 4.1 km at 200 km
    assert h == pytest.approx([1.46, 4.10], abs=0.02) and s[0] == pytest.approx(99.98, abs=0.02)
def test_north_is_north():
    v = fake(value=lambda el, az, j: az); f = v["reflectivity"]
    assert f.at(36, -97) in (0, 359, 1, 360) and abs(f.at(35, -96) - 90) < 2 and abs(f.at(34, -97) - 180) < 2 and abs(f.at(35, -98) - 270) < 2
def test_sweep_closes_the_circle():
    f = fake()["reflectivity"]; assert f.shape == (361, 400) and np.allclose(f.lat[0], f.lat[-1], atol=1e-4)
def test_skipped_rays_stay_empty():
    v = fake(skip=range(100, 120)); f = v["reflectivity"]; assert np.isnan(f.values[:, 50]).sum() == 20 and f.shape[0] == 361
def test_extra_rays_past_a_full_turn_are_dropped():
    v = fake(n=360); v._sweeps = [s + s[:7] for s in v._sweeps]; assert v["reflectivity"].shape[0] == 361
def test_low_tilt_keeps_the_longer_scan():
    v = fake(els=(0.5, 1.5)); short = [(h, {b"REF": (m[b"REF"][0], m[b"REF"][1][:100])}) for h, m in v._sweeps[0]]; v._sweeps.insert(1, short)
    assert v.tilts() == [0.5, 1.5] and v["reflectivity"].shape[1] == 400
def test_composite_is_the_strongest_tilt():
    f = fake().composite(size=100, step=2); assert f.at(35.3, -97.0) == 60
def test_cappi_blends_between_tilts():
    v = fake(); s = 80.0; phi = s / R.EARTH; h = []
    for el in (1.5, 3.0):
        e = np.radians(el); h.append(R.beam((R.EARTH + .3) * np.sin(phi) / np.cos(e + phi), el, .3)[1])
    f = v.cappi((h[0] + h[1]) / 2, size=100, step=1); assert f.values[100, 180] == pytest.approx(22.5, abs=0.1)     # 80 km east
def test_nothing_above_the_highest_beam():
    x, z, v = fake().slice((35.0, -96.9), (35.0, -96.2), top=30); assert np.isnan(v[-1, :200]).all() and np.isfinite(v[5:20, 100:300]).any()
def test_unknown_names_are_explained():
    v = fake()
    with pytest.raises(KeyError, match="Products"): v["rain"]
    with pytest.raises(KeyError, match="no velocity"): v["velocity"]
    with pytest.raises(IndexError, match="0 to 3"): v.get("reflectivity", 9)
def test_station_names():
    with pytest.raises(ValueError, match="four letters"): R.scans("../x")
    assert len(R.SITES) > 150 and -180 < R.SITES["KTLX"]["lon"] < -97
def test_layer_changes_tilt_and_product():
    from weather import session as S
    v = fake(); l = S.show(v); assert l.tilt == 0 and l.hide_below == 5 and l.range == (-32, 94.5)
    l.tilt = 2; assert l.tilt == 2 and "3.0°" in l.name and S.state()["panels"][-1]["layers"][-1]["radar"]["tilts"] == [0.5, 1.5, 3.0, 6.0]
    S.clear()


@pytest.fixture(scope="module")
def moore():
    try: return R._fetch("2013/05/20/KTLX/KTLX20130520_201643_V06.gz")
    except OSError: pytest.skip("needs the internet")
def test_moore_matches_mcidasv_reader(moore):
    """Figures from McIDAS-V's netCDF-Java reader for the same sweep: 195199 echoes, -23.5 to 69.5 dBZ."""
    assert R.is_level2(moore); v = R.RadarVolume(moore.read_bytes(), moore.name); f = v["reflectivity"]
    assert np.isfinite(f.values[:-1]).sum() == 195199 and (f.min(), f.max()) == (-23.5, 69.5) and len(v.tilts()) == 14
    assert v.composite().max() >= 60 and v["velocity"].min() == -26
