"""The data engine itself: McIDAS-V's readers, through Java. Skipped when there is no McIDAS-V build."""
import numpy as np
import pytest
import weather as W
from weather import bundle
from weather.engine import engine

pytestmark = pytest.mark.skipif(not engine.ready(), reason="no McIDAS-V build")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A small forecast file: temperature falls with height and latitude, wind is even."""
    import netCDF4
    p = tmp_path_factory.mktemp("nc") / "run.nc"; la, lo, z = np.arange(60, 19, -1.), np.arange(230., 301.), np.array([1000., 850, 700, 500, 300, 200, 100])
    with netCDF4.Dataset(p, "w") as d:
        for n, v, u in (("lat", la, "degrees_north"), ("lon", lo, "degrees_east"), ("isobaric", z, "hPa")): d.createDimension(n, len(v)); x = d.createVariable(n, "f8", (n,)); x[:] = v; x.units = u
        d.variables["isobaric"].positive = "down"; d.variables["isobaric"].axis = "Z"; d.createDimension("time", 3); t = d.createVariable("time", "f8", ("time",)); t[:] = [0, 6, 12]; t.units = "hours since 2024-01-01 00:00:00"; t.standard_name = "time"; d.Conventions = "CF-1.6"; H = 44330 * (1 - (z / 1013.25) ** .1903)
        for n, u, f in (("Temperature_isobaric", "K", lambda k, Z, Y: 300 - 6.5e-3 * H[Z] - .5 * (Y - 20) + k), ("u-component_of_wind_isobaric", "m/s", lambda k, Z, Y: 10 + H[Z] / 250 + 0 * Y), ("v-component_of_wind_isobaric", "m/s", lambda k, Z, Y: 0 * Y), ("Relative_humidity_isobaric", "%", lambda k, Z, Y: 50 + 0 * Y), ("Geopotential_height_isobaric", "gpm", lambda k, Z, Y: H[Z] + 0 * Y)):
            x = d.createVariable(n, "f4", ("time", "isobaric", "lat", "lon"), fill_value=-9999.); x.units = u; x.long_name = n.replace("_", " ")
            for k in range(3):
                for Z in range(7): x[k, Z] = np.broadcast_to(np.asarray(f(k, Z, la))[:, None], (41, 71))
    return W.load(p)


def test_fields_and_places(run):
    f = run.get("Temperature_isobaric", level=500, time=1); assert f.unit == "K" and f.shape == (41, 71) and f.at(40, -100) == pytest.approx(300 - 6.5e-3 * 44330 * (1 - (500 / 1013.25) ** .1903) - 10 + 1, abs=.01) and f.lon.min() == -130 and f.time.startswith("2024-01-01T06")
def test_columns_and_soundings(run): assert run.along("u-component_of_wind_isobaric", 40.5, -99.5)[0, :, 0] == pytest.approx(run.along("u-component_of_wind_isobaric", 30, -120)[0, :, 0]); s = run.sounding(40, -100); assert s.p[0] == 1000 and s.u[0] == pytest.approx(10 * 1.944 + .9, abs=1.5)
def test_three_dimensions(run):
    v = run.volume("u-component_of_wind_isobaric", south=30, north=50, west=-110, east=-90); assert v.shape == (7, 21, 21) and v.height.shape == v.shape; l = W.isosurface(v, 40); p = np.fromfile(W.session.BLOBS / l._s["frames"][0]["points"], "<f4").reshape(-1, 7); assert p[:, 2] == pytest.approx(7500, abs=30)
    t = W.trajectories(run, (40, -110), level=1000, hours=6); assert t.lon[0, -1] > -110 + 2
def test_sections(run):
    from weather.plots import _section_spec
    s = _section_spec(run, "Temperature_isobaric", (50, -100), (30, -100)); assert s["nx"] == 240 and s["values"][0] < s["values"][239]
def test_old_names(run): assert bundle.level(run, "Temperature_isobaric", 850).mean() > bundle.level(run, "Temperature_isobaric", 300).mean()
def test_the_old_way_in(run, monkeypatch):
    from weather import classic
    monkeypatch.setattr(classic, "_load", lambda p: run); t = classic.loadGrid("run.nc", "Temperature_isobaric", level="850 hPa", time=2); assert t["units"] == "K" and t["level"] == 850 and len(t["times"]) == 3; l = classic.activeDisplay().createLayer("Color-Shaded Plan View", t); l.setDisplayUnit("celsius"); assert l.getData().unit == "celsius"
def test_mistakes(run, tmp_path):
    with pytest.raises(KeyError): run.get("Nope")
    (tmp_path / "x.nc").write_bytes(b"not a file")
    with pytest.raises(ValueError, match="readers"): W.load(tmp_path / "x.nc")
