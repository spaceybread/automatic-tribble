"""Himawari, Meteosat, the polar satellites, CALIPSO, CloudSat and curtains, on small files made here in the real formats."""
import bz2, datetime as dt, struct
import numpy as np
import pytest
import weather as W
from weather import curtain as C, geo, leo, session as S


# ---------- Himawari
def hsd(band=13, seg=5, n=10, nx=550, ny=55, count=1000):
    """A Himawari segment, as laid out in the HSD guide, for a tenth-size disk."""
    b = []; pad = lambda q, size: q + b"\0" * (size - len(q)); mjd = 59840.125
    b.append(pad(struct.pack("<BHHB16s16s4s2sH", 1, 282, 11, 0, b"Himawari-9", b"MSC", b"FLDK", b"RR", 300) + struct.pack("<d", mjd), 282)); b.append(pad(struct.pack("<BHHHHB", 2, 50, 16, nx, ny, 0), 50)); k = 20466275 // 10
    b.append(pad(struct.pack("<BHdIIffddd", 3, 127, 140.7, k, k, 275.5, 275.5, 42164.0, 6378.137, 6356.7523), 127)); b.append(pad(struct.pack("<BH", 4, 139), 139)); cal = struct.pack("<BHHdHHHdd", 5, 147, band, 10.4073 if band > 6 else .47, 12, 65535, 65534, -.0037, 15.2) if band > 6 else struct.pack("<BHHdHHHdd", 5, 147, band, .47, 11, 65535, 65534, .37, -7.5)
    b.append(pad(cal + struct.pack("<ddd", -.1, 1.0005, -1.8e-6) if band > 6 else cal + struct.pack("<d", .0015), 147)); b.append(pad(struct.pack("<BH", 6, 259), 259)); b.append(pad(struct.pack("<BHBBH", 7, 47, n, seg, (seg - 1) * ny + 1), 47)); b.append(pad(struct.pack("<BH", 8, 81), 81)); b.append(pad(struct.pack("<BH", 9, 45), 45)); b.append(pad(struct.pack("<BI", 10, 47), 47)); b.append(pad(struct.pack("<BH", 11, 259), 259))
    v = np.full((ny, nx), count, "<u2"); v[0, 0] = 65534; return b"".join(b) + v.tobytes()


def test_himawari_segments_join_and_land_in_place(tmp_path):
    for s in (5, 6): (tmp_path / f"HS_H09_20220918_0300_B13_FLDK_R20_S{s:02d}10.DAT.bz2").write_bytes(bz2.compress(hsd(seg=s, count=1000 if s == 5 else 1500)))
    f = W.load(sorted(tmp_path.glob("*.bz2"))); assert f.shape == (110, 550) and f.unit == "K" and f.time == "2022-09-18T03:00:00Z" and "Himawari-9" in f.name; r = 15.2 - .0037 * 1000; t = geo.H * geo.C / (geo.K * 10.4073e-6 * np.log(2 * geo.H * geo.C ** 2 / ((10.4073e-6) ** 5 * r * 1e6) + 1)); assert f.at(3, 140.7) == pytest.approx(-.1 + 1.0005 * t - 1.8e-6 * t * t, abs=.01) and f.at(-3, 140.7) < f.at(3, 140.7)
    c = f.nearest(0, 140.7); assert abs(c[0] - 54.5) <= 1 and abs(c[1] - 274.5) <= 1 and np.isnan(f.values[0, 0])
def test_himawari_visible_and_mistakes(tmp_path):
    p = tmp_path / "HS_H09_20220918_0300_B01_FLDK_R10_S0510.DAT"; p.write_bytes(hsd(1)); f = W.load(p); assert f.unit == "%" and f.at(1, 141) == pytest.approx((.37 * 1000 - 7.5) * .0015 * 100, rel=1e-4); p.write_bytes(hsd(1)[:5000])
    with pytest.raises(ValueError, match="not complete"): W.load(p)
def test_himawari_fetches_only_the_strips_it_needs(monkeypatch):
    asked = []; t = dt.datetime(2022, 9, 18, 3, tzinfo=dt.timezone.utc); monkeypatch.setattr(geo, "_ahi_keys", lambda q, b: [f"x_S{i:02d}10.DAT.bz2" for i in range(1, 11)] if q == t else []); monkeypatch.setattr(geo, "_ahi_get", lambda k, q: asked.append(int(k[3:5])) or hsd(seg=int(k[3:5]))); f = W.himawari(13, "2022-09-18 03:17", south=20, north=40); assert set(asked) == {2, 3, 4, 5} and np.nanmin(f.lat) < 20 and np.nanmax(f.lat) > 40; asked.clear(); W.himawari(13, "2022-09-18 03:17"); assert len(asked) == 10
    with pytest.raises(ValueError, match="three hours"): W.himawari(13, "2022-09-19 03:17")


# ---------- Meteosat
def hrit(seg, value, channel=9, flag="_", nx=3712, ny=464):
    v = np.full((ny, nx), value, "u2").reshape(-1, 4); p = np.stack([v[:, 0] >> 2, (v[:, 0] & 3) << 6 | v[:, 1] >> 4, (v[:, 1] & 15) << 4 | v[:, 2] >> 6, (v[:, 2] & 63) << 2 | v[:, 3] >> 8, v[:, 3] & 255], 1).astype("u1").tobytes(); a = struct.pack(">BHBHHB", 1, 9, 10, nx, ny, 0); b = struct.pack(">BH32siiii", 2, 51, b"geos(+000.0)", -13642337, -13642337, 1856, 1856); c = struct.pack(">BHHBHHHB", 128, 14, 324, channel, seg, 1, 8, 0) + b"\0"; c = c[:1] + struct.pack(">H", len(c)) + c[3:]; n = 16 + len(a) + len(b) + len(c); return struct.pack(">BHBIQ", 0, 16, 0, n, len(p) * 8) + a + b + c + p
def scene(d, flag="_"):
    cal = np.tile([[.2, -10.]], (12, 1)); cal[8] = .205, -10.4568; pro = struct.pack(">BHBIQ", 0, 16, 128, 16, 0) + b"\0" * 387065 + cal.astype(">f8").tobytes() + b"\0" * 100; name = lambda ch, s: f"H-000-MSG4__-MSG4________-{ch}-{s}-201802281500-{flag}_"; (d / name("_________", "PRO______")).write_bytes(pro)
    for s, v in ((4, 500), (5, 700)): (d / name("IR_108___", f"{s:06d}___")).write_bytes(hrit(s, v))
def test_meteosat_scan_from_its_folder(tmp_path):
    scene(tmp_path); c = W.load(tmp_path); f = c["IR_108"]; assert c.keys() == ["IR_108"] and f.shape == (928, 3712) and f.time == "2018-02-28T15:00:00Z"; nu, a, b = geo.MSG[324][1][9]; t = lambda q: (geo.C2 * nu / np.log(1 + geo.C1 * nu ** 3 / (q * .205 - 10.4568)) - b) / a; assert f.at(5, 10) == pytest.approx(t(700), abs=.01) and f.at(-5, 10) == pytest.approx(t(500), abs=.01)          # strips count up from the south
    assert f.at(5, 10) > f.at(-5, 10) and f.lat[0, 1800] > f.lat[-1, 1800] and f.lon[464, 100] < f.lon[464, 3600]
def test_compressed_or_incomplete_meteosat_is_explained(tmp_path):
    scene(tmp_path, "C")
    with pytest.raises(ValueError, match="compressed"): W.load(tmp_path)["IR_108"]
    next(tmp_path.glob("*PRO*")).unlink()
    with pytest.raises(ValueError, match="prologue"): W.load(next(tmp_path.glob("*IR_108*")))


# ---------- polar satellites
TAG = "j01_d20261215_t0740309_e0741555_b47017_c20261215081529133000_oebc_ops.h5"
def h5(p, group, **v):
    import h5py
    with h5py.File(p, "w") as h:
        for k, a in v.items(): h[f"All_Data/{group}/{k}"] = a
def place(ny, nx): return np.meshgrid(np.linspace(30, 35, ny), np.linspace(-95, -85, nx), indexing="ij")
def test_night_lights(tmp_path):
    la, lo = place(32, 800); r = np.full((32, 800), 1e-10, "f4"); r[10, 400] = 1e-7; r[:, 0] = -999.3; sz = np.where(lo > -87, 60., 120.).astype("f4"); r[lo > -87] = 1e-4; h5(tmp_path / f"SVDNB_{TAG}", "VIIRS-DNB-SDR_All", Radiance=r, NumberOfScans=np.array([2])); h5(tmp_path / f"GDNBO_{TAG}", "VIIRS-DNB-GEO_All", Latitude=la, Longitude=lo, SolarZenithAngle=sz, LunarZenithAngle=sz, MoonIllumFraction=np.array([40.], "f4"))
    c = W.load(tmp_path / f"SVDNB_{TAG}"); f = c["Radiance"]; assert f.unit == "nW/cm²/sr" and f.values[10, 400] == pytest.approx(100) and np.isnan(f.values[0, 0]) and c.moon == 40; v = c["Night view"].values; assert v[10, 400] > v[10, 300] and np.nanmax(v) <= 1 and np.nanmin(v) >= 0
    (tmp_path / f"GDNBO_{TAG}").unlink()
    with pytest.raises(ValueError, match="latitude and longitude"): W.load(tmp_path / f"SVDNB_{TAG}")
def test_microwaves(tmp_path):
    la, lo = place(12, 96); b = np.stack([la + k for k in range(5)], -1); raw = np.broadcast_to(np.arange(22) * 100 + 20000, (12, 96, 22)).astype("u2").copy(); raw[0, 0] = 65535; h5(tmp_path / f"SATMS_{TAG}", "ATMS-SDR_All", BrightnessTemperature=raw, BrightnessTemperatureFactors=np.array([.01, 10.], "f4")); h5(tmp_path / f"GATMO_{TAG}", "ATMS-SDR-GEO_All", BeamLatitude=b.astype("f4"), BeamLongitude=np.repeat(lo[..., None], 5, -1).astype("f4"))
    g = W.load(tmp_path / f"SATMS_{TAG}"); assert g[1].values[5, 5] == pytest.approx(210) and g["22"].values[5, 5] == pytest.approx(231) and np.isnan(g["1"].values[0, 0]) and "88.2 GHz" in g["16"].name and g["18"].lat[0, 0] - g["1"].lat[0, 0] == pytest.approx(4); x, y = g.spectrum(pixel=(5, 5)); assert x.tolist() == list(range(1, 23)) and y[21] == pytest.approx(231); W.show(g["16"]); assert S.state()["granules"] and "88.2 GHz" in next(iter(S.state()["granules"].values()))["labels"][15]
def test_one_band_in_several_files(tmp_path):
    la, lo = place(16, 100); t2 = TAG.replace("t0740309_e0741555", "t0741568_e0743213")
    for t, k in ((TAG, 0), (t2, 5)): h5(tmp_path / f"SVM15_{t}", "VIIRS-M15-SDR_All", BrightnessTemperature=np.full((16, 100), 30000, "u2"), BrightnessTemperatureFactors=np.array([.01, -20.], "f4")); h5(tmp_path / f"GMTCO_{t}", "VIIRS-MOD-GEO-TC_All", Latitude=la + k, Longitude=lo)
    f = W.load(sorted(tmp_path.glob("SVM15*"))); assert f.shape == (32, 100) and f.values[0, 0] == pytest.approx(280) and f.lat[16, 0] == 35 and f.scan == 16
def test_satellite_soundings(tmp_path):
    import netCDF4; p = tmp_path / "NUCAPS-EDR_v3r2_j01_s202612150740349_e202612150741047_c202612150822280.nc"; n = 60; pr = np.tile(np.geomspace(1, 1100, 100), (n, 1)); la, lo = place(2, 30); T = np.clip(290 * (pr / 1000) ** .19, 210, None)
    with netCDF4.Dataset(p, "w") as d:
        d.createDimension("n", n); d.createDimension("z", 100)
        for k, a in dict(Latitude=la.ravel(), Longitude=lo.ravel(), Time=np.full(n, 1.8e12), Pressure=pr, Temperature=T, H2O_MR=np.where(pr > 300, .006, 1e-5), Surface_Pressure=np.full(n, 1000.), Quality_Flag=np.r_[np.ones(10), np.zeros(50)], Topography=np.full(n, 100.)).items(): d.createVariable(k, "f8", ("n", "z")[:np.ndim(a)])[:] = a
    g = W.load(p); assert len(g) == 60 and int((g.good == 0).sum()) == 50; f = g.get("Temperature", 500); assert f.shape == (2, 30) and f.values[1, 5] == pytest.approx(290 * .5 ** .19, abs=.2) and np.isnan(f.values[0, 0]); s = g.sounding(30, -89); assert s.p[0] <= 1000 and s.z[0] == pytest.approx(100) and 5200 < np.interp(-500, -s.p, s.z) < 5900 and 4 < s.td[0] < 8 and s.indices
    with pytest.raises(ValueError, match="away"): g.sounding(-30, 100)
def test_fires(tmp_path):
    import netCDF4; p = tmp_path / "EFIRE-VIIRSI_v1r3_n20_s202612150740309_e202612150741555_c202612150824088.nc"
    with netCDF4.Dataset(p, "w") as d:
        d.createDimension("n", 3)
        for k, a in dict(FP_Latitude=[10, 11, -999], FP_Longitude=[20, 21, -999], FP_FireRadiativePower=[5, -99, 1], FP_BT4um=[330, 340, 1]).items(): d.createVariable(k, "f4", ("n",))[:] = a
    t = W.load(p); assert len(t) == 2 and t.power[0] == 5 and np.isnan(t.power[1]); assert len(W.show_fires(t)._s["frames"]) == 1
def test_the_last_pass_that_fits(monkeypatch):
    import pandas as pd; import sys; O = sys.modules['weather.orbit']; ts = pd.to_datetime(["2026-12-14 08:00", "2026-12-14 20:00", "2026-12-15 07:40"], utc=True); monkeypatch.setattr(O, "orbit", lambda s: type("X", (), {"passes": lambda self, *a, **k: pd.DataFrame({"highest": ts})})()); asked = []
    def keys(s, q, a, b): asked.append((q, a)); return [f"https://x/{'GMTCO' if 'GEO' in q else 'SVM15'}_{TAG}"]
    monkeypatch.setattr(leo, "_keys", keys); monkeypatch.setattr(leo, "_get", lambda u: u); monkeypatch.setattr(leo, "read_band", lambda f: f); r = W.polar("m15", 35, -97, "2026-12-15 12:00"); assert r == [f"https://x/SVM15_{TAG}"] and asked[0][1].hour == 7; asked.clear(); W.polar("m15", 35, -97, "2026-12-15 12:00", day=True); assert asked[0][1].hour == 19
    with pytest.raises(ValueError, match="product"): W.polar("fog", 0, 0)
    with pytest.raises(ValueError, match="satellite"): W.polar("dnb", 0, 0, satellite="GOES 16")


# ---------- curtains
pyhdf = pytest.importorskip("pyhdf")
def hdf(p, sets, tables=()):
    from pyhdf.HDF import HC, HDF; from pyhdf.SD import SD, SDC; import pyhdf.VS  # noqa: F401
    s = SD(str(p), SDC.WRITE | SDC.CREATE)
    for k, a in sets.items(): a = np.asarray(a); d = s.create(k, {"u2": SDC.UINT16, "f4": SDC.FLOAT32, "i2": SDC.INT16, "i1": SDC.INT8}[a.dtype.str[1:]], a.shape); d[:] = a; d.endaccess()
    s.end()
    if tables:
        h = HDF(str(p), HC.WRITE); v = h.vstart()
        for k, a in tables.items(): t = v.create(k, ((k, HC.FLOAT32, 1),)); t.write([[float(x)] for x in a]); t.detach()
        v.end(); h.close()
def test_lidar_mask_lands_at_the_right_heights(tmp_path):
    """Flags are packed as three height bands with different sampling. Put a cloud in each and look where it comes out."""
    f = np.ones((20, 5515), "u2"); f[:, 0:55] = 4 | 8; f[:, 165 + 100] = 2; f[:, 1165 + 145 + 290 * 7] = 3 | 16; p = tmp_path / "CAL_LID_L2_VFM-Standard-V4-51.2019-07-12T04-47-04ZD.hdf"; hdf(p, {"Feature_Classification_Flags": f, "Latitude": np.linspace(10, 20, 20, dtype="f4")[:, None], "Longitude": np.linspace(179, 181, 20, dtype="f4")[:, None]}); c = W.load(p); assert c.values.shape == (300, 545) and c.time == "2019-07-12T04:47:04Z"; z = c.height; at = lambda i, km: c.values[i, np.abs(z - km).argmin()]
    assert z[0] < z[-1] and z.max() == pytest.approx(30.01, abs=.01) and z.min() == pytest.approx(-.485, abs=.01) and at(0, 25) == 4 and at(14, 25) == 1 and at(1, 14.17) == 2 and at(7, 14.17) == 1 and at(7, 3.835) == 3 and at(6, 3.835) == 1
    l = W.show_curtain(c); assert l._s["classes"][2] == "Cloud" and l.range == (-.5, 7.5) and np.ptp(c.lon) < 3
def test_lidar_backscatter(tmp_path):
    z = np.linspace(40, -2, 583); b = np.full((60, 583), .001, "f4"); b[:, 300] = .02; b[0] = -9999; p = tmp_path / "CAL_LID_L1-Standard-V4-51.2019-07-12T04-47-04ZD.hdf"; hdf(p, {"Total_Attenuated_Backscatter_532": b, "Latitude": np.linspace(10, 11, 60, dtype="f4")[:, None], "Longitude": np.full((60, 1), 50, "f4")}, {"Lidar_Data_Altitudes": z}); c = W.load(p); assert c.values.shape == (4, 583) and c.values[0, np.abs(c.height - z[300]).argmin()] == pytest.approx(.02)
def test_cloud_radar(tmp_path):
    n = 50; z = np.tile(np.linspace(25000, -4800, 125).astype("i2"), (n, 1)); d = np.full((n, 125), -8888, "i2"); d[:, 60] = 1500; d[:, 61] = 900; m = np.zeros((n, 125), "i1"); m[:, 60] = 40; p = tmp_path / "2010128055614_21420_CS_2B-GEOPROF_GRANULE_P_R04_E03.hdf"; hdf(p, {"Height": z, "Radar_Reflectivity": d, "CPR_Cloud_mask": m}, {"Latitude": np.linspace(0, 5, n), "Longitude": np.linspace(100, 101, n)}); c = W.load(p); assert c.time == "2010-05-08T05:56:14Z" and np.nanmax(c.values) == 15 and np.isfinite(c.values).sum() == n and c.height[0][np.isfinite(c.values[0])][0] == pytest.approx(z[0, 60] / 1000)
def make(): z = np.linspace(0, 15, 31); la = np.linspace(38, 42, 80); return W.Curtain(np.where(z < 8, 1., 5.) * np.ones((80, 1)), la, np.full(80, -95.), z, "Test", "K", "2024-05-06T00:00:00Z")
def test_curtains_stand_on_the_map(tmp_path):
    from PIL import Image
    c = make(); W.show_curtain(c, cmap="bwr", range=(1, 5)); W.look_box(37, 43, -99, -91); a = np.asarray(Image.open(W.save_picture(tmp_path / "c.png", 500, 400, tilt=60, turn=-70))).astype(int); red, blue = (a[..., 0] > 200) & (a[..., 2] < 80), (a[..., 2] > 200) & (a[..., 0] < 80); assert red.sum() > 800 and blue.sum() > 800 and np.where(red)[0].mean() < np.where(blue)[0].mean(); assert c.part(south=40).lat.min() >= 40 and c.distance[-1] == pytest.approx(444, abs=2)
    s = C._curtain_spec(c); v = np.array(s["values"], float).reshape(s["ny"], s["nx"]); assert v[0].mean() == 1 and v[-1].mean() == 5 and s["xt"][0][1] == "38.0°N 95.0°W"
def test_curtain_mistakes():
    with pytest.raises(ValueError, match="places each"): W.Curtain(np.ones((5, 5)), [1], [1], np.arange(5))
    with pytest.raises(ValueError, match="does not go"): make().part(south=80)
    with pytest.raises(TypeError, match="needs a Curtain"): W.show_curtain(np.ones((3, 3)))
