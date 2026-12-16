"""Bundles, described in the same XML that McIDAS-V writes."""
import base64, struct, zipfile
import numpy as np
import pytest
import weather as W
from weather import Field, bundle, javaxml, oldproj
from weather.bundle import Bundle


def obj(cls, _args="", **p): return f'<object class="x.{cls}">' + (f"<constructor>{_args}</constructor>" if _args else "") + "".join(f'<property name="{k}">{v}</property>' for k, v in p.items()) + "</object>"
def s(t): return f"<string><![CDATA[{t}]]></string>"
def d(x): return f"<double>{x}</double>"
def lst(*x): return '<object class="java.util.ArrayList">' + "".join(f'<method name="add">{i}</method>' for i in x) + "</object>"
def tab(**k): return '<object class="java.util.Hashtable">' + "".join(f'<method name="put">{s(a)}{b}</method>' for a, b in k.items()) + "</object>"
def floats(a): a = np.asarray(a, ">f4"); return f"<parray class=\"float\">{base64.b64encode(bytes.fromhex('aced000575720002') + b'[F' + bytes.fromhex('0b9c818922e00c42') + bytes.fromhex('0200007870') + struct.pack('>i', len(a)) + a.tobytes()).decode()}</parray>".replace("<parray class=\"float\">", "<string>").replace("</parray>", "</string>")
def real(v, name=""): return obj("Real", (f'<object class="x.RealType">{lst(s(name))}</object>' if name else obj("RealType")) + d(v))
GRID = obj("DodsGeoGridDataSource", Sources=lst(s("http://thredds.ucar.edu/thredds/dodsC/grib/NCEP/GFS/CONUS_80km/GFS_CONUS_80km_20160608_0600.grib1")), Name=s("GFS"))
def choice(name, src=GRID): return obj("DirectDataChoice", DataSource=src, Name=s(name), Id=s(name))
def wind(f="createWindSpeed", n="windspeed"): return obj("DerivedDataChoice", Name=s(n), Formula=s(f"DerivedGridFactory.{f} (D1, D2)"), Choices=lst(choice("u-component_of_wind_isobaric"), choice("v-component_of_wind_isobaric")))
def rng(a, b): return obj("Range", Min=d(a), Max=d(b))
PROJ = obj("ProjectionCoordinateSystem", obj("LambertConformal", ParellelOne=d(25), ParellelTwo=d(25), OriginLat=d(25), OriginLon=d(-95), DefaultMapArea=obj("ProjectionRect", d(-4264) + d(-872) + d(3294) + d(4410))))
def make(tmp, controls, views=None, sources="", name="t.mcv"): p = tmp / name; p.write_text('<?xml version="1.0" encoding="ISO-8859-1"?>\n' + tab(datasources=lst(sources or GRID), displaycontrols=lst(*controls), viewmanagers=lst(*(views or [obj("MapViewManager", UniqueId=s("v1"), Name=s("Panel 1"), MainProjection=PROJ)])))); return p


class Forecast:
    """A stand-in for the forecast a bundle points at, with today's names."""
    variables = {k: {"levels": [100000., 85000., 50000.], "levelUnit": "Pa"} for k in ("Temperature_isobaric", "u-component_of_wind_isobaric", "v-component_of_wind_isobaric")}
    def get(self, v, level=None, time=None): la, lo = np.meshgrid(np.linspace(50, 30, 21), np.linspace(-110, -80, 31), indexing="ij"); return Field(la + 240 if v[0] == "T" else lo + 110, la, lo, v, "K" if v[0] == "T" else "m/s", "2024-01-01T00:00:00Z")
    def volume(self, v, **k): from weather import Volume; h = np.linspace(0, 12, 8); return Volume(h[:, None, None] * np.ones((8, 21, 31)) * 5, h, np.linspace(30, 50, 21), np.linspace(-110, -80, 31), v, "m/s")


@pytest.fixture
def forecast(monkeypatch): monkeypatch.setattr(W, "load", lambda p: Forecast()); return Forecast()


def test_a_forecast_bundle_becomes_python(tmp_path, forecast, capsys):
    vs = [obj("MapViewManager", UniqueId=s(f"v{i}"), Name=s(n), MainProjection=PROJ) for i, n in ((1, "Cold"), (2, "Jet"))]
    p = make(tmp_path, [obj("ColorPlanViewControl", DataChoices=lst(choice("Temperature_isobaric")), DefaultView=s("v1"), DisplayUnitName=s("celsius"), Range=rng(-60, 20), ColorTable=obj("ColorTable", Name=s("Gray scale")), Level=real(500)),
        obj("ContourPlanViewControl", DataChoices=lst(choice("Temperature_isobaric")), DefaultView=s("v1"), ContourInfo=obj("ContourInfo", Min=d(240), Max=d(300), Interval=d(10)), Level=obj("TwoFacedObject", Id=real(850))),
        obj("FlowPlanViewControl", DataChoices=lst(wind("createFlowVectors", "flowvectors")), DefaultView=s("v2"), Streamlines="<boolean>true</boolean>", Level=real(500)),
        obj("ThreeDSurfaceControl", DataChoices=lst(wind()), DefaultView=s("v2"), SurfaceValue=d(40), DisplayUnitName=s("m/s")), obj("MapDisplayControl")], vs)
    c = W.bundle_to_python(p, save=tmp_path / "o.py"); compile(c, "x", "exec"); assert "GFS/CONUS_80km/Best" in c and "no longer on the server" in c and "# Jet" in c and "style='flow'" in c and "levels=np.arange(240, 305, 10)" in c and "cmap='Gray scale', range=(-60, 20)" in c and (tmp_path / "o.py").read_text() == c
    b = W.open_bundle(p); assert "4 layers on 2 maps" in capsys.readouterr().out and [len(q.layers) for q in W.panels] == [2, 2] and W.panels[0].layers[0].field.unit == "celsius" and W.panels[1].layers[-1]._s["kind"] in ("solid", "wind") and W.panels[0].view["box"][0] < -120 and "2 panels" in repr(b)
def test_one_bad_layer_does_not_stop_the_rest(tmp_path, forecast, capsys):
    p = make(tmp_path, [obj("ColorPlanViewControl", DisplayName=s("Good"), DataChoices=lst(choice("Temperature_isobaric"))), obj("ColorPlanViewControl", DataChoices=lst(choice("No_such_thing_here"))), obj("MysteryControl", DisplayName=s("Odd one"), DataChoices=lst(choice("Temperature_isobaric"))), obj("ColorPlanViewControl", DisplayName=s("Formula"), DataChoices=lst(wind("somethingElse", "odd")))]); W.open_bundle(p); t = capsys.readouterr().out; assert "1 layers" in t and "Odd one was left out" in t and "Did not load" in t and "has no counterpart yet" in t
def test_formulas(tmp_path, forecast):
    f = obj("DerivedDataChoice", Name=s("diff"), Formula=s("a-b*2"), UserSelectedChoices=tab(a=choice("Temperature_isobaric"), b=choice("Temperature_isobaric"))); c = W.bundle_to_python(make(tmp_path, [obj("ColorPlanViewControl", DataChoices=lst(f))])); assert "(level(forecast, 'Temperature_isobaric'))-(level(forecast, 'Temperature_isobaric'))*2" in c
def test_color_tables_travel_with_the_bundle(tmp_path, forecast):
    t = obj("ColorTable", Name=s("My own"), Table=f'<array class="[F" length="4">{floats([0, 1])}{floats([0, .5])}{floats([1, 0])}{floats([1, 1])}</array>'); p = make(tmp_path, [obj("ColorPlanViewControl", DataChoices=lst(choice("Temperature_isobaric")), ColorTable=t)]); W.open_bundle(p, quiet=True); assert W.panels[0].layers[0].cmap == "My own" and base64.b64decode(W.session.TABLES["My own"]["rgb"])[:3] == b"\x00\x00\xff"
def test_images_from_a_server(tmp_path):
    u = "adde://lead.unidata.ucar.edu/imagedata?&PORT=112&GROUP=RTIMAGES&DESCRIPTOR=GE-IR&BAND=4&LATLON=35.1 -89.0&PLACE=CENTER&SIZE=486 968&UNIT=TEMP&MAG=1 1&POS="; src = obj("AddeImageParameterDataSource", Name=s("GE-IR - GOES"), ImageList=lst(*(obj("AddeImageDescriptor", Source=s(f"{u}{-i}")) for i in range(5)))); c = W.bundle_to_python(make(tmp_path, [obj("ImagePlanViewControl", DataChoices=lst(choice("ir", src)))], sources=src)); assert "adde('adde.ucar.edu', 'RTIMAGES', 'GE-IR', band=4, unit='TEMP', mag=(1, 1), latlon='35.1 -89', place='CENTER', size='486 968', frames=5)" in c
def test_radar_comes_from_the_archive(tmp_path):
    src = obj("CDMRadarDataSource", Name=s("r"), Sources=lst(*(s(f"https://x/Level2_KAKQ_20240708_{t}.ar2v") for t in ("2157", "2152")))); c = W.bundle_to_python(make(tmp_path, [obj("RadarSweepControl", DataChoices=lst(obj("DirectDataChoice", DataSource=src, Name=s("KAKQ Reflectivity"), Id=obj("ObjectArray", Objects=lst("<int>0</int>", d(.9), s("RadialVelocity[unit:m/s]"))))), Level=real(.9))], sources=src)); assert "radar('KAKQ', '2024-07-08 21:58', frames=2)" in c and "sweeps(kakq_scans, 'velocity', 0.9)" in c
def test_cross_sections_and_drawings(tmp_path):
    at = lambda la, lo: obj("RealTuple", obj("RealTupleType") + lst(real(lo, "Longitude"), real(la, "Latitude"), real(1, "Altitude"))); g = obj("PolyGlyph", Points=lst(obj("EarthLocationTuple", lst(real(22.5, "Latitude"), real(-97.8, "Longitude"))), obj("EarthLocationTuple", lst(real(-72.6, "Longitude"), real(41.3, "Latitude")))), Color=obj("Color", "<int>255</int><int>0</int><int>0</int>")); c = W.bundle_to_python(make(tmp_path, [obj("ContourCrossSectionControl", DataChoices=lst(choice("Temperature_isobaric")), StartPoint=at(57.9, 261.7), EndPoint=at(18.4, 287.7)), obj("ContourCrossSectionControl", DataChoices=lst(choice("Temperature_isobaric")), StartCoord=obj("Coord", X=d(0), Y=d(0)), EndCoord=obj("Coord", X=d(.5), Y=d(0))), obj("DrawingControl", Glyphs=lst(g))]))
    assert "(57.9, -98.3), (18.4, -72.3)" in c and "line([22.5, 41.3], [-97.8, -72.6], color='#ff0000'" in c and c.count("plot_section") == 2
def test_data_packed_inside(tmp_path):
    inner = make(tmp_path, [obj("ColorPlanViewControl", DataChoices=lst(choice("T")))]).read_bytes(); z = tmp_path / "a.mcvz"
    with zipfile.ZipFile(z, "w") as f: f.writestr("a.mcv", inner); f.writestr("data_0_GFS_CONUS_80km_20160608_0600.grib1", b"DATA"); f.writestr("../../escape.txt", b"no")
    b = Bundle(z); p = b.files["data_0_GFS_CONUS_80km_20160608_0600.grib1"]; assert p.read_bytes() == b"DATA" and str(p) in b.code() and b.files["escape.txt"].parent == p.parent
def test_missing_files_say_what_to_do(tmp_path):
    src = obj("GeoGridDataSource", Name=s("Mine"), Sources=lst(s("C:\\Users\\me\\data\\run.nc"))); c = [obj("ColorPlanViewControl", DataChoices=lst(choice("T", src)))]; p = make(tmp_path, c, sources=src); assert "run.nc is not on this computer" in Bundle(p).notes[0]; assert "other.nc" in Bundle(p, data={"mine": "other.nc"}).code(); (tmp_path / "run.nc").write_bytes(b"x"); assert str(tmp_path / "run.nc") in Bundle(p).code()
    with pytest.raises(ValueError, match="could be shown"): W.open_bundle(make(tmp_path, [obj("ColorPlanViewControl")]))
def test_things_that_are_not_bundles(tmp_path):
    for t in (b"hello", b"<a/>", b'<!DOCTYPE x [<!ENTITY a "b">]><object class="java.util.Hashtable"/>'):
        (tmp_path / "x.mcv").write_bytes(t)
        with pytest.raises(ValueError): Bundle(tmp_path / "x.mcv")
    with pytest.raises(FileNotFoundError): Bundle(tmp_path / "none.mcv")
    with pytest.raises(ValueError, match="open_bundle"): W.load(make(tmp_path, []))
def test_nothing_in_a_file_is_run(tmp_path):
    o = javaxml.parse(b'<object class="java.lang.ProcessBuilder"><constructor><string>rm</string></constructor><method name="start"/></object>'); assert isinstance(o, dict) and o.cls == "ProcessBuilder" and o["_args"] == ["rm"]
    evil = "'); import os; os.system('x"; c = W.bundle_to_python(make(tmp_path, [obj("ColorPlanViewControl", DataChoices=lst(choice(evil)))])); import ast; assert all(not isinstance(n, ast.Attribute) or n.attr != "system" for n in ast.walk(ast.parse(c)))
def test_projections():
    p = javaxml.parse(PROJ.encode())["_args"][0]; a = oldproj.area(p); assert a[0] == pytest.approx(17, abs=1) and a[1] == pytest.approx(61.5, abs=1) and -145 < a[2] < -135
def test_names_that_changed(): assert bundle.match(Forecast, "Temperature_isobaric") == "Temperature_isobaric" and bundle.match(Forecast, "u_component_of_wind_isobaric") == "u-component_of_wind_isobaric"
