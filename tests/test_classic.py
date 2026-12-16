"""Scripts written for McIDAS-V, run as they were."""
import sys
import numpy as np
import pytest
from PIL import Image
import weather as W
from weather import Field, classic, py2


@pytest.fixture
def server(monkeypatch):
    """An image server that answers with a warm field and one cold square, and remembers what it was asked."""
    asked = []
    def adde(host, dataset, descriptor, unit=None, mag=(1, 1), position=0, band=None, **k):
        asked.append(dict(host=host, dataset=dataset, descriptor=descriptor, unit=unit, mag=mag, position=position, band=band, **k))
        if dataset == "NOPE": raise classic.EngineError("unable to resolve this dataset")
        la, lo = np.meshgrid(np.linspace(50, 30, 101), np.linspace(-110, -80, 151), indexing="ij"); v = np.full(la.shape, 280.0 + position); v[40:60, 60:90] = 200; return Field(v, la, lo, "Band13_TEMP", "K", f"2024-05-0{6 + position}T18:01:17Z", None, {"directory": {"lines": 101, "elements": 151, "bands": [13], "sensor-type": "GOES", "sensor-id": 186, "nominal-time": f"2024-05-0{6 + position}T18:01:17Z", "start-time": f"2024-05-0{6 + position}T18:01:17Z"}})
    monkeypatch.setattr(classic, "adde", adde); return asked


def run(tmp_path, text, **k): p = tmp_path / "old.py"; p.write_text(text); return W.run_script(p, **k)


def test_python_2_becomes_python_3():
    for old, new in (("print 'a', 1", "print('a', 1)"), ("x = 7/2", "x = div(7, 2)"), ("x = 7.0/2", "x = 7.0/2"), ("x = (a+b)/(c/2)", "x = div((a+b), (div(c, 2)))"), ("x /= 2", "x = div(x, 2)"), ("try:\n  pass\nexcept Exception, e:\n  pass", "except Exception as e"), ("d.has_key(1)", "1 in d"), ("for i in xrange(3): pass", "range(3)"), ("x = 0777", "0o777"), ("y = u'a'  # keep / me", "# keep / me"), ("x = h / 2 # half", "x = div(h, 2) # half")):
        t = py2.to_python3(old); compile(t, "x", "exec"); assert new in t, t
    assert py2.to_python3("from __future__ import division\nx = 1/2\n").endswith("x = 1/2\n") and py2.to_python3("print('a')\r\n") == "print('a')\n"
    with pytest.raises(SyntaxError): py2.to_python3("if (:\n")
def test_whole_numbers_divide_as_before(): assert classic.div(7, 2) == 3 and classic.div(-7, 2) == -4 and classic.div(7, 2.0) == 3.5
def test_a_script_runs_untouched(tmp_path, server, capsys):
    g = run(tmp_path, '''import os
from java.lang import System
parms = dict(server='adde.ucar.edu', dataset='EAST', size='ALL', mag=(1, 1), unit='TEMP')
loop = []
for pos in range(-2, 1):
    loop.append(loadADDEImage(descriptor='CONUSC13', position=pos, band=13, **parms))
ir = loop[-1]
print "size", ir['lines']/2, ir['elements']/2, ir['nominal-time']
panel = buildWindow(height=ir['lines']*3, width=ir['elements']*3, rows=1, cols=1)
layer = panel[0].createLayer('Image Sequence Display', loop)
layer.setEnhancement('Gray scale', range=(200, 300))
layer.setLayerLabel('%time:HH:mm d MMM yyyy%', size=14)
layer.setColorScale(placement='Bottom', showUnit=True)
panel[0].setProjection('US>CONUS'); panel[0].setCenter(40, -95, scale=1.5)
panel[0].annotate('<b>L</b>', lat=42, lon=-100, size=30, color='red')
panel[0].setWireframe(False); panel[0].setImaginary(3)
panel[0].captureImage(os.path.join(out, 'x.png')); panel[0].captureImage(os.path.join(out, 'x.jpg'), width=200)
writeMovie(os.path.join(out, 'x.mov'))
try:
    loadADDEImage(server='adde.ucar.edu', dataset='NOPE', descriptor='X')
except AddeJythonError, e:
    print 'caught', type(e).__name__
''', out=str(tmp_path)); t = capsys.readouterr(); assert "size 50 75 2024-05-06 18:01:17Z" in t.out and "caught AddeJythonUnknownDataError" in t.out and "setImaginary" in t.err
    assert server[0]["size"] == "99999 99999" and server[0]["position"] == -2 and len(g["panel"]) == 1 and W.panels[0].layers[0].range == (200, 300) and W.panels[0].layers[0].name.startswith("18:01 6 May 2024")
    a = Image.open(tmp_path / "x.png"); assert a.size == (453, 303) and Image.open(tmp_path / "x.jpg").size[0] == 200 and Image.open(tmp_path / "x.gif").n_frames == 3
def test_pictures_show_the_data_where_it_is(server):
    d = classic.loadADDEImage(server="s", dataset="EAST", descriptor="C"); p = classic.buildWindow(600, 400)[0]; l = p.createLayer("Image Display", d); l.setEnhancement("Gray scale", range=(200, 280)); l.setLayerLabelVisible(False); p._maps = False; im = np.asarray(p._picture().convert("L"), float); s, n, w, e = p._area(); at = lambda la, lo: im[int((n - la) / (n - s) * 400), int((lo - w) / (e - w) * 600)]; assert at(40, -95) < 5 and at(46, -105) > 250 and at(n - .1, w + .1) < 5 if e - w > 31 else True
def test_requests_are_passed_on(server):
    classic.loadADDEImage(server="lead.unidata.ucar.edu", dataset="A", descriptor="B", location=(43.1, -89.4), place="CENTER", size=(480, 640), day="1993-03-13", time=("18:01:00", "18:01:00"), accounting=("ABC", "6999")); a = server[-1]; assert a["host"] == "adde.ucar.edu" and a["latlon"] == "43.1 -89.4" and a["day"] == "1993072 1993072" and a["time"] == "18:01:00 18:01:00 I" and a["user"] == "ABC" and a["unit"] == "BRIT"
    with pytest.raises(TypeError): classic.loadADDEImage(server="x")
def test_data_answers_the_old_way(server):
    d = classic.loadADDEImage(server="s", dataset="E", descriptor="C"); assert d["bandNumber"] == 13 and d.has_key("lines") and "lines" in d and d.getStartTime().getValue() > 1.7e9 and (d - d)["lines"] == 101 and d.clone() is not d; m, e = classic.getADDEImage(server="s", dataset="E", descriptor="C"); assert m["lines"] == 101
    assert classic.mask(d, "<", 250, 0).mean() == pytest.approx(600 / d.size) and classic.rescale(d, 200, 280, 0, 255).max() == 255 and classic.substitute(d, 0, 250, 5).min() == 5; big = classic.resampleGrid(d, Field(np.zeros((50, 50)), np.linspace(45, 35, 50), np.linspace(-100, -90, 50))); assert big.shape == (50, 50) and big.min() == 200
    assert "Median" in classic.describe(d) and len(classic.sparkline(d)) > 20 and classic.averageOverTime([d, d]).mean() == pytest.approx(d.mean()); assert abs(classic.cos_solar_zenith(d).max()) <= 1
def test_color_pictures(server):
    d = classic.loadADDEImage(server="s", dataset="E", descriptor="C"); l = classic.activeDisplay().createLayer("RGB Composite", classic.combineRGB(d, d, d)); l.updateGamma(.5); assert l._l[0].gamma == 2
def test_layers_panels_and_windows(server):
    w = classic.buildWindow(rows=1, cols=2); d = classic.loadADDEImage(server="s", dataset="E", descriptor="C"); l = w[0].createLayer("Image Display", d); assert len(w) == 2 and classic.findWindow(w[0]) is w and w[0].getLayer(1) is l and l.getDataAtLocation(46, -105) == [280]
    l.setDisplayUnit("celsius"); assert l._l[0].field.unit == "celsius" and l.getData().max() == pytest.approx(6.85, abs=.01); l.setLayerVisible(False); assert not l.getLayerVisible(); w[0].createLayer("Contour Plan View", d); classic.removeAllLayers(); assert not W.panels[0].layers; w.close(); assert not W.panels
    with pytest.raises(ValueError, match="valid layer type"): classic.activeDisplay().createLayer("Nonsense", d)
    with pytest.raises(ValueError, match="No projection"): classic.activeDisplay().setProjection("Atlantis")
def test_grids(monkeypatch):
    from test_solid import Wind
    g = Wind().make(monkeypatch); monkeypatch.setattr(classic, "_load", lambda p: g); n = "u-component_of_wind_isobaric"; monkeypatch.setattr(g, "get", lambda v, level=None, time=None: Field(np.full((4, 4), level / 100), np.arange(4), np.arange(4), v, "m/s")); d = classic.loadGrid("x", n, level="850 hPa"); assert d["level"] == 85000 and d.mean() == 850 and d["times"][0] == "2024-01-01 00:00:00Z"; v = classic.loadGrid("x", n); assert v.shape[0] == 7 and classic.getSliceAtLevel(v, 500).mean() == 20 and classic.listGridLevelsInField("x", n)[0] == "100000 Pa"
    with pytest.raises(ValueError, match="not in this file"): classic.loadGrid("x", "nope")
def test_java_that_cannot_work_is_explained(tmp_path):
    with pytest.raises(ImportError, match="rewriting"): run(tmp_path, "from javax.swing import JButton\n")
    with pytest.raises(ImportError, match="Java class"): run(tmp_path, "from edu.wisc.ssec.mcidasv.util import Nonsense\n")
    assert "java" not in sys.modules
def test_local_files_stand_in_for_a_server(tmp_path, monkeypatch):
    for i in range(3): (tmp_path / f"f{i}.dat").write_bytes(b"x" * 300)
    monkeypatch.setattr(classic, "_load", lambda p: Field(np.full((4, 4), float(p.name[1])), np.arange(4), np.arange(4), p.name, "K", "2024-01-01T00:00:00Z")); monkeypatch.setattr(classic, "_is_area", lambda p: False); e = classic.makeLocalADDEEntry("MINE", str(tmp_path / "*.dat")); assert classic.loadADDEImage(localEntry=e).mean() == 2 and classic.loadADDEImage(localEntry=e, position=-1).mean() == 1 and classic.loadADDEImage(server="localhost", dataset="MINE", descriptor="MINE", position=1).mean() == 0 and len(classic.listADDEImages(localEntry=e)) == 3
def test_color_tables_from_files(tmp_path):
    (tmp_path / "a.ascii").write_text("0 0 0\n128 0 0\n255 255 255\n"); n = classic.importEnhancement(str(tmp_path / "a.ascii"), name="Mine"); assert n in W.cmaps("Mine") and classic.importEnhancement(str(tmp_path / "a.ascii"), name="Mine") == "Mine_1"
def test_java_time_patterns(): t = classic.DateTime("2024-05-06 03:04:05"); assert classic._java_time("HHz EEE dd MMM yyyy 'at' d/M", t.when) == "03UTC Mon 06 May 2024 at 6/5"
def test_converted_script_is_readable(tmp_path): (tmp_path / "a.py").write_text("# hello\nprint 1/2\n"); t = W.convert_script(tmp_path / "a.py", save=tmp_path / "b.py"); assert "# hello" in t and "print(div(1, 2))" in t and (tmp_path / "b.py").read_text() == t
