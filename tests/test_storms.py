"""Finding storms in radar scans, and the official products. Nothing is fetched: the storms are made here, so the right answers are known."""
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
import weather as W
from weather import nexrad as R, official as O, storms as T


def scan(cells, time, spin=None, limit=30.0):
    """A scan with round storms at (km east, km north, dBZ, radius), and turning wind at (east, north, m/s, radius)."""
    v = R.RadarVolume.__new__(R.RadarVolume); v.site, v.time, v.lat, v.lon, v.alt = "KTLX", time, 35.0, -97.0, .3; v.products, v._made, v._navs, v._sweeps = ["reflectivity", "velocity", "unfolded"], {}, {}, []; r = np.arange(400) * .5
    for el in (.5, 2.0, 5.0):
        sw = []
        for i in range(720):
            a = np.radians(i / 2); x, y = r * np.sin(a), r * np.cos(a); z = np.full(400, -10.); w = 8 * np.sin(a) + 0 * r
            for cx, cy, d, size in cells: z = np.maximum(z, d - 25 * (np.hypot(x - cx, y - cy) / size) ** 2)
            if spin: cx, cy, s, size = spin; d = np.maximum(np.hypot(x - cx, y - cy), .01); t = s * np.where(d < size, d / size, size / d); w = w + t * (-(y - cy) / d * np.sin(a) + (x - cx) / d * np.cos(a))
            h = NS(first_gate=0., gate_width=.5); sw.append((NS(az_angle=i / 2, el_angle=el), {b"REF": (h, z.astype("f4")), b"VEL": (h, w.astype("f4"))}, NS(nyq_vel=limit)))
        v._sweeps.append(sw)
    return v


def km(la, lo): return (lo + 97) * 111.2 * np.cos(np.radians(35)), (la - 35) * 111.0


def test_storms_are_found_where_they_are_with_their_motion():
    """One storm goes 15 km east in 15 minutes, the other 10 km north: 32 and 22 knots."""
    d = W.find_storms([scan([(40, 30, 62, 14), (-60, -40, 55, 12)], "2020-01-01T00:00:00Z"), scan([(55, 30, 62, 14), (-60, -30, 55, 12)], "2020-01-01T00:15:00Z")]); assert len(d) == 2 and d.attrs["minutes"] == 15; a, b = d.iloc[0], d.iloc[1]
    assert km(a.lat, a.lon) == pytest.approx((55, 30), abs=2) and a.dBZ == pytest.approx(62, abs=1.5) and abs(a.toward - 90) < 8 and a.speed_kt == pytest.approx(32, abs=4); assert km(b.lat, b.lon) == pytest.approx((-60, -30), abs=2) and (b.toward < 10 or b.toward > 350) and b.speed_kt == pytest.approx(22, abs=4); assert a.area_km2 > 150
def test_turning_is_found_at_the_edge_and_calm_wind_has_none():
    """The vortex sits 17 km from the storm's middle, as a real hook does."""
    s = scan([(40, 40, 62, 18)], "2020-01-01T00:00:00Z", (28, 28, 35, 1.5)); d = W.find_storms(s); e = d.iloc[0]; assert km(e.turn_lat, e.turn_lon) == pytest.approx((28, 28), abs=1.6) and e.turning > 8 and e.spin_kt > 35 and e.speed_kt is None; back = W.find_storms(scan([(40, 40, 62, 18)], "2020-01-01T00:00:00Z", (28, 28, -35, 1.5))).iloc[0]; assert back.turning < -8
    calm = W.find_storms(scan([(40, 40, 62, 18)], "2020-01-01T00:00:00Z")).iloc[0]; assert abs(calm.turning) < 1.5 and calm.spin_kt < 10
def test_no_storms_is_an_empty_table():
    d = W.find_storms(scan([(40, 30, 35, 14)], "2020-01-01T00:00:00Z")); assert len(d) == 0
    with pytest.raises(ValueError, match="no storms"): W.show_storms(d)
def test_arrival():
    s = NS(lat=35., lon=-97., toward=90., speed_kt=30.); m, off = T.arrival(s, 35., -96.); assert m == pytest.approx(91.2 / (30 * 1.852) * 60, abs=2) and off <= 1 and T.arrival(s, 35., -98.) is None and T.arrival(NS(lat=35., lon=-97., toward=None, speed_kt=2.), 35., -96.) is None
def test_storms_on_the_map(): d = W.find_storms([scan([(40, 30, 62, 14)], "2020-01-01T00:00:00Z"), scan([(50, 30, 62, 14)], "2020-01-01T00:10:00Z")]); s = W.show_storms(d).shapes; assert [x["k"] for x in s] == ["mark", "arrow"] and s[0]["t"].startswith("1:") and s[1]["c"][1][0] > s[1]["c"][0][0]


BOX = {"type": "Polygon", "coordinates": [[[-98, 35], [-97, 35], [-97, 36], [-98, 36], [-98, 35]]]}
def fetch(monkeypatch, answer): asked = []; monkeypatch.setattr(O, "_json", lambda u, **q: asked.append((u, q)) or answer(u, q)); return asked
def test_inside(): hole = {"type": "MultiPolygon", "coordinates": [[BOX["coordinates"][0], [[-97.6, 35.4], [-97.4, 35.4], [-97.4, 35.6], [-97.6, 35.6], [-97.6, 35.4]]]]}; assert O.inside(BOX, 35.5, -97.5) and O.inside(BOX, 35.5, 262.5) and not O.inside(BOX, 34, -97.5) and not O.inside(hole, 35.5, -97.5) and O.inside(hole, 35.2, -97.5) and not O.inside(None, 1, 1)
def test_past_warnings(monkeypatch):
    f = lambda e, **k: {"geometry": BOX, "properties": {"ps": e, "wfo": "OUN", "issue": "2013-05-20T20:01:00Z", "expire": "2013-05-20T20:45:00Z", **k}}; asked = fetch(monkeypatch, lambda u, q: {"features": [f("Flood Warning"), f("Severe Thunderstorm Warning", hailtag="2.00"), f("Tornado Warning", is_emergency=True)]}); w = W.official_warnings("2013-05-20 20:10", 35.3, -97.5); assert [a["event"] for a in w] == ["Tornado Emergency", "Severe Thunderstorm Warning", "Flood Warning"] and "2.00" in w[1]["details"] and asked[0][1]["ts"] == "2013-05-20T20:10:00Z" and W.official_warnings("2013-05-20 20:10", 40, -97.5) == []
    W.show_warnings("2013-05-20 20:10"); assert {l._s["color"] for l in W.panels[0].layers} == {"#ff2d2d", "#ffd400", "#1fa850"} and len(W.panels) == 1
def test_warnings_without_an_outline_are_counted(monkeypatch, capsys):
    q = lambda g: {"geometry": g, "properties": {"event": "Blizzard Warning", "severity": "Severe", "areaDesc": "Dane"}}; fetch(monkeypatch, lambda u, k: {"features": [q(BOX), q(None), q(None)]}); assert W.show_warnings().left_out == 2 and "2 more" in capsys.readouterr().out; fetch(monkeypatch, lambda u, k: {"features": [q(None)]})
    with pytest.raises(ValueError, match="1 others cover whole counties"): W.show_warnings()
def test_storm_reports(monkeypatch):
    f = lambda t, m, la: {"properties": {"valid": "2013-05-20T20:00:00Z", "typetext": t, "magf": m, "unit": "INCH", "lat": la, "lon": -97.5, "city": "X", "state": "OK", "remark": None}}; asked = fetch(monkeypatch, lambda u, q: {"features": [f("HAIL", 2.5, 35.3), f("TORNADO", None, 35.3), f("TORNADO", None, 35.3), f("TSTM WND DMG", None, 45.)]}); d = W.storm_reports("2013-05-20 19:00", states="ok"); assert len(d) == 3 and asked[0][1] == {"sts": "2013-05-20T19:00Z", "ets": "2013-05-21T01:00Z", "states": "OK"} and W.storm_reports("2013-05-20", kind="hail")["size"].tolist() == [2.5]; near = W.storm_reports("2013-05-20", lat=35., lon=-97.5, km=100); assert len(near) == 2 and near.km.max() < 40; W.show_reports(d); assert len(W.panels[0].layers) == 3
    for a, k in (((), {"end": "2013-05-19"}), ((), {"kind": "fog"}), ((), {"end": "2013-07-01"})):
        with pytest.raises(ValueError): W.storm_reports("2013-05-20", *a, **k)
def test_outlook(monkeypatch):
    f = lambda n: {"geometry": BOX, "properties": {"LABEL": n, "fill": "#FF0000"}}; fetch(monkeypatch, lambda u, q: {"features": [f("MDT"), f("TSTM"), {"geometry": {"type": "GeometryCollection", "geometries": []}, "properties": {"LABEL": "SLGT"}}]}); assert [a["risk"] for a in W.severe_outlook(2)] == ["TSTM", "MDT"] and W.severe_outlook(1, 10, 10) == []; W.show_outlook(); assert len(W.panels[0].layers) == 2
def test_official_forecast(monkeypatch):
    fetch(monkeypatch, lambda u, q: {"properties": {"forecast": "F", "forecastHourly": "H", "cwa": "MKX"}} if "points" in u else {"properties": {"updateTime": "T", "periods": [{"name": "Tonight", "startTime": "a", "endTime": "b", "temperature": 27, "temperatureUnit": "F", "probabilityOfPrecipitation": {"value": 85}, "windDirection": "S", "windSpeed": "5 mph", "shortForecast": "Snow", "detailedForecast": "Snow after 10pm."}]}}); d = W.official_forecast(43, -89); assert d.rain_chance[0] == 85 and d.text[0] == "Snow after 10pm." and d.attrs["office"] == "MKX"
    def gone(u, **q): raise OSError("api.weather.gov answered 404")
    monkeypatch.setattr(O, "_json", gone)
    with pytest.raises(ValueError, match="United States only"): W.official_forecast(51, 0)
def test_dropped_connections_are_tried_again(monkeypatch):
    import http.client, io; from weather import obs; n = [0]
    def flaky(*a, **k): n[0] += 1; return io.BytesIO(b"ok") if n[0] == 3 else (_ for _ in ()).throw(http.client.RemoteDisconnected("gone"))
    monkeypatch.setattr(obs.urllib.request, "urlopen", flaky); monkeypatch.setattr(obs._clock, "sleep", lambda s: None); assert obs._get("https://x/y") == b"ok" and n[0] == 3; n[0] = 3
    with pytest.raises(OSError, match="did not answer"): obs._get("https://x/y")
