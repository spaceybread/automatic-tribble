"""Project files: everything comes back, and a hostile or broken file is refused."""
import json, zipfile
import numpy as np
import pytest
import weather as W
from weather import project as P, session as S

la, lo = np.meshgrid(np.linspace(50, 30, 60), np.linspace(-110, -80, 80), indexing="ij")


def warm(k=0): v = 260 + 30 * np.exp(-((la - 40) ** 2 + (lo + 95 + k) ** 2) / 30); v[0, 0] = np.nan; return W.Field(v, la, lo, f"Warm {k}", "K", f"2024-05-06T0{k}:00:00Z")
def ball(): z = np.linspace(0, 14, 20); Z, Y, X = np.meshgrid((z - 7) * 1.2, np.linspace(-8, 8, 30), np.linspace(-8, 8, 30), indexing="ij"); return W.Volume(60 - 6 * np.sqrt(X ** 2 + Y ** 2 + Z ** 2), z, np.linspace(38, 42, 30), np.linspace(-98, -92, 30), "Ball", "dBZ", "2024-05-06T00:00:00Z")


def rewrite(p, change):
    with zipfile.ZipFile(p) as z: files = {n: z.read(n) for n in z.namelist()}
    d = json.loads(files["project.json"]); change(d, files); files["project.json"] = json.dumps(d).encode()
    with zipfile.ZipFile(p, "w") as z:
        for n, b in files.items(): z.writestr(n, b)


def test_everything_comes_back(tmp_path):
    W.color_table("Mine", ["#000000", "#ff0000", "#ffffff"]); a = W.show([warm(k) for k in range(3)], cmap="Mine", range=(250, 290)); a.opacity = .6; a.hide_below = 262; W.look(40, -95, zoom=5, tilt=30)
    W.contour(warm(), [270, 280]); W.points([40], [-95], text=["Here"]); W.wind(warm().like(np.ones((60, 80)), unit="m/s"), warm().like(np.ones((60, 80)), unit="m/s"), style="barbs", new=True); W.isosurface(ball(), 30); W.volume_render(ball(), range=(0, 60)); W.rgb(warm(0), warm(1), warm(2), new=True).visible = False
    W.panels[1].stretch = 7.0; before = S.state(); p = W.save_project(tmp_path / "storm", notes="From the test"); assert p.endswith("storm.weather"); S.TABLES.pop("Mine"); W.clear()
    for f in S.BLOBS.glob("*"): f.unlink()
    W.open_project(p); after = S.state(); assert len(after["panels"]) == 3 and "Mine" in S.TABLES
    for x, y in zip(before["panels"], after["panels"]):
        assert x["stretch"] == y["stretch"] and x["id"] != y["id"]
        for l, m in zip(x["layers"], y["layers"], strict=True): l.pop("id"), m.pop("id"); assert json.loads(json.dumps(l)) == m
    l = W.panels[0].layers[0]; assert l.field.at(40, -97) == pytest.approx(warm(2).at(40, -97)) and np.isnan(l.fields[0].values[0, 0]) and l.fields[1].time.startswith("2024-05-06T01") and abs(l.field.lat - la).max() < 1e-4
    assert after["panels"][0]["view"]["zoom"] == 5 and all((S.BLOBS / h).exists() for q in W.panels for m in q.layers for h in P._refs(m._s["frames"])); l.cmap = "viridis"; assert W.panels[1]["Ball"].density == 1


def test_adding_keeps_what_is_there(tmp_path): W.show(warm()); p = W.save_project(tmp_path / "a.weather"); W.open_project(p, add=True); assert len(W.panels) == 2 and W.session.S["active"] is W.panels[1]


def test_the_same_data_is_stored_once(tmp_path):
    W.show(warm()); one = len(zipfile.ZipFile(W.save_project(tmp_path / "a")).namelist())
    for _ in range(4): W.show(warm(), new=True)
    assert len(zipfile.ZipFile(W.save_project(tmp_path / "b")).namelist()) == one


def test_opening_runs_nothing_and_text_is_tamed(tmp_path):
    W.show(warm()); p = W.save_project(tmp_path / "a")
    def bad(d, f): s = d["maps"][0]["layers"][0]["spec"]; s["name"] = "x'\nimport os\n"; s["color"] = "red;background:url(http://example.com)"; s["__class__"] = "no"; s["a-b"] = 1
    rewrite(p, bad); W.open_project(p); s = W.panels[0].layers[0]._s; assert "\n" not in s["name"] and s["color"] == "#ffd23f" and "a-b" not in s


@pytest.mark.parametrize("how, word", [("data", "damaged"), ("size", "damaged"), ("missing", "damaged"), ("path", "damaged"), ("kind", "does not know"), ("newer", "newer"), ("huge", "too large"), ("rgb", "damaged"), ("maps", "damaged")])
def test_broken_files_change_nothing(tmp_path, how, word):
    W.show(warm()); p = W.save_project(tmp_path / "a"); keep = list(W.panels)
    def bad(d, f):
        s = d["maps"][0]["layers"][0]["spec"]; h = s["frames"][0]["values"]
        if how == "data": f["data/" + h] = P._pack(b"\0" * d["data"][h])
        if how == "size": d["data"][h] = 100
        if how == "missing": del f["data/" + h]
        if how == "path": d["maps"][0]["layers"][0]["fields"][0]["values"] = "../../project.json"
        if how == "kind": s["kind"] = "script"
        if how == "newer": d["format"] = 99
        if how == "huge": d["data"][h] = 1 << 50
        if how == "rgb": s["rgb"] = "AAAA"
        if how == "maps": d["maps"] = [1]
    rewrite(p, bad)
    with pytest.raises(ValueError, match=word): W.open_project(p)
    assert W.panels == keep


def test_mistakes_are_explained(tmp_path):
    with pytest.raises(ValueError, match="nothing to save"): W.save_project(tmp_path / "x")
    with pytest.raises(FileNotFoundError, match="no project"): W.open_project(tmp_path / "x")
    (tmp_path / "x.weather").write_text("hello")
    with pytest.raises(ValueError, match="not a Weather Studio project"): W.open_project(tmp_path / "x")
    W.show(warm())
    with pytest.raises(FileNotFoundError, match="no folder"): W.save_project(tmp_path / "no" / "x")
