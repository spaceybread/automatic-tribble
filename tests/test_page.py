"""The page itself, in a real browser. Needs the page built (cd web && npm run build) and Playwright's Chromium. No weather data is fetched."""
import os, re, socket, subprocess, sys, time
from pathlib import Path
import pytest

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "studio" / "static" / "main.js").exists(), reason="the page is not built")
MAKE = """
import numpy as np
from weather import Field, Volume
la, lo = np.meshgrid(np.linspace(50, 30, 120), np.linspace(-110, -80, 160), indexing='ij')
warm = lambda k: Field(260 + 30 * np.exp(-((la - 40) ** 2 + (lo + 95 + k) ** 2) / 30), la, lo, f'Made up {k}', 'K', f'2024-05-06T0{k}:00:00Z')
z = np.linspace(0, 14, 30); Z, Y, X = np.meshgrid((z - 7) * 1.2, np.linspace(-8, 8, 50), np.linspace(-8, 8, 50), indexing='ij')
ball = Volume(60 - 6 * np.sqrt(X ** 2 + Y ** 2 + Z ** 2), z, np.linspace(38, 42, 50), np.linspace(-98, -92, 50), 'Ball', 'dBZ', '2024-05-06T00:00:00Z')
"""


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    d = tmp_path_factory.mktemp("studio")
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {**os.environ, "STUDIO_PORT": str(port), "STUDIO_RUN": str(d / "run"), "STUDIO_NOTEBOOKS": str(d / "books"), "PYTHONUNBUFFERED": "1"}; log = open(d / "log", "w+"); p = subprocess.Popen([sys.executable, "-m", "studio.server"], cwd=ROOT, env=env, stdout=log, stderr=log)
    for _ in range(240):
        m = re.search(r"http://\S+", (d / "log").read_text())
        if m: break
        assert p.poll() is None, (d / "log").read_text(); time.sleep(.5)
    else: p.kill(); pytest.fail("Studio did not start: " + (d / "log").read_text())
    yield m[0]
    p.terminate()
    try: p.wait(20)
    except subprocess.TimeoutExpired: p.kill()


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        why = None
        for extra in ({}, {"channel": "chrome"}):                       # Playwright's own browser, or the Chrome on this computer
            try: b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"], **extra); break
            except pw.Error as e: why = e
        else: (pytest.fail if os.environ.get("NEEDS_BROWSER") else pytest.skip)(f"no browser: {str(why).splitlines()[0]}")
        yield b; b.close()


@pytest.fixture
def page(studio, browser):
    g = browser.new_page(viewport={"width": 1400, "height": 850}); g.problems = []; g.on("pageerror", lambda e: g.problems.append(str(e))); g.on("console", lambda m: m.type == "error" and "Failed to load resource" not in m.text and "openfreemap" not in m.text and "AJAXError" not in m.text and g.problems.append(m.text)); g.goto(studio); g.wait_for_function("window.studio?.api.kernel.up && document.querySelector('#explore details')", timeout=60000); run(g, "clear()"); yield g
    assert not g.problems, g.problems; assert still(g); g.close()


def run(g, code): r = g.evaluate("""async c => { let err = null, text = ''; await studio.api.run(c, {history: false, on: m => { if (m.kind == 'error') err = m.content.evalue; if (m.kind == 'stream') text += m.content.text } }); return [err, text] }""", code); assert r[0] is None, r[0]; return r[1]
def still(g): return g.evaluate("scrollY == 0 && document.documentElement.scrollTop == 0 && document.querySelector('header').getBoundingClientRect().top == 0")
def drawn(g): g.wait_for_function("[...studio.views.values()].every(v => v.ready)", timeout=60000); g.wait_for_timeout(1500)
def vivid(g, i=0):
    """The share of a map's middle, in percent, with strong color. The background map is gray, so this is the data."""
    return g.evaluate("""i => { const c = [...studio.views.values()][i].map.getCanvas(), o = document.createElement('canvas'); o.width = 180; o.height = 120; const x = o.getContext('2d'); x.drawImage(c, c.width * .1, c.height * .1, c.width * .8, c.height * .8, 0, 0, 180, 120); const d = x.getImageData(0, 0, 180, 120).data; let n = 0; for (let k = 0; k < d.length; k += 4) n += Math.max(d[k], d[k + 1], d[k + 2]) - Math.min(d[k], d[k + 1], d[k + 2]) > 70; return n / d.length * 400 }""", i)


def shows(g, percent, i=0, within=45):
    """Waits for that much color. Machines without a graphics card can take many seconds over the first picture."""
    end = time.time() + within
    while (n := vivid(g, i)) <= percent:
        assert time.time() < end, f"only {n:.2f}% of the map has color after {within} seconds"
        g.wait_for_timeout(500)
    return True


def test_an_image_is_drawn_and_can_be_changed(page):
    run(page, MAKE + "show(warm(0), cmap='turbo')"); drawn(page); assert shows(page, 20); page.click("text=Change colors"); page.fill("#pop input", "gray scale"); page.locator("#pop .gal button").first.click(); page.wait_for_timeout(600); assert "ray" in run(page, "print(panels[0].layers[0].cmap)")
def test_an_empty_map_does_not_pass_for_a_picture(page):
    """The check itself: hiding the layer must make it fail."""
    run(page, MAKE + "l = show(warm(0), cmap='turbo')"); drawn(page); assert shows(page, 20); run(page, "l.visible = False"); page.wait_for_timeout(1500)
    with pytest.raises(AssertionError, match="has color"): shows(page, 20, within=3)
def test_a_loop_plays(page):
    run(page, MAKE + "show([warm(k) for k in range(4)])"); drawn(page); assert page.locator("#ticks button").count() == 4; a = page.text_content("#clock"); page.click("#play"); page.wait_for_function("a => document.querySelector('#clock').textContent != a", arg=a); page.click("#play")
@pytest.mark.parametrize("code", ["isosurface(ball, 30, color='orange')", "isosurface(ball, 30, color_by=ball, opacity=0.5)", "volume_render(ball, range=(0, 60))", "path3d(np.linspace(38, 42, 30), np.linspace(-98, -92, 30), np.linspace(1, 12, 30), width=12)", "show_curtain(weather.Curtain(np.linspace(0, 1, 40) * np.ones((60, 1)), np.linspace(38, 42, 60), np.linspace(-98, -92, 60), np.linspace(0, 15, 40)))"])
@pytest.mark.parametrize("globe", [True, False])
def test_three_dimensions_are_drawn(page, code, globe):
    if page.evaluate("!!document.querySelector('#opts button[aria-pressed=true]') && document.querySelector('#opts button').getAttribute('aria-pressed') == 'true'") != globe: page.click("text=Globe")
    run(page, MAKE + "new_map()\nlook(40, -95, zoom=5, tilt=55)"); drawn(page); assert vivid(page) < 1; run(page, MAKE + code); drawn(page); assert shows(page, 2) and page.evaluate("[...studio.views.values()][0].map.getPitch()") > 40
def test_a_flight_moves_the_camera_and_stops(page):
    run(page, MAKE + "isosurface(ball, 30)"); drawn(page); run(page, "fly(around=(40, -95), zoom=6, seconds=300)"); page.wait_for_selector(".fly"); a = page.evaluate("[...studio.views.values()][0].map.getBearing()"); page.wait_for_function("a => [...studio.views.values()][0].map.getBearing() != a", arg=a, timeout=45000); page.evaluate("document.querySelector('.fly').click()"); page.wait_for_function("!document.querySelector('.fly')", timeout=10000)
def test_printed_text_is_never_lost(page):
    for i in range(25): assert run(page, f"print('line {i}')").strip() == f"line {i}"
def test_buttons_never_move_the_page(page):
    """Adding a cell to a hidden notebook once scrolled the whole page away."""
    for i in range(12): page.evaluate("i => studio.nb && document.querySelector('#nbname') && studio.api && (window._r = import('/main.js'))", i); page.click("#addcode", force=True) if page.locator("#addcode").is_visible() else page.evaluate("document.querySelector('#addcode').click()"); assert still(page)
    page.evaluate("document.documentElement.scrollTop = 400; document.body.scrollTop = 400"); page.wait_for_timeout(200); assert still(page)
def test_layouts_and_windows(page):
    run(page, MAKE + "for k in range(4): show(warm(k), cmap='turbo', new=True)"); drawn(page)
    for name in page.evaluate("Object.keys(studio.W.presets)"): page.evaluate("n => studio.W.preset(n)", name); page.wait_for_timeout(350); assert still(page); w = page.evaluate("studio.W.dock().groups.map(g => [g.api.width, g.api.height])"); assert all(a >= 30 and b >= 30 for a, b in w), (name, w)
    page.evaluate("studio.W.preset('Standard')"); page.wait_for_timeout(400); n = page.evaluate("studio.W.dock().panels.filter(p => p.id.startsWith('map:')).length"); assert n == 4
    page.click("#bwin"); page.locator("#wmenu label", has_text="Layers").locator("input").uncheck(); page.wait_for_function("!studio.W.isOpen('layers')", timeout=5000); page.wait_for_timeout(600); page.keyboard.press("Escape"); page.reload(); page.wait_for_function("window.studio?.views.size == 4", timeout=60000); drawn(page); assert not page.evaluate("studio.W.isOpen('layers')") and all(shows(page, 10, k) for k in range(4)); page.evaluate("studio.W.preset('Standard')")
def test_every_block_lesson_makes_python(page):
    page.evaluate("studio.go('blocks')"); page.wait_for_selector("#lesson option:nth-child(11)", state="attached", timeout=60000); n = page.locator("#lesson option").count() - 1; assert n == 10
    for i in range(n): page.select_option("#lesson", str(i)); page.wait_for_timeout(250); c = page.evaluate("studio.blocks().code()"); compile(c, f"lesson {i + 1}", "exec"); assert c.strip()
def test_old_files_offer_both_ways(page, tmp_path):
    (tmp_path / "old.py").write_text("print 7/2\n"); page.evaluate("studio.go('explore')"); page.evaluate("document.querySelectorAll('#explore details').forEach(d => d.open = true)"); f = page.locator("#files input").first; f.fill(str(tmp_path / "old.py")); f.dispatch_event("change"); page.click("#dlg >> text=Turn it into Python"); page.wait_for_function("studio.nb.cells.at(-1).source.includes('div(7, 2)')")
def test_without_the_key_it_explains(studio, browser): c = browser.new_context(); g = c.new_page(); g.goto(studio.split("#")[0]); g.wait_for_selector("text=Studio needs its full link"); c.close()
def test_a_project_goes_to_someone_else(page, studio, browser):
    """Saved with the buttons, opened in a clean browser: maps, cameras, windows and notebook are all there."""
    page.evaluate("studio.go('notebook')"); page.evaluate("[studio.nb.cells.at(-1)].forEach(c => c.ed.dispatch({changes: {from: 0, to: c.ed.state.doc.length, insert: '# my notes\\nx = 1'}}))"); run(page, MAKE + "show([warm(k) for k in range(3)], cmap='turbo')\nisosurface(ball, 30, new=True)\nlook(40, -95, zoom=5, tilt=50, turn=20)"); drawn(page)
    page.evaluate("studio.W.preset('Notebook beside the map')"); page.wait_for_timeout(600); page.click("#bproj"); page.fill("#wmenu input", "For a friend"); page.locator("#wmenu button", has_text="Save").first.click(); page.wait_for_function("document.querySelector('#status').textContent.includes('For a friend.weather')", timeout=30000); want = page.evaluate("(() => { const m = [...studio.views.values()][1].map; return [m.getCenter().lng, m.getZoom(), m.getPitch(), m.getBearing()] })()"); run(page, "clear()")
    c = browser.new_context(viewport={"width": 1300, "height": 800}); g = c.new_page(); bad = []; g.on("pageerror", lambda e: bad.append(str(e))); g.goto(studio); g.wait_for_function("window.studio?.api.kernel.up && document.querySelector('#explore details')", timeout=60000); g.click("#bproj"); g.locator("#wmenu button", has_text="For a friend").click(); g.wait_for_function("window.studio.views.size == 2 && studio.nb.cells.some(c => c.source.includes('my notes'))", timeout=60000); drawn(g); assert shows(g, 20) and shows(g, 2, 1)
    got = g.evaluate("(() => { const m = [...studio.views.values()][1].map; return [m.getCenter().lng, m.getZoom(), m.getPitch(), m.getBearing()] })()"); assert got == pytest.approx(want, abs=.02); assert not g.evaluate("studio.W.isOpen('explore')") and g.evaluate("studio.W.isOpen('notebook')") and g.locator("#ticks button").count() == 3 and not bad; n = c.new_page(); n.goto(studio); n.wait_for_function("window.studio?.views.size == 2", timeout=60000); n.wait_for_timeout(500); g.evaluate("studio.W.preset('Maps only')"); g.wait_for_timeout(700); n.reload(); n.wait_for_function("window.studio?.views.size == 2", timeout=60000); n.wait_for_timeout(600); assert not n.evaluate("studio.W.isOpen('notebook')"); c.close(); page.evaluate("studio.W.preset('Standard')")
@pytest.mark.parametrize("code, options, length", [("show([warm(k * 2) for k in range(3)], cmap='turbo')", "{camera: 'still', hold: .2}", .6), ("show(warm(0), cmap='turbo')\npath3d(np.linspace(38, 42, 30), np.linspace(-98, -92, 30), np.linspace(1, 12, 30), width=12)", "{camera: 'turn', seconds: .3}", .3), ("isosurface(ball, 30, color='orange')\nfly(around=(40, -95), zoom=6, seconds=30)", "{camera: 'flight', seconds: .3}", .3)])
def test_movies(page, code, options, length):
    """The movie plays, has the right length, and its picture moves."""
    run(page, MAKE + code); drawn(page); assert shows(page, 2); before = page.evaluate("[...studio.views.values()][0].map.getBearing()") if "flight" not in options else None
    m = page.evaluate("""async o => { const v = [...studio.views.values()][0], r = await studio.movie(v, {...o, width: 480, picture: studio.picture, step: async i => v.show(i)}); const e = document.createElement('video'); e.muted = true; e.src = URL.createObjectURL(r.blob); await new Promise((ok, no) => { e.onloadeddata = ok; e.onerror = () => no(Error('will not play')) }); const c = document.createElement('canvas'); c.width = 48; c.height = 32; const g = c.getContext('2d', {willReadFrequently: true}), at = async t => { e.currentTime = t; await new Promise(k => e.onseeked = k); g.drawImage(e, 0, 0, 48, 32); return [...g.getImageData(0, 0, 48, 32).data] }; const a = await at(.02), b = await at(e.duration * .6); return {d: e.duration, w: e.videoWidth, frames: r.frames, moved: a.reduce((s, x, i) => s + Math.abs(x - b[i]), 0) / a.length, range: Math.max(...a.filter((_, i) => i % 4 < 3)) - Math.min(...a.filter((_, i) => i % 4 < 3))} }""", page.evaluate("o => (0, eval)('(' + o + ')')", options)); assert m["d"] == pytest.approx(length, abs=.1) and m["w"] == 480 and m["range"] > 60 and m["moved"] > 1.5, m
    if before is not None: assert page.evaluate("[...studio.views.values()][0].map.getBearing()") == pytest.approx(before, abs=.01)
def test_the_movie_dialog_makes_a_file(page, tmp_path):
    run(page, MAKE + "show([warm(k * 2) for k in range(3)], cmap='turbo')"); drawn(page); page.click("#bproj"); page.locator("#wmenu button", has_text="Movie").click()
    with page.expect_download(timeout=90000) as d: page.click("#dlg >> text=Make the movie")
    d.value.save_as(tmp_path / "m.mp4"); b = (tmp_path / "m.mp4").read_bytes(); assert b[4:8] == b"ftyp" and len(b) > 5000
def test_drawing_with_the_mouse(page):
    """Click a front onto the map, drag one of its points, flip it and take it out."""
    run(page, "new_map()\nlook(40, -95, zoom=5)"); drawn(page); page.evaluate("studio.go('draw')"); page.wait_for_timeout(500); page.locator("#draw button", has_text="Cold front").click(); page.wait_for_selector(".view.drawing"); b = page.locator(".mapbox").first.bounding_box(); at = lambda x, y: (b["x"] + b["width"] * x, b["y"] + b["height"] * y)
    for x, y in ((.6, .3), (.5, .5), (.35, .7)): page.mouse.click(*at(x, y)); page.wait_for_timeout(350)
    page.keyboard.press("Enter"); page.wait_for_function("studio.S.panels.at(-1).layers.some(l => l.kind == 'drawing')", timeout=20000); page.keyboard.press("Escape"); assert page.locator(".view.drawing").count() == 0
    s = eval(run(page, "print(layer('Drawing').shapes[0])")); assert s["k"] == "cold" and len(s["c"]) == 3 and s["c"][0][1] > s["c"][2][1]
    blue = "(() => { const c = studio.picture([...studio.views.values()][0]), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i + 2] > 220 && d[i] < 100; return n })()"; page.wait_for_function(blue + " > 400", timeout=20000)
    page.locator("#dlist button", has_text="Edit").click(); k = page.locator(".knob").nth(1).bounding_box(); page.mouse.move(k["x"] + 6, k["y"] + 6); page.mouse.down(); page.mouse.move(k["x"] + 90, k["y"] + 6, steps=5); page.mouse.up(); page.wait_for_timeout(1200); t = eval(run(page, "print(layer('Drawing').shapes[0])")); assert t["c"][1][0] > s["c"][1][0] + .5 and t["c"][0] == pytest.approx(s["c"][0], abs=.02)
    page.locator("#dlist button", has_text="Flip").click(); page.wait_for_timeout(1000); assert eval(run(page, "print(layer('Drawing').shapes[0])"))["c"][0] == t["c"][2]; page.locator("#dlist button", has_text="Delete").click(); page.wait_for_function("!studio.S.panels.at(-1).layers.length", timeout=10000); page.evaluate("studio.W.preset('Standard')")
def test_loops_of_lines_wind_and_drawings_move(page):
    run(page, MAKE + "contour([warm(k * 3) for k in range(3)], [270, 280])\nu = warm(0).like(np.full((120, 160), 10.), unit='m/s'); wind([u, u], [u, u * -1], style='barbs')"); drawn(page); src = "(() => { const v = [...studio.views.values()][0]; return JSON.stringify(v.map.getSource('s' + v.specs[0].id).serialize().data.features.map(f => f.geometry.coordinates[0]).slice(0, 3)) })()"; page.locator("#ticks button").first.click(); page.wait_for_timeout(800); a = page.evaluate(src); page.locator("#ticks button").last.click(); page.wait_for_timeout(800); assert a != page.evaluate(src) and a != "[]"
def test_station_plots_use_weather_symbols(page):
    """Symbols are yellow and nothing else on a station plot is. Systems smooth text differently, so it is the hue that counts, not the exact color."""
    yellow = "(() => { const c = document.querySelector('canvas.wind'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i + 3] > 60 && d[i] > 110 && d[i + 1] - d[i + 2] > .25 * d[i] && d[i] >= d[i + 1]; return n })()"
    def plot(weather): run(page, f"clear()\nimport pandas as pd\nshow_stations(pd.DataFrame(dict(id=['A', 'B'], lat=[40., 41], lon=[-95., -93], temperature=[20., 10], dewpoint=[18., 9], direction=[180., 90], speed=[15., 60], pressure=[1002., 1012], sky=[8, 4], weather={weather}, report=['x', 'y'])))"); drawn(page); return page.evaluate(yellow)
    assert plot(['', '']) < 5; n = plot(['+TSRA', '-SN']); assert n > 25, n; assert page.evaluate("document.fonts.check('19px wx', '\\uea03')")
