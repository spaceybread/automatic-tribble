"""Weather fronts and free drawing: the official analysis from the US Weather Prediction Center, and your own."""
import datetime as dt, json, re, urllib.parse
import numpy as np
from .nexrad import _when

FRONTS = {"cold": "Cold front", "warm": "Warm front", "stationary": "Stationary front", "occluded": "Occluded front", "trough": "Trough", "dryline": "Dryline", "squall": "Squall line"}
KINDS = {**FRONTS, "line": "Line", "arrow": "Arrow", "area": "Area", "high": "High", "low": "Low", "text": "Text", "mark": "Mark"}
ONE = {"high", "low", "text", "mark"}          # shapes that need a single place
CODES = {"COLD": "cold", "WARM": "warm", "STNRY": "stationary", "OCFNT": "occluded", "TROF": "trough", "DRYLN": "dryline", "SQLN": "squall"}
COLORS = {"cold": "#3d7bff", "warm": "#ff3b30", "stationary": "#ff3b30", "occluded": "#b04dff", "trough": "#ff9d3c", "dryline": "#c98a4b", "squall": "#ff5d8f", "line": "#ffd23f", "arrow": "#ffd23f", "area": "#ffd23f", "high": "#3d7bff", "low": "#ff3b30", "text": "#ffffff", "mark": "#ffd23f"}


def _curve(xy, closed=False):
    """A smooth line through every point."""
    p = np.asarray(xy, float)
    if len(p) < 3 and not closed: return p
    q = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]; ks = [0.0]
        for u, v in ((a, b), (b, c), (c, d)): ks.append(ks[-1] + max(1e-6, np.hypot(*(v - u))) ** .5)          # spacing that never makes loops or overshoots
        n = int(np.clip(np.hypot(*(c - b)) / .25, 4, 60)); t = np.linspace(ks[1], ks[2], n, endpoint=False)[:, None]; m = lambda u, v, i, j: ((ks[j] - t) * u + (t - ks[i]) * v) / (ks[j] - ks[i]); A, B, C = m(a, b, 0, 1), m(b, c, 1, 2), m(c, d, 2, 3); D, E = ((ks[2] - t) * A + (t - ks[0]) * B) / (ks[2] - ks[0]), ((ks[3] - t) * B + (t - ks[1]) * C) / (ks[3] - ks[1]); out.append(((ks[2] - t) * D + (t - ks[1]) * E) / (ks[2] - ks[1]))
    return np.vstack(out + [q[-2][None]])


def _shape(kind, points, text=None, color=None, width=None, smooth=None):
    from .solid import _hex
    k = {v.lower(): k for k, v in KINDS.items()}.get(str(kind).lower(), str(kind).lower())
    if k not in KINDS: raise ValueError(f"There is no shape called {kind!r}. Shapes: {', '.join(KINDS)}")
    p = np.atleast_2d(np.asarray(points, float))
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all(): raise ValueError("points needs (lat, lon) pairs")
    if np.abs(p[:, 0]).max() > 90 or np.abs(p[:, 1]).max() > 360: raise ValueError("lat runs from -90 to 90 and lon from -180 to 180. Points are (lat, lon)")
    least = 1 if k in ONE else 3 if k == "area" else 2
    if len(p) < least: raise ValueError(f"{KINDS[k]} needs at least {least} point{'s' * (least > 1)}")
    if k == "text" and not text: raise ValueError("Text needs some words")
    if k in ONE: p = p[:1]
    lon = np.degrees(np.unwrap(np.radians(p[:, 1]))); lon -= 360 * np.round(lon.mean() / 360); p = np.c_[lon, p[:, 0]]; smooth = k in FRONTS if smooth is None else smooth
    return {"k": k, "c": np.round(p, 4).tolist(), "xy": np.round(_curve(p, k == "area") if smooth else np.vstack([p, p[:1]]) if k == "area" else p, 4).tolist(), "t": None if text is None else str(text)[:200], "color": _hex(color) if color else COLORS[k], "w": float(width or 3), "s": bool(smooth)}


def _store(shapes): from .session import _blob; return _blob(np.frombuffer(json.dumps(shapes).encode(), "u1"))


def _layer(frames, name, new, bounds=None):
    from .session import _add
    return _add({"kind": "drawing", "name": name, "unit": None, "bounds": bounds, "frames": frames}, None, new)


def draw(kind, points, text=None, color=None, width=None, smooth=None, name="Drawing", new=False):
    """Draws on the active map: a front, line, arrow, area, high, low, text or mark.

    draw('cold', [(42, -100), (38, -101), (34, -104)])      teeth point to the left of the way you draw
    draw('low', (41, -99), '1002')
    Everything drawn with the same name goes in one layer. Use its flip(), move() and erase() to change shapes.
    """
    from .session import S, _publish
    s = _shape(kind, points, text, color, width, smooth); p = None if new else S["active"]; l = next((x for x in reversed(p.layers) if x._s["kind"] == "drawing" and x.name == name), None) if p else None
    if l is None: return _layer([{"time": None, "shapes": _store([s])}], name, new)
    l._shapes(l.shapes + [s]); _publish(); return l


# ---------- the official analysis
def _places(words):
    out = []
    for w in words:
        if re.fullmatch(r"\d{4,5}", w): out.append((float(w[:2]), -float(w[2:])))                     # older bulletins: whole degrees
        elif re.fullmatch(r"\d{6,7}", w): out.append((float(w[:3]) / 10, -float(w[3:]) / 10))
    return out


def read_bulletin(text):
    """Fronts, highs and lows in a coded surface analysis (CODSUS): (valid time as written, shapes)."""
    valid = re.search(r"VALID\s+(?:AT\s+)?(\d{6,8})Z", text); shapes, cur = [], None; body = text[valid.end():] if valid else text
    def flush():
        if not cur: return
        kind, w = cur
        if kind in ("HIGHS", "LOWS"):
            i = 0
            while i + 1 < len(w):
                if re.fullmatch(r"\d{3,4}", w[i]):
                    p = _places(w[i + 1:i + 2])
                    if p: shapes.append(_shape(kind[:-1].lower(), p, w[i]))
                    i += 2
                else: i += 1
        else:
            p = [q for i, q in enumerate(_places(w)) if i == 0 or q != _places(w)[i - 1]]
            if len(p) > 1: shapes.append(_shape(CODES[kind], p))
    for line in body.splitlines():
        w = line.split()
        if not w or w[0] in ("$$", "NNNN"): continue
        if w[0] in CODES or w[0] in ("HIGHS", "LOWS"): flush(); cur = (w[0], w[1:])
        elif cur and re.fullmatch(r"[\d ]+", line.strip()): cur[1].extend(w)
        elif re.fullmatch(r"\d{3}", w[0]) or "\x03" in line: flush(); cur = None
    flush(); return valid[1] if valid else None, shapes


def _bulletins(t0, t1, limit):
    """(valid time, shapes) of every analysis issued between two times, oldest first."""
    from .obs import IEM, _get
    q = urllib.parse.urlencode({"pil": "CODSUS", "fmt": "text", "limit": limit, "sdate": t0.strftime("%Y-%m-%dT%H:%MZ"), "edate": t1.strftime("%Y-%m-%dT%H:%MZ")}); got = {}
    for part in re.split(r"(?=CODED SURFACE FRONTAL POSITIONS)", _get(f"{IEM}cgi-bin/afos/retrieve.py?{q}").decode("ascii", "ignore"))[1:]:
        v, shapes = read_bulletin(part)
        if not v or not shapes: continue
        # the valid time holds no year, and older ones hold only day and hour
        mo, day, hour, minute = (int(v[:2]), int(v[2:4]), int(v[4:6]), int(v[6:8] or 0)) if len(v) == 8 else (int(v[:2]), int(v[2:4]), int(v[4:6]), 0)
        if mo > 12: continue
        c = [dt.datetime(y, mo, day, hour % 24, minute, tzinfo=dt.timezone.utc) for y in {t0.year, t1.year, t1.year - 1} if not (mo == 2 and day == 29 and y % 4)]
        if not c: continue
        at = min(c, key=lambda x: abs(x - t1)); n = sum(len(s["c"]) for s in shapes)
        if at not in got or n > got[at][0]: got[at] = n, shapes                                        # two versions come out; keep the finer one
    return [(k, got[k][1]) for k in sorted(got)]


def fronts(time=None, frames=1, name="Fronts", new=False):
    """Draws the US Weather Prediction Center's fronts, highs and lows over North America: the latest, or the last before a UTC time.

    frames makes a loop, three hours apart.
    """
    if not 1 <= frames <= 24: raise ValueError("frames can be 1 to 24")
    t1 = _when(time) if time is not None else dt.datetime.now(dt.timezone.utc); got = [x for x in _bulletins(t1 - dt.timedelta(hours=9 + 3 * frames), t1 + dt.timedelta(hours=3 if time is not None else 0), 12 + 8 * frames) if x[0] <= t1]
    if not got: raise ValueError(f"No surface analysis was found for {t1:%Y-%m-%d %H:%M} UTC")
    got = got[-frames:]; return _layer([{"time": k.strftime("%Y-%m-%dT%H:%M:%SZ"), "shapes": _store(s)} for k, s in got], name, new, [-130.0, -60.0, 20.0, 55.0])
