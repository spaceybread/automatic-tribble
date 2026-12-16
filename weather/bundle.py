"""Opens McIDAS-V and IDV bundles (.mcv, .mcvz, .xidv, .zidv) by turning them into Python.

    open_bundle('storm.mcv')            opens it: one map for every panel
    print(bundle_to_python('storm.mcv'))  shows the Python it becomes, to keep and change
"""
import datetime as dt, hashlib, re, sys, zipfile
from pathlib import Path
import numpy as np
from .data import MOVED
from .engine import RUN
from .javaxml import Obj, array, parse

_PLAIN = {"ImagePlanViewControl", "ImageSequenceControl", "ImageMovieControl", "ColorPlanViewControl", "ColorFilledContourPlanViewControl", "MultiSpectralControl", "HydraControl", "TopographyControl", "LoadBalancedPlanViewControl"}


def table_colors(t):
    """The colors of a described color table, as rows of 0 to 1, or None."""
    v = (t or {}).get("Table"); c = [array(x) if isinstance(x, str) else x for x in v] if isinstance(v, list) else None
    if not c or len(c) < 3 or any(x is None or len(x) < 2 for x in c[:3]): return None
    return np.clip(np.stack([np.asarray(x, float) for x in c[:3]], 1), 0, 1)


class _Missing(Exception): pass


class Bundle:
    """A bundle, read but not opened: .code() is the Python it becomes, .notes what could not be carried over."""
    def __init__(self, path, data=None):
        self.path = Path(path).expanduser(); self.data = {str(k): v for k, v in (data or {}).items()}; self.notes, self.files = [], {}
        if not self.path.exists(): raise FileNotFoundError(f"No bundle at {self.path}")
        b = self.path.read_bytes()
        if b[:2] == b"PK": b = self._unzip(b)
        r = parse(b)
        if not isinstance(r, dict) or not ({"displaycontrols", "datasources", "viewmanagers"} & set(r)): raise ValueError(f"{self.path.name} is not a McIDAS-V or IDV bundle")
        self.sources = [s for s in r.get("datasources") or [] if isinstance(s, Obj)]; self.controls = [c for c in r.get("displaycontrols") or [] if isinstance(c, Obj)]; self.views = [v for v in r.get("viewmanagers") or [] if isinstance(v, Obj)]; self.version = r.get("mcvversion") or r.get("version"); self._names = {}; self._setup = []; self._cells = []; self._build()

    def _unzip(self, b):
        """Takes the bundle and the data packed with it out of a zip. Names inside are never trusted as paths."""
        import io
        z = zipfile.ZipFile(io.BytesIO(b)); out = RUN / "bundles" / hashlib.blake2b(b, digest_size=8).hexdigest(); out.mkdir(parents=True, exist_ok=True); main = None
        if sum(i.file_size for i in z.infolist()) > 8e9: raise ValueError("This bundle unpacks to more than 8 GB")
        for i in z.infolist():
            n = Path(i.filename.replace("\\", "/")).name
            if i.is_dir() or not n or n.startswith("."): continue
            if n.lower().endswith((".mcv", ".xidv")) and main is None: main = z.read(i); continue
            p = out / n; self.files[n] = p
            if not p.exists() or p.stat().st_size != i.file_size: p.write_bytes(z.read(i))
        if main is None: raise ValueError(f"{self.path.name} holds no bundle")
        return main

    def _note(self, t):
        if t not in self.notes: self.notes.append(t)

    # ---- files and addresses
    def _find(self, s):
        """Where a file from the author's computer is on this one."""
        s = str(s); n = Path(s.replace("\\", "/").replace("%", "")).name
        if re.match(r"(https?|dods|adde)://", s): return next((str(p) for k, p in self.files.items() if len(n) > 8 and k.endswith(n)), s)        # packed with the bundle
        for p in (Path(s), *([self.files[n]] if n in self.files else []), self.path.parent / n):
            if p.exists(): return str(p)
        m = [p for k, p in self.files.items() if k.endswith(n) or n.endswith(re.sub(r"^data_\d+_", "", k))]
        if m: return str(m[0])
        raise _Missing(f"the file {n} is not on this computer. Put it next to the bundle, or give data={{'{self._label}': 'its path'}}")

    def _paths(self, s):
        """The files or addresses a data source uses."""
        self._label = s.get("Name") or s.cls
        for k, v in self.data.items():
            if k.lower() == str(self._label).lower(): return [str(Path(x).expanduser()) for x in (v if isinstance(v, (list, tuple)) else [v])]
        l = []
        for k in ("Sources", "Files", "DatasetName", "Source", "File", "FileNameOrPattern", "Filename", "sourceFiles"):
            v = s.get(k)
            if v: l = [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x]
            if l: break
        if not l:                                                        # HYDRA sources keep their files in the constructor or properties
            l = [x for x in self._strings(s.get("_args")) + self._strings(s.get("Properties")) if re.search(r"[/\\].+\.\w{2,5}$", x) and not x.startswith("/auxdata")]
        if l and all(x.endswith(("Catalog.xml", "catalog.xml")) for x in l) or not l: raise _Missing("the bundle does not say where its data is")
        return list(dict.fromkeys(self._find(x) for x in l))

    def _strings(self, v, d=0):
        if isinstance(v, str): return [v]
        if d > 4: return []
        return [x for q in (v.values() if isinstance(v, dict) else v if isinstance(v, list) else []) for x in self._strings(q, d + 1)]

    def _fresh(self, url):
        """Forecast servers keep a few weeks. Older addresses are pointed at the latest run of the same model."""
        m = re.search(r"/grib/(NCEP/\w+/\w+)/.*?(\d{8})_(\d{4})", url) or re.search(r"/fmrc/(NCEP/\w+/\w+)/.*?(\d{8})_(\d{4})", url)
        if not m or not re.search(r"thredds\w*\.ucar|motherlode", url): return url.replace("http://thredds.ucar", "https://thredds.ucar").replace("dods://", "https://") if re.search(r"dodsC", url, re.I) else url
        if dt.datetime.now() - dt.datetime.strptime(m[2], "%Y%m%d") < dt.timedelta(days=20): return url
        self._note(f"The forecast from {m[2][:4]}-{m[2][4:6]}-{m[2][6:]} is no longer on the server, so the latest one of the same model is used"); return f"dods://thredds.ucar.edu/thredds/dodsC/grib/{m[1]}/Best"

    def _var(self, base, code):
        """A named variable for some data, made once."""
        for n, c in self._setup:
            if c == code: return n
        n = re.sub(r"\W+", "_", base).strip("_").lower() or "data"; n = f"d_{n}" if n[0].isdigit() else n; k, i = n, 1
        while any(n == x for x, _ in self._setup): i += 1; n = f"{k}{i}"
        self._setup.append((n, code)); return n

    # ---- data
    def _grid(self, s):
        p = self._paths(s); u = self._fresh(p[0])
        if len(p) > 1: self._note(f"{s.get('Name')}: only the first of {len(p)} files is opened")
        return self._var("forecast" if "://" in u else "grid", "gfs()" if u.endswith("GFS/Global_onedeg/Best") else f"load({u!r})")

    @staticmethod
    def _real(v):
        """A number out of a VisAD Real, or a labelled one."""
        if isinstance(v, (int, float)): return float(v)
        if isinstance(v, Obj): return Bundle._real(v.get("Id")) if v.cls == "TwoFacedObject" else next((float(x) for x in v.get("_args") or [] if isinstance(x, (int, float)) and not isinstance(x, bool)), None)
        return None

    def _level(self, c): s = c.get("DataSelection") or {}; return next((x for x in (self._real(s.get("FromLevel")), self._real(c.get("Level"))) if x is not None), None)

    def _leaves(self, d):
        """Source and variable names behind a data choice, in order."""
        if d.cls == "DerivedDataChoice" or d.get("Choices"):
            u = d.get("UserSelectedChoices"); l = [u[k] for k in sorted(u)] if isinstance(u, dict) and u else d.get("Choices") or []; return [x for q in l if isinstance(q, Obj) for x in self._leaves(q)]
        n = d.get("Id") if isinstance(d.get("Id"), str) and d.get("DataSource") is not None and "Grid" in d["DataSource"].cls else d.get("Name"); return [(d.get("DataSource"), n or d.get("Name"), d)]

    _MATH = re.compile(r"^[\w\s.+\-*/(),]+$")

    def _field(self, c, d, volume=False):
        """Python for the grid a layer shows: an image at its level, or the whole block."""
        L = self._leaves(d)
        if not L or L[0][0] is None: raise _Missing("its data source is not in the bundle")
        lev = None if volume else self._level(c)
        def one(s, n): g = self._grid(s); return f"{g}.volume({n!r})" if volume else f"level({g}, {n!r}{'' if lev is None else f', {lev:g}'})"
        a = [one(s, n) for s, n, _ in L]; f = (d.get("Formula") or "").strip(); name = str(d.get("Name"))
        if d.cls != "DerivedDataChoice" or len(a) == 1 and not f: return a[0]
        if "WindSpeed" in f or name.lower() in ("windspeed", "wind_speed", "speed"): return f"np.hypot({a[0]}, {a[1]})"
        if d.get("Choices") and not f: return a[0]                         # a field draped over terrain: the field is what counts
        u = d.get("UserSelectedChoices")
        if isinstance(u, dict) and u and self._MATH.match(f) and not re.search(r"[A-Za-z_]\w*\s*\(", f):
            v = {k: f"({self._field(c, x, volume)})" for k, x in u.items() if isinstance(x, Obj)}; return re.sub(r"[A-Za-z_]\w*", lambda m: v.get(m[0], m[0]), f)
        raise _Missing(f"its formula {f or name!r} has no counterpart yet")

    def _adde(self, s, d):
        """Python for images from an ADDE server, or the files packed in their place."""
        l = [x.get("Source") for x in s.get("ImageList") or [] if isinstance(x, Obj) and x.get("Source")] or ([s["Source"]] if isinstance(s.get("Source"), str) else [x for x in s.get("Sources") or [] if isinstance(x, str)])
        if isinstance(d.get("Id"), list): l = [x["Source"] for x in d["Id"] if isinstance(x, Obj) and x.get("Source")] or l
        if not l: raise _Missing("the bundle does not say which images it used")
        if not any(str(x).startswith("adde://") for x in l):
            p = [self._find(x) for x in l]; return self._var("images", f"[load(p) for p in {p!r}]" if len(p) > 1 else f"load({p[0]!r})")
        packed = [p for k, p in sorted(self.files.items()) if k.lower().endswith(".area") and (self._stem(s) in self._plain(k) or sum("Adde" in x.cls for x in self.sources) == 1)]
        if packed: return self._var("images", f"[load(p) for p in {[str(p) for p in packed]!r}]" if len(packed) > 1 else f"load({str(packed[0])!r})")
        q = [{k.upper(): v for k, v in re.findall(r"[?&](\w+)=([^&]*)", x)} for x in l]; a = q[0]; host = re.match(r"adde://([^/]+)/", l[0])[1]; host = MOVED.get(host, host); k = {}; pr = (d.get("DataSelection") or s.get("DataSelection") or {}).get("Properties") or {}; a = {**a, **{x: v for x, v in pr.items() if x in ("MAG", "LATLON", "LINELE", "SIZE", "PLACE", "UNIT") and isinstance(v, str) and v}}; b = d.get("Id")
        if isinstance(b, Obj) and b.cls == "BandInfo": a["BAND"] = str(b.get("BandNumber") or a.get("BAND", "")); a["UNIT"] = re.sub(r".*_", "", str(d.get("Name"))) if re.search(r"_(RAW|BRIT|RAD|TEMP|ALB|REF)$", str(d.get("Name"))) else b.get("PreferredUnit") or a.get("UNIT")
        if a.get("ID"):
            k["id"] = a["ID"]; m = re.match(r"\d{4}", (a.get("DAY") or "").split()[0] if a.get("DAY") else "")
            if "NEXR" in a.get("GROUP", "") or m and "REF" in a.get("DESCRIPTOR", a.get("DESCR", "")).upper() or str(a.get("DESCR", a.get("DESCRIPTOR"))).startswith("BREF"): return self._nexrad(a["ID"], q)
        if a.get("BAND") not in (None, "", "ALL"): k["band"] = int(float(a["BAND"])) if re.fullmatch(r"[\d.]+", a["BAND"]) else a["BAND"]
        if a.get("UNIT"): k["unit"] = a["UNIT"]
        if a.get("MAG"): k["mag"] = tuple(int(float(x)) for x in a["MAG"].split()[:2])
        if a.get("LATLON"): la, lo = a["LATLON"].split()[:2]; k["latlon"] = f"{float(la):g} {float(lo):g}"; k["place"] = "CENTER"
        elif a.get("LINELE") and re.match(r"\d", a["LINELE"]) and a.get("PLACE"): k["linele"] = a["LINELE"]; k["place"] = a["PLACE"]
        if a.get("SIZE"): k["size"] = a["SIZE"] if a["SIZE"].upper() != "ALL" else "99999 99999"
        times = [(x.get("DAY"), x.get("TIME")) for x in q]; text = ", ".join(f"{x}={v!r}" for x, v in k.items()); who = f"{host!r}, {a.get('GROUP', '')!r}, {a.get('DESCRIPTOR', a.get('DESCR', ''))!r}"
        if all(x[0] for x in times):
            t = [(x[0].split()[0], re.sub(r"[IF]", "", x[1] or "").split()[0] if x[1] else None) for x in times]; t = sorted({(u, v[:2] + ":" + v[2:4] + ":" + v[4:6] if v and ":" not in v else v) for u, v in t}, key=lambda q: (q[0], q[1] or "")); self._note("Images from fixed dates only load if the server still keeps them"); f = f"adde({who}, day=f'{{d}} {{d}}', time=f'{{t}} {{t}} I', {text})"; return self._var("images", f"[{f} for d, t in {t!r}]" if len(t) > 1 else f"adde({who}, day='{t[0][0]} {t[0][0]}', time='{t[0][1]} {t[0][1]} I', {text})")
        sel = (d.get("DataSelection") or {}).get("Times"); n = min(len(sel) if isinstance(sel, list) and sel else len(q), 30); return self._var("images", f"adde({who}, {text}{f', frames={n}' if n > 1 else ''})")

    def _nexrad(self, station, urls):
        """Old image servers also carried radar pictures. The scans themselves are in the public archive."""
        t = []
        for x in urls:
            d, h = (x.get("DAY") or "").split(), (x.get("TIME") or "").split()
            if d and h:
                v = h[0].replace(":", "")
                try: t.append(dt.datetime.strptime(d[0] + v[:4], "%Y%j%H%M"))
                except ValueError: pass
        s = station.upper(); s = "K" + s if len(s) == 3 else s; n = len(urls); self._note("Radar pictures are replaced by the radar's own scans, from the public archive")
        when = f", {(max(t) + dt.timedelta(minutes=2)).strftime('%Y-%m-%d %H:%M')!r}" if t else ""; many = f", frames={min(n, 24)}" if n > 1 else ""; return self._var(f"{s} scans", f"radar({s!r}{when}{many})")

    def _plain(self, s): return re.sub(r"[^a-z0-9]", "", str(s).lower())
    def _stem(self, s): return self._plain(re.split(r"\s-\s|\(", str(s.get("Name") or s.cls))[0])[:12]

    def _radar(self, s, d):
        """NEXRAD files on expired addresses come from the public archive instead."""
        p = []
        for x in s.get("Sources") or s.get("Files") or []:
            m = re.search(r"Level2_(\w{4})_(\d{8})_(\d{4})", str(x)) or re.search(r"(\w{4})(\d{8})_(\d{4})", str(x)); local = self._try(x)
            p.append((m[1], f"{m[2][:4]}-{m[2][4:6]}-{m[2][6:]} {m[3][:2]}:{m[3][2:]}") if m and not local else local)
        if not p or None in p: raise _Missing("the radar files are not on this computer, and their names do not say which scans they were")
        if all(isinstance(x, tuple) for x in p): p.sort(key=lambda x: x[1]); site, last = p[-1]; return self._var(f"{site} scans", f"radar({site!r}, {self._minute_after(last)!r}{f', frames={len(p)}' if len(p) > 1 else ''})"), len(p) > 1
        l = [x for x in p if isinstance(x, str)]; return self._var("scans", f"[load(p) for p in {l!r}]" if len(l) > 1 else f"load({l[0]!r})"), len(l) > 1

    @staticmethod
    def _minute_after(t): return (dt.datetime.strptime(t, "%Y-%m-%d %H:%M") + dt.timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M")

    def _try(self, x):
        try: p = self._find(x); return None if "://" in p else p
        except _Missing: return None

    # ---- looks
    def _colors(self, c):
        """The color table and range of a layer as keyword text."""
        from .session import TABLES
        t = c.get("ColorTable"); out = ""; n = (t or {}).get("Name"); rows = table_colors(t)
        if n and n != "default":
            have = n if n in TABLES else next((k for k in TABLES if k.lower() == n.lower()), None)
            if have: out += f", cmap={have!r}"
            elif rows is not None:
                i = np.linspace(0, len(rows) - 1, min(len(rows), 64)).round().astype(int); h = ["#%02x%02x%02x" % tuple(int(round(v * 255)) for v in rows[j]) for j in i]; line = f"color_table({n!r}, {' '.join(h)!r}.split())"
                if line not in self._cells_top: self._cells_top.append(line)
                out += f", cmap={n!r}"
        r = c.get("Range")
        if isinstance(r, dict):
            a, b = float(r.get("Min") or 0), float(r.get("Max") or 0)
            if b > a and np.isfinite([a, b]).all() and abs(b) < 1e30: out += f", range=({a:g}, {b:g})"
            elif a > b and np.isfinite([a, b]).all(): out += f", range=({b:g}, {a:g})"; n and self._note(f"{n} ran from high to low. Its colors may be the other way round")
        return out

    def _clear(self, c):
        """Tables that begin see-through leave low values empty."""
        t = (c.get("ColorTable") or {}).get("Table"); a = array(t[3]) if isinstance(t, list) and len(t) > 3 and isinstance(t[3], str) else None; r = c.get("Range") or {}; lo, hi = float(r.get("Min") or 0), float(r.get("Max") or 0)
        if a is None or len(a) < 2 or a[0] > .5 or not (a > .5).any() or hi <= lo: return ""
        return f".hide_below = {lo + (hi - lo) * int(np.argmax(a > .5)) / len(a):.4g}"

    def _unit(self, c):
        u = c.get("DisplayUnitName") or c.get("ColorUnitName"); return f", unit={u!r}" if isinstance(u, str) and u and u not in ("gpm", "gp m") else ""

    @staticmethod
    def _rect(r, p):
        """x, y, width and height of a map area, however it was written."""
        a = [float(v) for v in r.get("_args") or [] if isinstance(v, (int, float))]
        if len(a) == 4: return min(a[0], a[2]), min(a[1], a[3]), abs(a[2] - a[0]), abs(a[3] - a[1])
        if p.cls == "TrivialMapProjection": q = next((v.get("_args") for v in p.get("_args") or [] if isinstance(v, Obj) and len(v.get("_args") or []) == 4 and all(isinstance(z, (int, float)) for z in v["_args"])), None); return tuple(map(float, q)) if q else (0, 0, 0, 0)
        return tuple(float(r.get(k) or 0) for k in ("X", "Y", "Width", "Height"))

    def _glyph(self, g):
        """A drawing on the map: a line, a shape, some text or a mark."""
        p = [self._place_of(q) for q in g.get("Points") or []]; p = [q for q in p if q]; a = (g.get("Color") or {}).get("_args") if isinstance(g.get("Color"), Obj) else None; col = "#%02x%02x%02x" % tuple(a[:3]) if a and len(a) >= 3 and sum(a[:3]) > 60 else "#ffd23f"; t = g.get("Text")
        if not p or g.get("Visible") is False: return None
        if isinstance(t, str) and t.strip(): t = re.sub(r"<[^>]+>", "", t); return f"points({p[0][0]}, {p[0][1]}, text={t!r}, color={col!r}, size=1, name={t[:40]!r})"
        if len(p) == 1: return f"points({p[0][0]}, {p[0][1]}, color={col!r}, name={str(g.get('Name') or 'Mark')!r})"
        if "Shape" in g.cls or "Rect" in g.cls: (a, b), (c, d) = p[0], p[1]; p = [(a, b), (a, d), (c, d), (c, b), (a, b)]
        elif g.get("Closed"): p.append(p[0])
        return f"line({[q[0] for q in p]}, {[q[1] for q in p]}, color={col!r}, width={float(g.get('LineWidth') or 2):g}, name={str(g.get('Name') or 'Drawing')!r})"

    def _place_of(self, v):
        """(lat, lon) of a described location."""
        a = v.get("_args") if isinstance(v, Obj) else None; a = next((x for x in a or [] if isinstance(x, list)), a) or []; q = {}
        if len(a) >= 2 and all(isinstance(x, (int, float)) for x in a[:2]): return round(a[0], 3), round((a[1] + 180) % 360 - 180, 3)
        for r in a:
            if isinstance(r, Obj): t = str(next((x.get("_name") for x in r.get("_args") or [] if isinstance(x, Obj)), "")); q[t[:3]] = self._real(r)
        return (round(q["Lat"], 3), round((q["Lon"] + 180) % 360 - 180, 3)) if q.get("Lat") is not None and q.get("Lon") is not None else None

    def _line(self, c, view):
        """The two ends of a cross section."""
        def pt(v):
            if not isinstance(v, Obj): return None
            a = v.get("_args") or []; l = next((x for x in a if isinstance(x, list)), a); q = {}
            for r in l:
                if isinstance(r, Obj) and r.cls == "Real": t = str(next((x.get("_name") for x in r.get("_args") or [] if isinstance(x, Obj)), "")); q["lat" if t.startswith("Lat") else "lon" if t.startswith("Lon") else "z"] = self._real(r)
            if "lon" in q: q["lon"] = (q["lon"] + 180) % 360 - 180
            return (round(q["lat"], 3), round(q["lon"], 3)) if q.get("lat") is not None and q.get("lon") is not None else None
        a, b = pt(c.get("StartPoint")), pt(c.get("EndPoint"))
        if a and b: return a, b
        s, e, p = c.get("StartCoord"), c.get("EndCoord"), (view or {}).get("MainProjection"); p = (p.get("Projection") or (p.get("_args") or [None])[0]) if isinstance(p, Obj) and p.cls == "ProjectionCoordinateSystem" else p
        if isinstance(s, Obj) and isinstance(e, Obj) and isinstance(p, Obj):
            from .oldproj import to_latlon
            r = p.get("DefaultMapArea") or {}; r = r.get("Rect") if isinstance(r.get("Rect"), dict) and r["Rect"].get("Width") else r; x, y, w, h = self._rect(r, p)
            if w and h:
                big = max(w, h); cx, cy = x + w / 2, y + h / 2; q = to_latlon(p, [cx + float(k.get("X") or 0) * big / 2 for k in (s, e)], [cy + float(k.get("Y") or 0) * big / 2 for k in (s, e)])
                if q is not None and np.isfinite(q).all(): return tuple((round(float(q[0][i]), 2), round(float(q[1][i]), 2)) for i in (0, 1))
        return None

    # ---- layers
    def _layer(self, c, view):
        """Lines of Python for one layer."""
        k, l = c.cls, [d for d in c.get("DataChoices") or [] if isinstance(d, Obj)]; look = self._colors(c); unit = self._unit(c); name = str(c.get("DisplayName") or k)
        if k == "RadarGridControl": la, lo = c.get("Lat"), c.get("Lon"); return [f"for km in (50, 100, 150, 200):\n    ring({la:.3f}, {lo:.3f}, km=km, name=f'{{km}} km')"] if la is not None else []
        if k == "TransectDrawingControl":
            out = []
            for g in c.get("Glyphs") or []:
                p = [q.get("_args") for q in (g.get("Points") or []) if isinstance(q, Obj) and len(q.get("_args") or []) >= 2] if isinstance(g, Obj) else []; p = [list(q) for q in (self._place_of(x) for x in g.get("Points") or []) if q]
                if len(p) > 1 and all(isinstance(x, (int, float)) for q in p for x in q[:2]): out.append(f"line({[round(q[0], 3) for q in p]}, {[round(q[1], 3) for q in p]}, name={str(g.get('Name') or 'Transect')!r})")
            return out
        if k == "StationLocationControl":
            if any("NEXRAD" in str(x) for x in c.get("StationTableNames") or []): return ["from weather.nexrad import SITES\npoints([s['lat'] for s in SITES.values()], [s['lon'] for s in SITES.values()], text=list(SITES), size=3, name='NEXRAD sites')"]
            raise _Missing("its station list is not here")
        if c.get("Glyphs"): return [x for x in (self._glyph(g) for g in c["Glyphs"] if isinstance(g, Obj)) if x]
        if not l: raise _Missing("it holds no data of its own")
        d = l[0]; s = next((x[0] for x in self._leaves(d) if x[0] is not None), None); kind = s.cls if s is not None else ""
        if k == "StationModelControl" or "Point" in kind and "Grid" not in kind:
            if "AddePoint" in kind or "Metar" in kind or "SFCHOURLY" in str(s): self._note("Surface reports are the latest ones, not those from when the bundle was saved"); return ["show_stations()"]
            raise _Missing("it plots point data from a file, which is not supported yet")
        if "Radar" in kind and "Adde" not in kind:
            v, many = self._radar(s, d); o = d.get("Id"); o = o.get("Objects") if isinstance(o, Obj) else o; o = o if isinstance(o, list) else []; t = next((x for x in o if isinstance(x, str) and "[" in x), str(d.get("Name"))); p = next((b for a, b in (("eflectivity", "zdr") if "ifferentialR" in t else ("eflectivity", "reflectivity"), ("elocity", "velocity"), ("idth", "width"), ("orrelation", "correlation"), ("ifferentialPhase", "phase")) if a in t), "reflectivity"); e = self._level(c); e = e if e is not None else next((x for x in o if isinstance(x, float)), 0.5)
            if "Isosurface" in k or "ThreeD" in k: return [f"isosurface({v}, {float(c.get('SurfaceValue') or 40):g})"]
            if "Volume" in k: return [f"volume_render({v})"]
            return [f"show(sweeps({v}, {p!r}, {e:g}){look})"]
        if "Json" in kind or k == "DrawingControl" and "Json" in kind: p = self._paths(s); len(p) > 1 and self._note(f"{s.get('Name')}: only the last of {len(p)} times is drawn"); return [f"outlines({p[-1]!r}, values='PROB'{look}, name={str(d.get('Name'))!r}, unit='%')"]
        if "AddeImage" in kind or kind in ("ImageDataSource", "AreaImageDataSource", "FileImageDataSource") or "Image" in kind and "Grid" not in kind: return [f"show({self._adde(s, d)}{look}, name={self._title(s, d)!r})"]
        if "MultiSpectral" in kind or "Hydra" in kind or "HYDRA" in kind or "Suomi" in kind or "Swath" in kind:
            p = self._paths(s); v = self._var("granule", f"load({p[0]!r})" if len(p) == 1 else f"load({p!r})"); q = (d.get("DataSelection") or {}).get("Properties") or {}; w = q.get("selectedchannel"); w = self._real(w) if not isinstance(w, (int, float)) else w; look = look if "adiance" not in str(d.get("Name")) and "missive" not in str(d.get("Name")) else ", cmap=" + repr(next((x for x in ("Inverse Gray shade", "Gray scale") if x in look), "Gray scale"))
            if "adiance" in str(d.get("Name")) or "missive" in str(d.get("Name")): self._note("Infrared channels are shown as brightness temperature, with a range to fit, where the bundle had radiance")
            return [f"show({v}[{w:g}]{look})" if w is not None else f"show({v}{look})"]
        if "Grid" not in kind and "Dods" not in kind and "Trajectory" not in kind: raise _Missing(f"data of the kind {kind or 'it uses'} is not supported yet")
        flow = "Flow" in k or "low" in str(d.get("Name")).lower() and "ector" in (d.get("Formula") or ""); n3 = "ThreeDSurface" in k or "VolumeRender" in k
        if flow:
            L = self._leaves(d)
            if len(L) < 2: raise _Missing("it does not name both parts of the wind")
            z = self._level(c); z = "" if z is None else f", {z:g}"; g = [f"level({self._grid(x[0])}, {x[1]!r}{z})" for x in L[:2]]; return [f"wind({g[0]},\n     {g[1]}, style={'flow' if c.get('Streamlines') else 'barbs'!r})"]
        if "CrossSection" in k:
            q = self._line(c, view)
            if q is None: raise _Missing("where its line runs cannot be worked out")
            L = self._leaves(d); g = self._grid(L[0][0])
            if d.cls == "DerivedDataChoice" and len(L) > 1:
                if "WindSpeed" not in (d.get("Formula") or "") and "speed" not in str(d.get("Name")).lower(): raise _Missing(f"its formula {d.get('Formula')!r} has no counterpart yet")
                self._note("Cross sections of wind speed are drawn from the eastward part, with the northward part as lines"); return [f"line([{q[0][0]}, {q[1][0]}], [{q[0][1]}, {q[1][1]}], name='Cross section')", f"plot_section({g}, {L[0][1]!r}, {q[0]}, {q[1]}, lines={L[1][1]!r})"]
            return [f"line([{q[0][0]}, {q[1][0]}], [{q[0][1]}, {q[1][1]}], name='Cross section')", f"plot_section({g}, {L[0][1]!r}, {q[0]}, {q[1]}{unit and ''})"]
        if any(x in k for x in ("Sounding", "Aerological")):
            p = c.get("ProbeLocation") or c.get("InitialLocation"); a = p.get("_args") if isinstance(p, Obj) else None
            if not a or len(a) < 2: raise _Missing("where its sounding was taken is not in the bundle")
            return [f"plot_skewt({self._grid(s)}.sounding({a[0]:.2f}, {a[1]:.2f}))"]
        f = self._field(c, d, volume=n3)
        if "ThreeDSurface" in k:
            v = self._var(str(d.get("Name")), f); L = self._leaves(d); z = c.get('SurfaceValue'); return [f"isosurface({v}, in_unit({z:g}, {c.get('DisplayUnitName')!r}, {v}){self._paint(c)})" if isinstance(z, (int, float)) and np.isfinite(z) else f"isosurface({v}, ({v}.min() + {v}.max()) / 2)"]
        if n3: return [f"volume_render({self._var(str(d.get('Name')), f)})"]
        v = f"{f}"
        if unit: v = f"as_unit({f}{unit})"
        if "Contour" in k and "Filled" not in k and not c.get("ColorFill"):
            q = c.get("ContourInfo") or {}; a, b, i = (float(q.get(x) or 0) for x in ("Min", "Max", "Interval")); lev = f", levels=np.arange({a:g}, {b + i / 2:g}, {i:g})" if i > 0 and b > a and (b - a) / i <= 60 else ""; cm = re.sub(r", range=\([^)]*\)", "", look); cm = ", color='#ffffff'" if "White" in cm else cm; return [f"contour({v}{lev}{cm})"]
        if k in _PLAIN or "PlanView" in k or "Plan" in k: return [f"show({v}{look}){self._clear(c)}"]
        if "Transect" in k: raise _Missing("use Transect under Analyze to draw one")
        raise _Missing("this kind of layer does not exist here yet")

    def _paint(self, c):
        """One color for an isosurface: the one its value had in the color table."""
        t = table_colors(c.get("ColorTable")); r = c.get("Range") or {}; v = c.get("SurfaceValue")
        if t is None or v is None: return ""
        a, b = float(r.get("Min") or 0), float(r.get("Max") or 0); q = t[int(np.clip((v - a) / (b - a) if b > a else .5, 0, 1) * (len(t) - 1))]; q = q if q.max() > .25 else np.array([.42, .72, 1]); return ", color=" + repr("#%02x%02x%02x" % tuple(int(round(x * 255)) for x in q))

    @staticmethod
    def _title(s, d): n = str(s.get("Name") or d.get("Name")); return n[:70]

    def _look(self, v):
        """Where a panel was pointed."""
        from .oldproj import area
        p = v.get("MainProjection") if v else None
        if not isinstance(p, Obj): return None
        q = p.get("Projection") or next((x for x in p.get("_args") or [] if isinstance(x, Obj)), None) if p.cls == "ProjectionCoordinateSystem" else p
        try: a = area(q) if isinstance(q, Obj) else None
        except Exception: a = None
        return a if a and a[1] - a[0] > .05 and np.isfinite(a).all() and not (a[3] - a[2] > 340) else None

    def _build(self):
        self._cells_top = []; views = self.views or [None]; ids = [set([v.get("UniqueId")] + [x.get("Name") for x in (v.get("Aliases") or []) if isinstance(x, Obj)]) if v else set() for v in views]
        for i, v in enumerate(views):
            mine = [c for c in self.controls if c.cls != "MapDisplayControl" and (len(views) == 1 or c.get("DefaultView") in ids[i] or c.get("DefaultView") is None and i == 0)]; cell = []; b = self._look(v)
            if not mine: continue
            cell.append("new_map()")
            # surfaces and pictures first, lines and points on top, as the old display stacked them
            for c in sorted(mine, key=lambda c: 1 if any(x in c.cls for x in ("Contour", "Flow", "Station", "Grid", "Drawing", "ThreeD", "Volume", "Transect")) and "Filled" not in c.cls else 0):
                try:
                    x = self._layer(c, v)
                    if c.get("IsVisible") is False and x: x = [*x[:-1], re.sub(r"^(show|contour|wind|isosurface|volume_render)\(", r"layer_off = \1(", x[-1]) + "\nlayer_off.visible = False"]
                    cell += x
                except _Missing as e: t = f"{c.get('DisplayName') or c.cls} was left out: {e}"; self._note(t); cell.append(f"# {t}")
                except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e: t = f"{c.get('DisplayName') or c.cls} was left out: its settings could not be read ({type(e).__name__})"; self._note(t); cell.append(f"# {t}")
            if b: cell.append("look_box({:.2f}, {:.2f}, {:.2f}, {:.2f})".format(*b))
            self._cells.append(((v or {}).get("Name"), cell))

    def steps(self):
        """(comment, code) pairs, in order. Each can fail without stopping the others."""
        out = []; body = "\n".join(x for _, c in self._cells for x in c); body += "\n".join(x for _, x in self._setup)
        helpers = [f for f in ("level", "as_unit", "in_unit", "sweeps") if re.search(rf"\b{f}\(", body)]; head = ["import numpy as np", "from weather import *"]
        if "adde(" in body: head.append("from weather.data import adde")
        if helpers: head.append(f"from weather.bundle import {', '.join(helpers)}")
        out.append(("", "\n".join(head)))
        if self._cells_top: out.append(("Color tables from the bundle", "\n".join(self._cells_top)))
        if self._setup: out += [("Data" if i == 0 else "", f"{n} = {c}") for i, (n, c) in enumerate(self._setup)]
        for n, c in self._cells:
            for i, x in enumerate(c): out.append((n or "" if i == 0 else "", x))
        return out

    def code(self):
        """The bundle as Python."""
        t = [f"# From {self.path.name}" + (f", saved by McIDAS-V {self.version.get('mcidasv.version.major', '')}.{self.version.get('mcidasv.version.minor', '')}" if isinstance(self.version, dict) and self.version.get("mcidasv.version.major") else "")] + [f"# Note: {n}" for n in self.notes]
        for c, x in self.steps(): t += (["", f"# {c}"] if c else []) + [x]
        return "\n".join(t) + "\n"

    def __repr__(self): return f"<Bundle {self.path.name}: {len(self._cells)} panels, {sum(1 for _, c in self._cells for x in c if not x.startswith('#')) - 2 * len(self._cells)} layers, {len(self.notes)} notes>"


# ---------- small helpers the converted code uses
def level(grid, variable, hPa=None):
    """A forecast field at a level as bundles name it. Names that changed over the years are matched to today's."""
    n = match(grid, variable); v = grid.variables[n]; z = None
    if hPa is not None and len(v["levels"]) > 0: z = hPa * 100 if (v.get("levelUnit") or "").lower() == "pa" and hPa <= 1100 else hPa
    return grid.get(n, level=z)


def match(grid, name):
    """The field in a file that an older name meant."""
    V = grid.variables
    if name in V: return name
    w = lambda s: [{"ucomponent": "u", "vcomponent": "v"}.get(x, x) for x in re.sub(r"[-_@ ]+", " ", s.lower().replace("u-component", "ucomponent").replace("v-component", "vcomponent").replace("gridrelative", "")).split()]; a = set(w(name)); best = max(V, key=lambda k: (len(a & set(w(k))) / len(a | set(w(k))), -len(k)), default=None)
    if best and len(a & set(w(best))) / len(a | set(w(best))) >= .5: return best
    raise KeyError(f"No field like {name!r} in this data. It has {', '.join(list(V)[:12])}")


def as_unit(f, unit):
    """Changes a field to the unit the bundle showed, when that is possible."""
    from .session import TABLES
    if not f.unit or f.unit == unit: return f
    try: return f.to(unit)
    except ValueError: return f


def in_unit(value, unit, like):
    """A number from the bundle's unit in the data's own."""
    from .field import convert
    try: return float(convert(value, unit, like.unit)) if unit and like.unit else value
    except ValueError: return value


def sweeps(scans, product, angle):
    """The sweep nearest an angle, from one scan or a list of them."""
    f = lambda s: s.get(product, int(np.abs(np.array(s.tilts(product)) - angle).argmin())); return [f(s) for s in scans] if isinstance(scans, list) else f(scans)


def bundle_to_python(path, data=None, save=None):
    """The Python a bundle becomes. data swaps files: {'source name': 'path'}. save writes it to a file as well."""
    c = Bundle(path, data).code()
    if save: Path(save).expanduser().write_text(c)
    return c


def open_bundle(path, data=None, quiet=False):
    """Opens a McIDAS-V or IDV bundle: one map for every panel. Says what it could not carry over, and goes on without it."""
    b = Bundle(path, data); ns = {}; failed = []; gone = set(); done = 0
    for c, x in b.steps():
        if x.startswith("#"): continue
        used = set(re.findall(r"[A-Za-z_]\w*", x))
        if used & gone:
            m = re.match(r"(\w+) = ", x)
            if m: gone.add(m[1])
            continue
        try: exec(x, ns); done += not re.match(r"(\w+ = |import|from|new_map|look_box|color_table)", x)
        except Exception as e:
            m = re.match(r"(\w+) = ", x); m and not x.startswith("layer_off") and gone.add(m[1]); failed.append(f"{x.split(chr(10))[0][:70]}: {str(e).strip(chr(39))[:220]}")
    if not quiet:
        print(f"Opened {b.path.name}: {done} layers on {len(b._cells)} map{'s' if len(b._cells) != 1 else ''}.")
        for n in b.notes: print(f"  - {n}")
        for f in failed: print(f"  - Did not load: {f}")
        print("  To see or change it as Python: print(bundle_to_python(...))")
    if not done: raise ValueError(f"Nothing in {b.path.name} could be shown" + (f". First problem: {(failed + b.notes)[0]}" if failed or b.notes else ", because it holds no layers"))
    return b
