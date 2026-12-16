"""Project files: maps, layers, data, windows and notebook in one .weather file. Opening one never runs anything in it."""
import base64, datetime as dt, hashlib, json, os, re, zipfile, zlib
from pathlib import Path
import numpy as np
from .engine import RUN
from .field import Field, _Nav

FORMAT = 1
KINDS = {"image", "rgb", "contour", "points", "stations", "wind", "drawing", "wall", "solid", "mist", "paths3d"}
MOST = 8 << 30          # bytes of data one project may unpack to
_HASH = re.compile(r"[0-9a-f]{24}")
_KEEP = ("product", "style", "tilt", "variable", "time")


def _hash(b): return hashlib.blake2b(b, digest_size=12).hexdigest()


def _pack(b):
    """Compressed bytes. Numbers are split into their first, second, third and fourth bytes, which compress far better."""
    if len(b) % 4 == 0 and len(b) > 64: return b"4" + zlib.compress(np.frombuffer(b, "u1").reshape(-1, 4).T.tobytes(), 6)
    return b"1" + zlib.compress(b, 6)


def _unpack(b, size):
    d = zlib.decompressobj(); out = d.decompress(b[1:], size + 1)
    if len(out) != size: raise ValueError("This project file is damaged")
    return np.frombuffer(out, "u1").reshape(4, -1).T.tobytes() if b[:1] == b"4" else out


def _numbers(a): a = np.asarray(a, "<f4"); return np.where(np.isfinite(a), a, np.float32(-1e30)).astype("<f4").tobytes()


def _refs(x):
    """Every piece of data that part of a layer points to."""
    if isinstance(x, str): return {x} if _HASH.fullmatch(x) else set()
    return set().union(*map(_refs, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) and x else set()


def _path(path, must=False):
    p = Path(str(path)).expanduser()
    if p.suffix.lower() != ".weather": p = p.with_name(p.name + ".weather")
    if must and not p.exists(): raise FileNotFoundError(f"There is no project at {p}")
    return p


def save_project(path, notes=None, _page=True):
    """Saves every map, with its data, and the windows and notebook of the open page, in one file that someone else can open.

    Places are kept to within about 5 metres. A radar layer keeps the sweep on show, and a granule the channel on show, not the whole file they came from.
    """
    from .session import BLOBS, S, TABLES, _cat, panels, state
    p = _path(path)
    if not p.parent.is_dir(): raise FileNotFoundError(f"There is no folder {p.parent}")
    page, f = {}, RUN / "page.json"
    if os.environ.get("STUDIO_KERNEL") and f.exists():
        try: page = json.loads(f.read_text())
        except ValueError: pass
    if not _page: page = {"cameras": page.get("cameras")}          # only the maps and where they look
    if not panels and not (page.get("notebook") or {}).get("cells"): raise ValueError("There is nothing to save yet")
    data, sizes, places, tmp = {}, {}, {}, p.with_name(f".{p.name}.{os.getpid()}")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            def put(b):
                h = _hash(b)
                if h not in sizes: sizes[h] = len(b); z.writestr("data/" + h, _pack(b))
                return h
            def place(f):
                k = id(f._nav)
                if k not in places: places[k] = f._nav, [put(_numbers(np.round(np.asarray(a, "f8") * 16384) / 16384)) for a in (f.lat, f.lon)]
                return places[k][1]
            def field(f): return {"values": put(_numbers(f.values)), "shape": list(f.shape), "place": place(f), "name": f.name, "unit": f.unit, "time": f.time, "scan": f.scan, "meta": {k: f.meta[k] for k in _KEEP if isinstance(f.meta.get(k), (str, int, float))}}
            maps = []
            for q in panels:
                ls = []
                for l in q.layers:
                    for h in _refs(l._s["frames"]): put((BLOBS / h).read_bytes())
                    ls.append({"spec": {k: v for k, v in l._s.items() if k != "channel"}, "fields": [field(f) for f in l.fields] if l.fields else None})
                maps.append({"id": q.id, "layers": ls, "view": q.view, "stretch": q.stretch, "camera": (page.get("cameras") or {}).get(q.id)})
            mine = {t["name"]: t["rgb"] for t in TABLES.values() if t.get("cat") == "Yours"}
            z.writestr("project.json", json.dumps({"format": FORMAT, "made": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "notes": notes, "active": S["active"].id if S["active"] else None, "maps": maps, "tables": mine, "data": sizes, "page": {k: page.get(k) for k in ("notebook", "layout", "options", "step")}}, default=str), zipfile.ZIP_DEFLATED)
        tmp.replace(p)
    finally: tmp.unlink(missing_ok=True)
    return str(p.resolve())


def _clean(x, depth=0):
    """Plain values only, with text that cannot break out of where it is shown or quoted."""
    if depth > 12: raise ValueError("This project file is damaged")
    if x is None or isinstance(x, (bool, int)): return x
    if isinstance(x, float): return x if np.isfinite(x) else None
    if isinstance(x, str): return re.sub(r"[\x00-\x1f\x7f  ]", " ", x)[:4000]
    if isinstance(x, list): return [_clean(v, depth + 1) for v in x]
    if isinstance(x, dict): return {str(k): _clean(v, depth + 1) for k, v in x.items() if re.fullmatch(r"\w{1,40}", str(k))}
    raise ValueError("This project file is damaged")


def _spec(s):
    s = _clean(s)
    if s.get("kind") not in KINDS or not isinstance(s.get("frames"), list) or not s["frames"] or not all(isinstance(f, dict) for f in s["frames"]): raise ValueError("This project has a layer of a kind this version does not know. Update Weather Studio and try again")
    c = s.get("color")
    if c is not None and not re.fullmatch(r"#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,30}", str(c)): s["color"] = "#ffd23f"
    for r in (s.get("rgb"),):
        if r is not None and len(base64.b64decode(r, validate=True)) != 768: raise ValueError("This project file is damaged")
    s["name"] = str(s.get("name") or "Layer"); s["opacity"] = float(min(1, max(0, s.get("opacity", 1)))); s["visible"] = bool(s.get("visible", True)); s.pop("id", None); return s


def _rename(x, names):
    if isinstance(x, str): return names.get(x, x)
    if isinstance(x, list): return [_rename(v, names) for v in x]
    return {names.get(k, k): _rename(v, names) for k, v in x.items()} if isinstance(x, dict) else x


def open_project(path, notebook=False, add=False):
    """Opens a project file. It takes the place of the maps on screen, unless add is True. No code in it is run.

    notebook=True also opens the notebook saved in it, in place of the current one.
    """
    from .session import BLOBS, GRANULES, S, TABLES, Layer, Panel, _publish, panels
    p = _path(path, True)
    try: z = zipfile.ZipFile(p)
    except zipfile.BadZipFile: raise ValueError(f"{p.name} is not a Weather Studio project") from None
    with z:
        try: i = z.getinfo("project.json")
        except KeyError: raise ValueError(f"{p.name} is not a Weather Studio project") from None
        if i.file_size > 500 << 20: raise ValueError("This project file is damaged")
        d = json.loads(z.read(i))
        if not isinstance(d, dict) or not isinstance(d.get("format"), int): raise ValueError(f"{p.name} is not a Weather Studio project")
        if d["format"] > FORMAT: raise ValueError("This project was saved by a newer Weather Studio. Update yours to open it")
        sizes = d.get("data") or {}
        if sum(sizes.values()) > MOST: raise ValueError("This project is too large to open")
        BLOBS.mkdir(parents=True, exist_ok=True); cache = {}
        def get(h):
            if h not in cache:
                if not _HASH.fullmatch(str(h)) or h not in sizes: raise ValueError("This project file is damaged")
                b = _unpack(z.read("data/" + h), int(sizes[h]))
                if _hash(b) != h: raise ValueError("This project file is damaged")
                cache[h] = b
            return cache[h]
        def numbers(h, shape): a = np.frombuffer(get(h), "<f4").reshape(shape); return np.where(a < -1e29, np.nan, a)
        navs = {}
        def field(f):
            shape = tuple(int(n) for n in f["shape"]); k = tuple(f["place"])
            if (k, shape) not in navs: navs[k, shape] = _Nav(numbers(k[0], shape), numbers(k[1], shape))
            c = _clean({x: f.get(x) for x in ("name", "unit", "time", "scan", "meta")}); return Field(numbers(f["values"], shape), name=c["name"], unit=c["unit"], time=c["time"], scan=c["scan"], meta={a: b for a, b in (c["meta"] or {}).items() if a in _KEEP}, nav=navs[k, shape])
        made, names = [], {}
        try:
            for m in d["maps"]:
                q = Panel(); names["map:" + str(m["id"])] = "map:" + q.id; names[str(m["id"])] = q.id; c = m.get("camera") or m.get("view")
                q.view = {**{k: float(v) for k, v in c.items() if k in ("lat", "lon", "zoom", "tilt", "turn")}, **({"box": [float(v) for v in c["box"]]} if c.get("box") else {}), "n": 1} if c else None
                q.stretch = float(m["stretch"]) if m.get("stretch") else None
                for l in m["layers"]:
                    s = _spec(l["spec"])
                    for h in _refs(s["frames"]):
                        b = get(h); t = BLOBS / h
                        if not t.exists(): w = t.with_suffix(f".{os.getpid()}"); w.write_bytes(b); w.rename(t)
                    q.layers.append(Layer(q, s, [field(f) for f in l["fields"]] if l.get("fields") else None))
                made.append(q)
        except (KeyError, TypeError, AttributeError, zlib.error, zipfile.BadZipFile) as e: raise ValueError("This project file is damaged") from e
    for n, r in (d.get("tables") or {}).items():
        if n not in TABLES and len(base64.b64decode(r, validate=True)) == 768: n = _clean(n); TABLES[n] = {"name": n, "cat": "Yours", "rgb": r}
    if not add: panels.clear()
    panels.extend(made); S["active"] = next((q for q in made if q.id == names.get(str(d.get("active")))), made[-1] if made else S["active"])
    g = d.get("page") or {}; nb = g.get("notebook"); o = g.get("options") or {}
    if os.environ.get("STUDIO_KERNEL"):
        RUN.mkdir(parents=True, exist_ok=True); (RUN / "opened.json").write_text(json.dumps({"layout": None if add else _rename(g.get("layout"), names), "notebook": nb if notebook else None, "name": p.stem}))
        S["project"] = {"n": os.urandom(6).hex(), "name": p.stem, "notebook": bool(nb and nb.get("cells")), "took": bool(notebook), "step": int(g.get("step") or 0), "options": {} if add else {k: bool(o[k]) for k in ("globe", "lines", "smooth", "linked") if k in o}}
    _publish()
    if d.get("notes"): print(_clean(d["notes"]))
    if nb and nb.get("cells") and not notebook: print("This project also has a notebook. open_project(path, notebook=True) opens it as well.")
