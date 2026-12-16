"""Weather radar: NEXRAD Level II volumes, live or from the archive, as Fields and vertical slices."""
import bz2, datetime as dt, gzip, io, json, logging, re, secrets, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .engine import ROOT, RUN
from .field import Field, _Nav

BUCKET = "https://unidata-nexrad-level2.s3.amazonaws.com/"
SITES = {s["id"]: s for s in json.loads((ROOT / "studio" / "data" / "radars.json").read_text())}
# name: (code in the file, title, unit, color table, range, hide values below)
PRODUCTS = {"reflectivity": ("REF", "Reflectivity", "dBZ", "Base Reflectivity", (-32, 94.5), 5), "velocity": ("VEL", "Radial velocity", "m/s", "RdYlGn_r", (-35, 35), None), "width": ("SW", "Spectrum width", "m/s", "viridis", (0, 12), None),
            "zdr": ("ZDR", "Differential reflectivity", "dB", "turbo", (-2, 6), None), "correlation": ("RHO", "Correlation coefficient", None, "turbo", (0.5, 1.05), None), "phase": ("PHI", "Differential phase", "deg", "viridis", (0, 180), None), "unfolded": ("VEL", "Unfolded velocity", "m/s", "RdYlGn_r", (-60, 60), None)}
EARTH = 6371.0 * 4 / 3          # km. Standard refraction bends the beam as if the earth were a third larger
BEAM = 0.95                     # degrees, the width of a NEXRAD beam


def beam(r, elevation, alt=0.0):
    """(distance along the ground, height above sea level) in km, at range r km along a beam."""
    e, a = np.radians(elevation), EARTH + alt
    h = np.sqrt(r ** 2 + a ** 2 + 2 * r * a * np.sin(e))
    return EARTH * np.arcsin(r * np.cos(e) / h), h - EARTH


class _Sweep:
    def __init__(self, el, time, az, width, first, step, data):
        self.el, self.time, self.first, self.step, self.data = el, time, first, step, data
        o = np.argsort(az, kind="stable"); az, rows = az[o], o
        # rays the radar skipped become empty ones, so their neighbours are not stretched across the gap
        a, r = [], []
        for i, x in enumerate(az):
            a.append(x); r.append(rows[i])
            gap = (az[i + 1] if i + 1 < len(az) else az[0] + 360) - x
            if gap > 2.2 * width:
                n = int(round(gap / width)) - 1
                a += list(x + gap * np.arange(1, n + 1) / (n + 1)); r += [-1] * n
        self.az, self.rows, self.width = np.array(a + [a[0] + 360]), np.array(r + [r[0]]), width

    @property
    def values(self): return np.where((self.rows >= 0)[:, None], self.data[self.rows], np.nan)

    def at(self, az, r):
        """Values at azimuths (degrees) and ranges (km), from the nearest gate."""
        a = (np.asarray(az, float) - self.az[0]) % 360 + self.az[0]
        i = np.clip(np.searchsorted(self.az, a), 1, len(self.az) - 1); i -= (a - self.az[i - 1]) < (self.az[i] - a)
        j = np.round((np.asarray(r, float) - self.first) / self.step); ok = (j >= 0) & (j < self.data.shape[1]) & (self.rows[i] >= 0)
        return np.where(ok, self.data[self.rows[i], np.where(ok, j, 0).astype(int)], np.nan)


class RadarVolume:
    """One full scan of a radar: several tilts, each with several products.

    ``volume['reflectivity']`` is the lowest tilt. ``volume.get('velocity', tilt=2)`` picks another.
    """
    def __init__(self, data, name=""):
        from metpy.io import Level2File
        logging.getLogger("metpy.io.nexrad").setLevel(logging.ERROR)      # it warns about every message type it skips
        if data[:2] == b"\x1f\x8b": data = gzip.decompress(data)
        if data[:3] == b"BZh": data = bz2.decompress(data)
        f = Level2File(io.BytesIO(data)); sweeps = [s for s in f.sweeps if s and len(s) > 2]
        if not sweeps: raise ValueError("This radar file has no complete sweeps")
        sid = getattr(f, "stid", b""); sid = (sid.decode("ascii", "ignore") if isinstance(sid, bytes) else str(sid)).strip("\0 ")
        self.site = sid if len(sid) == 4 else (re.match(r"[A-Z]{4}", name) or [""])[0]
        self.time = f.dt.strftime("%Y-%m-%dT%H:%M:%SZ"); vol = next((x for x in sweeps[0][0] if hasattr(x, "lat")), None); s = SITES.get(self.site)
        if vol is not None: self.lat, self.lon, self.alt = float(vol.lat), float(vol.lon), (vol.site_amsl + vol.feedhorn_agl) / 1000
        elif s: self.lat, self.lon, self.alt = s["lat"], s["lon"], s["alt"] / 1000
        else: raise ValueError(f"The location of radar {self.site or 'unknown'} is not in the file or the station list")
        self._sweeps, self._made, self._navs = sweeps, {}, {}
        self.products = [k for k, v in PRODUCTS.items() if any(self._moment(x[0], v[0]) is not None and len(x) > 2 and (k != "unfolded" or self._limit(x[0])) for x in sweeps)]
        if not self.products: raise ValueError("No radar products were found in this file")

    @staticmethod
    def _moment(ray, code):
        m = next((x for x in ray if isinstance(x, dict)), {}); return m.get(code.encode(), m.get(code))      # files before 2008 decode with plain text names

    @staticmethod
    def _limit(ray):
        """The fastest speed (m/s) this ray could measure without folding, or None when the file does not say."""
        v = next((float(x.nyq_vel) for x in ray if hasattr(x, "nyq_vel")), 0.0); return v if 4 < v < 100 else None

    def _cuts(self, k):
        """The sweeps of a product, lowest first. Decoded the first time they are needed."""
        if k in self._made: return self._made[k]
        if k == "unfolded":
            self._made[k] = [_Sweep(c.el, c.time, c.raw_az, c.width, c.first, c.step, unfold(c.data, c.limit, c.width * len(c.data) > 300)) for c in self._cuts("velocity") if c.limit is not None]; return self._made[k]
        cuts = []
        for sw in self._sweeps:
            rays = [(r[0], m, self._limit(r)) for r in sw for m in [self._moment(r, PRODUCTS[k][0])] if m is not None]
            if len(rays) < 3: continue
            az = np.array([r.az_angle for r, *_ in rays], float) % 360; turn = np.abs((np.diff(az) + 180) % 360 - 180)
            width = 0.5 if np.median(turn) < 0.75 else 1.0; keep = np.r_[0, np.cumsum(turn)] < 360 - 0.3 * width     # older scans run past a full turn
            rays = [r for r, ok in zip(rays, keep) if ok]; h = rays[0][1][0]; n = max(len(v) for _, (_, v), _ in rays); d = np.full((len(rays), n), np.nan, "f4")
            for i, (_, (_, v), _) in enumerate(rays): d[i, :len(v)] = np.ma.filled(np.ma.asarray(v, "f4"), np.nan)
            first, step = float(h.first_gate), float(h.gate_width); skip = max(0, int(np.ceil(-first / step)))                  # gates behind the antenna
            cuts.append(_Sweep(float(np.median([r.el_angle for r, *_ in rays])), self.time, az[keep], width, first + skip * step, step, d[:, skip:]))
            l = [x for *_, x in rays]; cuts[-1].raw_az = az[keep]; cuts[-1].limit = np.array([x or np.median([y for y in l if y]) for x in l], float) if any(l) else None
        cuts.sort(key=lambda c: c.el); out = []
        for c in cuts:                                                          # low tilts are scanned twice, once for reach and once for wind: keep the one that reaches further
            if out and c.el - out[-1].el < 0.2:
                if c.data.shape[1] * c.step > out[-1].data.shape[1] * out[-1].step: out[-1] = c
            else: out.append(c)
        self._made[k] = out; return out

    @property
    def place(self): return SITES.get(self.site, {}).get("name") or self.site
    def keys(self): return self.products

    def _product(self, p):
        p = {v[0].lower(): k for k, v in PRODUCTS.items()}.get(str(p).lower(), str(p).lower())
        if p not in PRODUCTS: raise KeyError(f"No radar product called {p!r}. Products: {', '.join(PRODUCTS)}")
        if p not in self.products: raise KeyError(f"This scan has no {p}. It has: {', '.join(self.products)}")
        return p

    def tilts(self, product="reflectivity"):
        """The angles above the horizon that were scanned, in degrees."""
        return [round(c.el, 1) for c in self._cuts(self._product(product))]

    def _place(self, az, s):
        """Latitude and longitude at azimuths and ground distances (km) from the radar."""
        from pyproj import Proj
        a = np.radians(az); lo, la = Proj(proj="aeqd", lat_0=self.lat, lon_0=self.lon, ellps="WGS84")(s * 1000 * np.sin(a), s * 1000 * np.cos(a), inverse=True)
        return np.asarray(la, "f4"), np.asarray(lo, "f4")

    def get(self, product="reflectivity", tilt=0):
        """One sweep as a Field. tilt counts up from 0, the lowest."""
        p = self._product(product); cuts = self._cuts(p)
        if not 0 <= tilt < len(cuts): raise IndexError(f"tilt runs from 0 to {len(cuts) - 1}")
        c = cuts[tilt]; key = (p, tilt)
        if key not in self._navs:
            def nav(c=c): return self._place(c.az[:, None], beam(c.first + c.step * np.arange(c.data.shape[1]), c.el, self.alt)[0][None])
            self._navs[key] = _Nav(load=nav)
        return Field(c.values, name=f"{self.site} {PRODUCTS[p][1].lower()} {c.el:.1f}°", unit=PRODUCTS[p][2], time=self.time, nav=self._navs[key], meta={"radar": self, "product": p, "tilt": tilt})
    def __getitem__(self, product): return self.get(product)

    def _polar(self, lat, lon):
        from pyproj import Proj
        x, y = Proj(proj="aeqd", lat_0=self.lat, lon_0=self.lon, ellps="WGS84")(lon, lat)
        return np.degrees(np.arctan2(x, y)) % 360, np.hypot(x, y) / 1000

    def _columns(self, p, az, s):
        """For each tilt: the value and beam height above each ground point."""
        V, H = [], []
        for c in self._cuts(p):
            phi = np.asarray(s) / EARTH; e = np.radians(c.el)                           # beam range from ground distance, exact for this geometry
            r = (EARTH + self.alt) * np.sin(phi) / np.cos(e + phi)
            V.append(c.at(az, r)); H.append(beam(r, c.el, self.alt)[1])
        return np.array(V), np.array(H)

    def _grid(self, size, step):
        x = np.arange(-size, size + step / 2, step); X, Y = np.meshgrid(x, x[::-1])
        az, s = np.degrees(np.arctan2(X, Y)) % 360, np.hypot(X, Y); return az, s, _Nav(load=lambda: self._place(az, s))

    def composite(self, product="reflectivity", size=300, step=1.0):
        """The strongest value at any height, on a square map grid (km)."""
        p = self._product(product); az, s, nav = self._grid(size, step); V, _ = self._columns(p, az.ravel(), s.ravel())
        v = np.where(np.isnan(V).all(0), np.nan, np.max(np.where(np.isnan(V), -np.inf, V), 0)).reshape(s.shape); v[s > size] = np.nan
        return Field(v, name=f"{self.site} composite {PRODUCTS[p][1].lower()}", unit=PRODUCTS[p][2], time=self.time, nav=nav, meta={"style": p})

    def cappi(self, height, product="reflectivity", size=200, step=1.0):
        """Values at one height above sea level (km), blended between tilts. Places no beam reaches stay empty."""
        p = self._product(product); az, s, nav = self._grid(size, step); V, H = self._columns(p, az.ravel(), s.ravel())
        v = _between(V, H, s.ravel(), np.array([float(height)]))[0].reshape(s.shape); v[s > size] = np.nan
        return Field(v, name=f"{self.site} {PRODUCTS[p][1].lower()} at {height:g} km", unit=PRODUCTS[p][2], time=self.time, nav=nav, meta={"style": p})

    def volume(self, product="reflectivity", size=120, step=1.0, top=18.0):
        """The scan on an even 3-D grid, for isosurface() and volume_render(). size, step and top are in km."""
        from .solid import radar_volume
        return radar_volume(self, product, size, step, top)

    def curtain(self, start, end, product="reflectivity", top=18.0):
        """A slice between two (lat, lon) points, for show_curtain() and plot_curtain()."""
        from .curtain import radar_curtain
        return radar_curtain(self, start, end, product, top)

    def slice(self, start, end, product="reflectivity", top=18.0, n=420, levels=150):
        """A vertical slice between two (lat, lon) points: distance (km), height (km above sea level), values."""
        from pyproj import Geod
        p = self._product(product); g = Geod(ellps="WGS84"); a, _, d = g.inv(start[1], start[0], end[1], end[0])
        if d < 1000: raise ValueError("The two points need to be at least 1 km apart")
        lon, lat, _ = g.fwd(np.full(n, start[1]), np.full(n, start[0]), np.full(n, a), np.linspace(0, d, n)); az, s = self._polar(lat, lon)
        z = np.linspace(0, top, levels); V, H = self._columns(p, az, s); return np.linspace(0, d / 1000, n), z, _between(V, H, s, z)

    def __repr__(self): return f"<RadarVolume {self.site} {self.place}, {self.time}, {len(self._cuts(self.products[0]))} tilts, {', '.join(self.products)}>"


def unfold(v, limit, around=True):
    """Radial velocity with the folds taken out.

    A radar cannot tell speeds apart that differ by twice its limit, so fast wind away shows as wind toward. Here the sweep is cut
    into patches of similar speed, and patches that touch are shifted by whole folds until their shared edges agree, longest edge first.
    v has one row per ray; limit is in m/s, one number or one per ray. around joins the last ray to the first.
    """
    from scipy.ndimage import label
    ok = np.isfinite(v); lim = np.broadcast_to(np.asarray(limit, float).reshape(-1, 1) if np.ndim(limit) else float(limit), v.shape); two = 2 * lim
    if not ok.any(): return v
    n, ids = 0, np.zeros(v.shape, np.int64); bins = np.clip(((np.where(ok, v, 0) + lim) / two * 3).astype(int), 0, 2)
    for b in range(3): q, m = label(ok & (bins == b)); ids[q > 0] = q[q > 0] + n; n += m
    # every pair of neighbours that belong to different patches, with how many folds lie between them. Small gaps along a ray are stepped over
    A, B, F = [], [], []
    def pairs(i, j):
        a, b = ids[i], ids[j]; m = (a > 0) & (b > 0) & (a != b); d = (v[j][m] - v[i][m]) / two[i][m]; A.append(a[m]); B.append(b[m]); F.append(d)
    pairs(np.s_[:, :-1], np.s_[:, 1:]); pairs(np.s_[:-1], np.s_[1:])
    if around: pairs(np.s_[-1:], np.s_[:1])
    for g in (2, 3, 5, 8): empty = ~np.any([ok[:, k:k - g or None] for k in range(1, g)], 0); m = ok[:, :-g] & ok[:, g:] & empty; r, c = np.where(m); pairs((r, c), (r, c + g))
    for g in (2, 3): empty = ~np.any([ok[k:k - g or None] for k in range(1, g)], 0); m = ok[:-g] & ok[g:] & empty; r, c = np.where(m); pairs((r, c), (r + g, c))
    a, b, f = np.concatenate(A), np.concatenate(B), np.concatenate(F); fold = np.zeros(n + 1, np.int64); size = np.bincount(ids.ravel(), minlength=n + 1); size[0] = 0
    if len(a):
        import heapq
        back = a > b; a, b, f = np.where(back, b, a), np.where(back, a, b), np.where(back, -f, f); key = a * (n + 1) + b; u, inv = np.unique(key, return_inverse=True); cnt, tot = np.bincount(inv), np.bincount(inv, f)
        # links[p][q] = [pairs of neighbours, total of (q - p) in folds]
        links = [dict() for _ in range(n + 1)]
        for k, c, t in zip(u.tolist(), cnt.tolist(), tot.tolist()): p, q = divmod(k, n + 1); links[p][q] = [c, t]; links[q][p] = [c, -t]
        heap = [(-c, p, q) for p in range(1, n + 1) for q, (c, _) in links[p].items() if p < q]; heapq.heapify(heap); member = [[i] for i in range(n + 1)]; alive = np.ones(n + 1, bool); weight = size.copy()
        while heap:
            c, p, q = heapq.heappop(heap)
            if not (alive[p] and alive[q]) or q not in links[p] or links[p][q][0] != -c: continue
            if weight[p] < weight[q]: p, q = q, p
            w, t = links[p].pop(q); links[q].pop(p); k = -int(np.round(t / w))                       # q moves k folds to meet p
            if k: fold[member[q]] += k
            for r, (w2, t2) in links[q].items():
                # what q held with r, seen from p: r - q' = (r - q) - k
                links[r].pop(q); e = links[p].get(r); w1, t1 = e if e else (0, 0.0); w3, t3 = w1 + w2, t1 + t2 - k * w2; links[p][r] = [w3, t3]; links[r][p] = [w3, -t3]; heapq.heappush(heap, (-w3, min(p, r), max(p, r)))
            member[p] += member[q]; weight[p] += weight[q]; alive[q] = False; links[q] = {}
        # each separate group as a whole sits where its folds are fewest
        for p in range(1, n + 1):
            if alive[p]: m = np.array(member[p]); fold[m] -= int(np.round(np.average(fold[m], weights=size[m])))
    out = v + fold[ids] * two; wild = (size[ids] <= 6) & (np.abs(out) > 75) & (np.abs(fold[ids]) > 1)      # a speck of noise says nothing about such winds
    return np.where(ok, np.where(wild, v, out), np.nan).astype("f4")


def _between(V, H, s, z):
    """Values at heights z from beams at heights H. Blends neighbouring tilts, and reaches half a beam past the lowest and highest."""
    out = np.full((len(z), V.shape[1]), np.nan, "f4"); half = np.asarray(s) * np.radians(BEAM / 2); z = z[:, None]
    for i in range(len(V)):
        if i in (0, len(V) - 1):
            near = np.abs(z - H[i]) <= half; out = np.where(near & np.isnan(out), V[i], out)
        if i + 1 < len(V):
            with np.errstate(all="ignore"): t = (z - H[i]) / (H[i + 1] - H[i])
            a, b = np.broadcast_to(V[i], t.shape), np.broadcast_to(V[i + 1], t.shape)
            with np.errstate(all="ignore"): mix = a * (1 - t) + b * t
            mix = np.where(np.isnan(mix), np.where(t < 0.5, a, b), mix)                  # next to an echo's edge, use the closer beam
            out = np.where((t >= 0) & (t <= 1), mix, out)
    return out


# ---------- finding and fetching scans
def _when(t):
    if isinstance(t, str): t = dt.datetime.fromisoformat(t.strip().replace("Z", "+00:00"))
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)


def _list(site, day):
    out, more = [], ""
    while True:
        u = f"{BUCKET}?list-type=2&prefix={day:%Y/%m/%d}/{site}/{more}"
        x = urllib.request.urlopen(u, timeout=30).read().decode()
        for k in re.findall(r"<Key>([^<]+)</Key>", x):
            m = re.search(r"[A-Z0-9]{4}(\d{8}_\d{6})(?:_V\d\d)?(?:\.gz)?$", k)               # leaves out the _MDM maintenance files
            if m: out.append((dt.datetime.strptime(m[1], "%Y%m%d_%H%M%S").replace(tzinfo=dt.timezone.utc), k))
        m = re.search(r"<NextContinuationToken>([^<]+)<", x)
        if not m: return out
        more = "&continuation-token=" + urllib.parse.quote(m[1], safe="")


def scans(site, time=None, frames=1):
    """Names of the latest scans at or before a time (UTC), oldest first."""
    site = site.upper().strip(); site = "K" + site if len(site) == 3 else site
    if not re.fullmatch(r"[A-Z0-9]{4}", site): raise ValueError("A radar is named by four letters, such as KTLX")
    t = _when(time) if time is not None else dt.datetime.now(dt.timezone.utc); found = []
    for back in range(3):
        found = sorted(x for x in _list(site, t - dt.timedelta(days=back)) if x[0] <= t) + found
        if len(found) >= frames: break
    if not found: raise ValueError(f"No scans from {site} in the two days before {t:%Y-%m-%d %H:%M} UTC." + ("" if site in SITES else " That is not a radar I know. See weather.nexrad.SITES."))
    return [k for _, k in found[-frames:]]


def _fetch(key):
    d = RUN / "radar"; d.mkdir(parents=True, exist_ok=True); p = d / Path(key).name
    if not p.exists():
        b = urllib.request.urlopen(BUCKET + key, timeout=120).read(); tmp = p.with_suffix(f".{secrets.token_hex(4)}"); tmp.write_bytes(b); tmp.rename(p)
        for old in sorted(d.glob("*_*"), key=lambda q: q.stat().st_mtime)[:-60]: old.unlink(missing_ok=True)
    return p


def radar(site, time=None, frames=1):
    """The latest scan of a NEXRAD radar, or the last one before a time such as '2013-05-20 20:17' (UTC).

    With frames > 1 you get a list, oldest first. show() takes either.
    """
    if not 1 <= int(frames) <= 48: raise ValueError("frames can be 1 to 48")
    keys = scans(site, time, int(frames))
    with ThreadPoolExecutor(6) as ex: files = list(ex.map(_fetch, keys))
    vs = [RadarVolume(p.read_bytes(), p.name) for p in files]
    return vs if frames > 1 else vs[0]


def is_level2(path):
    with Path(path).open("rb") as f: b = f.read(64)
    if b[:2] == b"\x1f\x8b":
        try:
            with gzip.open(path) as f: b = f.read(16)
        except OSError: return False
    return b[:4] == b"AR2V" or b[:8] == b"ARCHIVE2"
