"""Three-dimensional pictures without a browser or a graphics card. The ground is drawn flat, which suits areas up to about a continent."""
import base64
import numpy as np

DEEP = {"solid", "mist", "paths3d", "wall"}
_LIGHT = [np.array(v, float) / np.linalg.norm(v) for v in ((-.45, .35, .82), (.7, -.5, .35), (-.35, .2, .91))]


def natural(b):
    """The same height exaggeration the page picks, for a west, east, south, north, bottom, top (km) box."""
    w = min((b[1] - b[0]) * 111 * np.cos(np.radians((b[2] + b[3]) / 2)), (b[3] - b[2]) * 111); return float(np.clip(float(f"{1.35 * np.sqrt(max(w, 1) / max(1, b[5])):.2g}"), 1, 40))


class Camera:
    """Looks at an area from the side. tilt is degrees from straight down, turn the compass direction at the top of the picture."""
    def __init__(self, area, top, width, height, tilt=55, turn=-18, ex=1.0):
        s, n, w, e = area; self.area, self.W, self.H, self.ex = area, width, height, ex; self.lat0, self.lon0 = (s + n) / 2, (w + e) / 2; self.kx = 111.195 * max(.05, np.cos(np.radians(self.lat0))); t, b = np.radians(min(84.0, max(0.0, tilt))), np.radians(turn); right, ahead = np.array([np.cos(b), -np.sin(b), 0]), np.array([np.sin(b), np.cos(b), 0]); z = np.array([0, 0, 1.0])
        self.right, self.up, self.back = right, ahead * np.cos(t) + z * np.sin(t), -ahead * np.sin(t) + z * np.cos(t); c = np.array([(x, y, h) for x in (w, e) for y in (s, n) for h in (0, top)], float); q = self.flat(c[:, 0], c[:, 1], c[:, 2]); self.D = 2.6 * np.linalg.norm(q, axis=1).max() + 1e-6; self.f = 1.0; self.ox = self.oy = 0.0
        u, v, _ = self._see(q); m = .06; self.f = float(min(width * (1 - 2 * m) / max(1e-9, np.ptp(u)), height * (1 - 2 * m) / max(1e-9, np.ptp(v)))); self.ox, self.oy = width / 2 - self.f * (u.min() + u.max()) / 2, height / 2 - self.f * (v.min() + v.max()) / 2

    def flat(self, lon, lat, km): lon = self.lon0 + (np.asarray(lon, float) - self.lon0 + 180) % 360 - 180; return np.stack(np.broadcast_arrays((lon - self.lon0) * self.kx, (np.asarray(lat, float) - self.lat0) * 111.195, np.asarray(km, float) * self.ex), -1)
    def _see(self, q): d = self.D - q @ self.back; return q @ self.right / d, -(q @ self.up) / d, d
    def see(self, lon, lat, km): u, v, d = self._see(self.flat(lon, lat, km)); return self.ox + self.f * u, self.oy + self.f * v, d
    def rays(self, k=1):
        """Where every pixel looks: directions, scaled so that distance is measured the way depth is."""
        x, y = (np.arange(self.W // k) + .5) * k, (np.arange(self.H // k) + .5) * k; u, v = np.meshgrid((x - self.ox) / self.f, (y - self.oy) / self.f); return self.back * self.D, u[..., None] * self.right - v[..., None] * self.up - self.back


def _ground(cam, pic, back):
    """The flat map laid on the ground."""
    from scipy.ndimage import map_coordinates
    o, r = cam.rays(); out = np.empty((cam.H, cam.W, 3), "f4"); out[:] = back
    with np.errstate(all="ignore"): t = -o[2] / r[..., 2]
    x, y = o[0] + t * r[..., 0], o[1] + t * r[..., 1]; s, n, w, e = cam.area; X, Y = (cam.lon0 + x / cam.kx - w) / (e - w), (n - cam.lat0 - y / 111.195) / (n - s); ok = (t > 0) & (X >= 0) & (X <= 1) & (Y >= 0) & (Y <= 1); h, wd = pic.shape[:2]; c = [Y[ok] * h - .5, X[ok] * wd - .5]
    for i in range(3): out[..., i][ok] = map_coordinates(pic[..., i], c, order=1, mode="nearest")
    return out, np.where(ok, t, np.inf).astype("f4")


def _closest(W, H, x, y, d):
    """For points that land on the picture: which is nearest in each pixel."""
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64); ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (d > 0); k = np.where(ok)[0]; p = iy[k] * W + ix[k]; o = np.lexsort((d[k], p)); p, k = p[o], k[o]; first = np.r_[True, p[1:] != p[:-1]] if len(p) else np.zeros(0, bool); return p[first], k[first]


def _lut(s): return np.frombuffer(base64.b64decode(s["rgb"]), "u1").reshape(256, 3) / 255


def _paint(s, v):
    if s.get("color") or not s.get("rgb"):
        from matplotlib.colors import to_rgb
        return np.broadcast_to(np.array(to_rgb(s.get("color") or "#6fb7ff")), (len(v), 3))
    lo, hi = s["range"]; return _lut(s)[(np.clip(np.nan_to_num((v - lo) / (hi - lo)), 0, 1) * 255).astype(int)]


def _fill(cam, p, tri):
    """Points that cover every triangle, about one per pixel: (which triangle, weights of its corners)."""
    x, y, d = cam.see(p[:, 0], p[:, 1], p[:, 2] / 1000); a, b, c = (np.stack([x[tri[:, i]], y[tri[:, i]]], 1) for i in range(3)); ok = (np.maximum(np.maximum(a, b), c) >= 0).all(1) & (np.minimum(np.minimum(a, b), c) <= [cam.W, cam.H]).all(1); long = np.maximum(np.maximum(np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1)), np.linalg.norm(c - a, axis=1)); n = np.clip(np.ceil(long * 1.25), 1, 400).astype(int); n = np.where(ok, n, 0); which, weight = [], []
    for k in np.unique(n[n > 0]):
        t = np.where(n == k)[0]; i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1)); m = i + j <= k; w = np.stack([i[m], j[m], k - i[m] - j[m]], 1) / k if k > 1 else np.array([[1, 1, 1]]) / 3
        which.append(np.repeat(t, len(w))); weight.append(np.tile(w, (len(t), 1)))
    if not which: return None
    return np.concatenate(which), np.concatenate(weight).astype("f4"), ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] > 0), (x, y, d)


def _surface(cam, img, depth, s, fr, read):
    p = np.frombuffer(read(fr["points"]), "<f4").reshape(-1, 7); tri = np.frombuffer(read(fr["faces"]), "<u4").reshape(-1, 3).astype(np.int64)
    if not len(tri): return
    g = _fill(cam, p, tri)
    if g is None: return
    which, w, front, (x, y, d) = g; mix = lambda v, i: (v[tri[which[i]]] * (w[i, :, None] if v.ndim > 1 else w[i])).sum(1); X, Y, Z = (np.concatenate([(v[tri[which[i:i + 4_000_000]]] * w[i:i + 4_000_000]).sum(1) for i in range(0, len(which), 4_000_000)]) for v in (x, y, d)); a = s["opacity"]
    for side in ([None] if a > .99 else [True, False]):            # see-through: the far side, then the near side
        sub = np.arange(len(which)) if side is None else np.where(front[which] == side)[0]; px, k = _closest(cam.W, cam.H, X[sub], Y[sub], Z[sub]); k = sub[k]; see = Z[k] <= depth.ravel()[px] * 1.0005; px, k = px[see], k[see]
        n = mix(p[:, 3:6], k) / [1, 1, cam.ex]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); c = _paint(s, mix(p[:, 6], k)); q = n @ _LIGHT[0] * .5 + .5; e = np.maximum(0, n @ _LIGHT[1]); col = c * (.28 + .82 * q ** 2 + .16 * e)[:, None] + (.18 * np.maximum(0, n @ _LIGHT[2]) ** 24)[:, None]
        im = img.reshape(-1, 3); im[px] = im[px] * (1 - a) + np.clip(col, 0, 1) * a
        if a > .99: depth.ravel()[px] = Z[k]


def _wall(cam, img, depth, s, fr, read):
    """A curtain: values standing along a path."""
    q = np.frombuffer(read(fr["points"]), "<f4").reshape(-1, 2); v = np.frombuffer(read(fr["values"]), "<f4").reshape(fr["ny"], fr["nx"]); n = len(q); p = np.zeros((2 * n, 3)); p[:n, :2] = p[n:, :2] = q; p[:n, 2], p[n:, 2] = fr["bottom"] * 1000, fr["top"] * 1000; i = np.arange(n - 1); g = _fill(cam, p, np.concatenate([np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]))
    if g is None: return
    tri = np.concatenate([np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]); which, w, _, (x, y, d) = g; mix = lambda a: (a[tri[which]] * w).sum(1); col, row = mix(np.tile(np.arange(n), 2).astype(float)), mix(np.r_[np.zeros(n), np.ones(n)]); c = v[np.clip(np.round(col).astype(int), 0, n - 1), np.clip((row * fr["nx"]).astype(int), 0, fr["nx"] - 1)]; ok = (c > -1e29) & (c >= s["hide"] if s.get("hide") is not None else True); X, Y, Z = (mix(a)[ok] for a in (x, y, d)); c = c[ok]; px, k = _closest(cam.W, cam.H, X, Y, Z); see = Z[k] <= depth.ravel()[px] * 1.0005; px, k = px[see], k[see]; im = img.reshape(-1, 3); a = s["opacity"]; im[px] = im[px] * (1 - a) + _paint(s, c[k]) * a
    if a > .99: depth.ravel()[px] = Z[k]


def _ribbon(cam, img, depth, s, fr, read):
    q = np.frombuffer(read(fr["points"]), "<f4").reshape(fr["n"], fr["m"], 4); r = max(.8, s["width"] / 2); g = np.arange(-int(np.ceil(r)), int(np.ceil(r)) + 1); ox, oy = np.meshgrid(g, g); m = ox ** 2 + oy ** 2 <= r * r + .3; ox, oy = ox[m], oy[m]
    for shade in (True, False):
        X, Y, Z, C = [], [], [], []
        for l in q:
            l = l[np.isfinite(l).all(1)]
            if len(l) < 2: continue
            x, y, d = cam.see(l[:, 0], l[:, 1], 0 * l[:, 2] if shade else l[:, 2] / 1000); k = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
            if not np.isfinite(k[-1]) or k[-1] <= 0: continue
            t = np.linspace(0, k[-1], int(min(20000, k[-1] * 1.5)) + 2); X.append(np.interp(t, k, x)); Y.append(np.interp(t, k, y)); Z.append(np.interp(t, k, d)); C.append(np.interp(t, k, l[:, 3]))
        if not X: return
        X, Y, Z, C = (np.concatenate(v) for v in (X, Y, Z, C)); n = len(ox); px, k = _closest(cam.W, cam.H, np.repeat(X, n) + np.tile(ox, len(X)), np.repeat(Y, n) + np.tile(oy, len(X)), np.repeat(Z, n)); k //= n; see = Z[k] <= depth.ravel()[px] * (1.002 if shade else 1.0005); px, k = px[see], k[see]; im = img.reshape(-1, 3); a = (.42 if shade else 1) * s["opacity"]; im[px] = im[px] * (1 - a) + (0 if shade else _paint(s, C[k])) * a
        if not shade: depth.ravel()[px] = Z[k]


def _mist(cam, img, depth, s, fr, read):
    """Marches through the volume along every line of sight, as the page does."""
    from scipy.ndimage import map_coordinates, zoom
    half = 2 if cam.W * cam.H > 250_000 else 1; g = np.frombuffer(read(fr["grid"]), "u1").reshape(fr["nz"], fr["ny"], fr["nx"], 2).astype("f4") / 255; w, e, so, n, lo, hi = fr["cube"]; o, r = cam.rays(half); h, wd = r.shape[:2]; a, b = cam.flat(w, so, lo), cam.flat(w, so, lo); size = np.array([(e - w) * cam.kx, (n - so) * 111.195, (hi - lo) * cam.ex])
    with np.errstate(all="ignore"): t1, t2 = (a - o) / r, (a + size - o) / r
    t0, t1 = np.nanmax(np.minimum(t1, t2), -1), np.nanmin(np.maximum(t1, t2), -1); t1 = np.minimum(t1, depth[half // 2::half, half // 2::half][:h, :wd]); hit = np.where((t1 > t0).ravel())[0]
    if not len(hit): return
    R, T0, T1 = r.reshape(-1, 3)[hit], t0.ravel()[hit], t1.ravel()[hit]; N = 150; dt = (T1 - T0) / N; C, A = np.zeros((len(hit), 3), "f4"), np.zeros(len(hit), "f4"); p0, p1 = s["ramp"]; lut = _lut(s); long = np.linalg.norm(R, axis=1) * dt / size[2] * 26 * (s.get("density") or 1); jig = np.random.default_rng(1).random(len(hit)); seen, val = g[..., 1], g[..., 0]
    grad = -np.stack(np.gradient(val), -1)[..., ::-1] * 2; m = np.linalg.norm(grad, axis=-1); lit = np.where(m > .004, .62 + .5 * ((grad @ _LIGHT[0]) / np.maximum(m, 1e-9) * .5 + .5), .95).astype("f4"); go = np.arange(len(hit)); top = np.array(val.shape)[:, None] - 1
    for i in range(N):
        q = (o + R[go] * (T0[go] + dt[go] * (i + jig[go]))[:, None] - a) / size; c = q[:, ::-1].T * top; k = map_coordinates(seen, c, order=1, mode="nearest", prefilter=False); v = map_coordinates(val, c, order=1, mode="nearest", prefilter=False) / np.maximum(k, 1e-6); t = np.clip((v - p0) / (p1 - p0), 0, 1)
        want = {"high": lambda: np.where(v < p0, 0, t * t * (.35 + .65 * t)), "low": lambda: np.where(v > p1, 0, (1 - t) ** 2), "both": lambda: np.abs(t - .5) ** 3 * 8, "all": lambda: np.full_like(t, .5)}[s["solid"]]() * k * (k >= .05); j = np.where(want > .002)[0]
        if len(j): al = 1 - np.exp(-want[j] * long[go[j]]); L = map_coordinates(lit, c[:, j], order=1, mode="nearest", prefilter=False); f = (1 - A[go[j]]) * al; C[go[j]] += f[:, None] * np.minimum(1, lut[(np.clip(v[j], 0, 1) * 255).astype(int)] * L[:, None]); A[go[j]] += f
        if i % 10 == 9: go = go[A[go] < .985]
        if not len(go): break
    full = np.zeros((h * wd, 4), "f4"); full[hit, :3] = C; full[hit, 3] = A; full = full.reshape(h, wd, 4); full = zoom(full, (cam.H / h, cam.W / wd, 1), order=1) if half > 1 else full; op = s["opacity"]; img[:] = img * (1 - full[..., 3:] * op) + full[..., :3] * op


def _frame(cam, img, depth, box, col=.5):
    """The box round the data. Gives back where its height labels go."""
    w, e, s, n, _, t = box; lines = [((a, b, h), (c, d, h)) for h in (0, t) for a, b, c, d in ((w, s, e, s), (w, n, e, n), (w, s, w, n), (e, s, e, n))] + [((x, y, 0), (x, y, t)) for x in (w, e) for y in (s, n)]; im = img.reshape(-1, 3)
    for a, b in lines:
        k = np.linspace(0, 1, 2500)[:, None]; p = np.array(a) * (1 - k) + np.array(b) * k; x, y, d = cam.see(*p.T); px, i = _closest(cam.W, cam.H, x, y, d); v = d[i] <= depth.ravel()[px] * 1.0005; im[px[v]] = im[px[v]] * .5 + col * .5 + .12
    posts = [(x, y, *cam.see(x, y, 0)[:2]) for x in (w, e) for y in (s, n)]; x, y, px, py = min(posts, key=lambda q: q[2]); _, ty, _ = cam.see(x, y, t); step = next((q for q in (1, 2, 5, 10, 20, 50, 100, 500, 1000, 5000, 10000) if t / q <= 5 and abs(ty - py) * q / t > 15), None)
    return [] if step is None else [(*map(float, cam.see(x, y, h)[:2]), f"{h:g} km") for h in np.arange(step, t + 1e-6, step)]


def draw(layers, area, width, height, ground, index=0, tilt=55, turn=-18, stretch=None, background="#0b0d0f"):
    """A picture of 3-D layers standing on a flat map picture. Returns a PIL image."""
    from matplotlib.colors import to_rgb
    from PIL import Image, ImageDraw
    from .session import BLOBS
    deep = [l._s for l in layers if l._s["kind"] in DEEP and l._s["visible"] and l._s["opacity"]]; b = [s["box"] for s in deep]; s, n, w, e = area; mid = (w + e) / 2; shift = [360 * round((mid - (q[0] + q[1]) / 2) / 360) for q in b]; box = [min(q[0] + k for q, k in zip(b, shift)), max(q[1] + k for q, k in zip(b, shift)), min(q[2] for q in b), max(q[3] for q in b), 0.0, max(q[5] for q in b)]
    ex = stretch or natural(box); cam = Camera(area, box[5], width, height, tilt, turn, ex); img, depth = _ground(cam, np.asarray(ground.convert("RGB"), "f4") / 255, to_rgb(background)); read = lambda h: (BLOBS / h).read_bytes(); tags = _frame(cam, img, depth, [max(box[0], w), min(box[1], e), max(box[2], s), min(box[3], n), *box[4:]] if min(box[1], e) > max(box[0], w) and min(box[3], n) > max(box[2], s) else box); at = lambda q: q["frames"][min(index, len(q["frames"]) - 1)]
    for q in sorted(deep, key=lambda q: (q["kind"] == "mist", q["opacity"] < .99, q["kind"] == "solid")): {"wall": _wall, "solid": _surface, "mist": _mist, "paths3d": _ribbon}[q["kind"]](cam, img, depth, q, at(q), read)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype("u1")); d = ImageDraw.Draw(im)
    for x, y, t in tags: d.text((x - 6, y), t, fill="#ffffff", anchor="rm", stroke_width=2, stroke_fill="#000000")
    return im
