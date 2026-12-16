"""Pictures of the Earth as the eye would see it, and winds measured from moving clouds."""
import datetime as dt
import numpy as np
from .field import Field
from .nexrad import _when


def sun_height(lat, lon, time):
    """Sine of the sun's height above the horizon: 1 overhead, 0 at sunset, negative at night."""
    d = (_when(time) - dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)).total_seconds() / 86400; g = np.radians(357.529 + 0.98560028 * d); l = np.radians(280.459 + 0.98564736 * d + 1.915 * np.sin(g) + 0.02 * np.sin(2 * g)); e = np.radians(23.439 - 3.6e-7 * d)
    ra, dec = np.arctan2(np.cos(e) * np.sin(l), np.cos(l)), np.arcsin(np.sin(e) * np.sin(l)); h = np.radians((280.46061837 + 360.98564736629 * d) % 360 + lon) - ra; a = np.radians(lat); return np.sin(a) * np.sin(dec) + np.cos(a) * np.cos(dec) * np.cos(h)


def _eye(red, veggie, blue, ir):
    """Red, green and blue from 0 to 1. Daylight shows color, night shows clouds from their warmth."""
    s = sun_height(red.lat, red.lon, red.time); boost = 1 / np.clip(s, 0.16, 1); r, v, b = (np.clip(np.nan_to_num(x.values) / 100 * boost, 0, 1.2) for x in (red, veggie, blue)); g = 0.45 * r + 0.1 * v + 0.45 * b
    b = np.clip(b - 0.04, 0, None); g = np.clip(g - 0.025, 0, None)                                  # a little haze comes off
    def tone(x): return np.interp(np.clip(x, 0, 1.1), [0, .1, .22, .46, .73, 1.1], [0, .36, .55, .78, .92, 1])
    c = np.clip((292 - ir.values) / 75, 0, 1) ** 1.3; w = np.clip((s + 0.02) / 0.2, 0, 1); w = w * w * (3 - 2 * w); dark = np.isnan(ir.values) | np.isnan(red.values)
    out = []
    for x, sea, cloud in ((r, .015, .80), (g, .03, .86), (b, .085, .98)): q = tone(x) * w + (sea + (cloud - sea) * c) * (1 - w); q[dark] = np.nan; out.append(red.like(q, "Natural color", None))
    return out


def natural_color(time=None, sector="conus", satellite="east", detail="standard", frames=1, step=None, new=False):
    """Puts the Earth on the map as the eye would see it by day, with clouds from infrared at night.

    Give a UTC time for any date since 2018. frames and step (minutes) make a loop that ends at that time.
    """
    from .archive import images
    from .session import rgb
    sets = [_eye(*s) for s in images((2, 3, 1, 13), sector, time, satellite, detail, frames, step)]; one = len(sets) == 1
    return rgb(*(sets[0][i] if one else [s[i] for s in sets] for i in range(3)), ranges=[(0, 1)] * 3, name=f"Natural color, GOES-{satellite.title()}", new=new)


def cloud_winds(first, second, box=32, every=12, colder=270, sure=0.8, fastest=90):
    """Wind (u and v Fields, m/s) from how far cloud patterns moved between two images of the same area.

    Each small square of the first image is searched for in the second, as far as the fastest wind (m/s) could carry it.
    Only squares with cloud colder than a limit (K) and a clear match count.
    """
    if first.shape != second.shape: raise ValueError("Both images need the same size")
    sec = (_when(second.time) - _when(first.time)).total_seconds()
    if sec <= 0: raise ValueError("The second image needs to be later than the first")
    a, b, la, lo = first.values, second.values, first.lat, first.lon; ny, nx = a.shape; m = box // 2; cy, cx = ny // 2, nx // 2
    size = np.hypot(la[cy + 1, cx] - la[cy, cx], (lo[cy + 1, cx] - lo[cy, cx]) * np.cos(np.radians(la[cy, cx]))) * 111195; far = int(np.clip(np.ceil(fastest * sec / size), 3, 48)); big = box + 2 * far
    R, C = np.arange(far, ny - box - far, every), np.arange(far, nx - box - far, every)
    if not len(R) or not len(C): raise ValueError("These images are too small, or too far apart in time, to follow clouds")
    from scipy.fft import irfft2, next_fast_len, rfft2
    n = next_fast_len(big + box); w = np.outer(np.hanning(box + 2)[1:-1], np.hanning(box + 2)[1:-1]); w /= w.sum(); W = np.conj(rfft2(w, s=(n, n))); keep = 2 * far + 1; U = np.full((len(R), len(C)), np.nan, "f4"); V = U.copy()
    sa, sb = np.lib.stride_tricks.sliding_window_view(a, (box, box)), np.lib.stride_tricks.sliding_window_view(b, (big, big))
    for i, r in enumerate(R):
        p, q = sa[r, C].astype(float), sb[r - far, C - far].astype(float); ok = np.isfinite(p).all((1, 2)) & np.isfinite(q).all((1, 2)); j = np.where(ok)[0]
        if len(j): k = (np.percentile(p[j], 25, (1, 2)) < colder) & (p[j].std((1, 2)) > 1.5); j = j[k]
        if not len(j): continue
        # how well the square fits at every shift, from -1 to 1, judged against the brightness right there
        p, q = p[j], q[j]; q -= q.mean((1, 2), keepdims=True); p = p - (w * p).sum((1, 2), keepdims=True); slide = lambda Q, T: irfft2(Q * T, s=(n, n))[:, :keep, :keep]; Q = rfft2(q, s=(n, n))
        top = slide(Q, np.conj(rfft2(w * p, s=(n, n)))); mean = slide(Q, W); var = np.maximum(slide(rfft2(q ** 2, s=(n, n)), W) - mean ** 2, 1e-6); c = top / np.sqrt((w * p ** 2).sum((1, 2)))[:, None, None] / np.sqrt(var)
        flat = c.reshape(len(j), -1); y, x = np.unravel_index(flat.argmax(1), (keep, keep)); good = (flat.max(1) > sure) & (y > 0) & (y < keep - 1) & (x > 0) & (x < keep - 1)
        for h in np.where(good)[0]:
            z = c[h]; fine = lambda d: 0.5 * (d[0] - d[2]) / (d[0] - 2 * d[1] + d[2]) if d[0] - 2 * d[1] + d[2] else 0.0                     # between pixels
            dy, dx = y[h] - far + fine(z[y[h] - 1:y[h] + 2, x[h]]), x[h] - far + fine(z[y[h], x[h] - 1:x[h] + 2]); r0, c0 = r + m, C[j[h]] + m; r1, c1 = r0 + dy, c0 + dx
            at = lambda g: (lambda i0, j0, s, t: (g[i0, j0] * (1 - t) + g[i0, j0 + 1] * t) * (1 - s) + (g[i0 + 1, j0] * (1 - t) + g[i0 + 1, j0 + 1] * t) * s)(int(r1), int(c1), r1 % 1, c1 % 1)
            dla, dlo = at(la) - la[r0, c0], (at(lo) - lo[r0, c0] + 180) % 360 - 180; U[i, j[h]] = dlo * 111195 * np.cos(np.radians(la[r0, c0])) / sec; V[i, j[h]] = dla * 111195 / sec
    # a vector that disagrees with its neighbours is a bad match
    from scipy.ndimage import generic_filter
    middle = lambda x: np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan
    for Z in (U, V): M = generic_filter(Z, middle, 5, mode="constant", cval=np.nan); Z[np.abs(Z - M) > 8] = np.nan
    U[np.isnan(V)] = np.nan; V[np.isnan(U)] = np.nan; G = la[np.ix_(R + m, C + m)], lo[np.ix_(R + m, C + m)]
    return tuple(Field(Z, *G, name=n, unit="m/s", time=second.time) for Z, n in ((U, "Cloud motion eastward"), (V, "Cloud motion northward")))
