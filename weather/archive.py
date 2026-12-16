"""GOES images from any date, straight from NOAA's public archive. Only the parts that are needed get downloaded."""
import datetime as dt, http.client, io, math, re, secrets, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .engine import RUN
from .field import Field, _Nav
from .nexrad import _when

UTC = dt.timezone.utc
# which satellite was on duty at each post, from when
DUTY = {"east": [(dt.datetime(2017, 12, 18, tzinfo=UTC), 16), (dt.datetime(2025, 4, 7, 15, tzinfo=UTC), 19)], "west": [(dt.datetime(2019, 2, 12, tzinfo=UTC), 17), (dt.datetime(2023, 1, 4, 18, tzinfo=UTC), 18)]}
SIZE = {"conus": 2500, "fulldisk": 5424, "meso1": 500, "meso2": 500}
_lists = {}


class _Remote(io.RawIOBase):
    """A file on the web that h5py can read piece by piece."""
    BLOCK = 1 << 20
    def __init__(self, host, key):
        self.host, self.key, self.at, self.got = host, key, 0, {}; c = http.client.HTTPSConnection(host, timeout=60); c.request("HEAD", "/" + key); r = c.getresponse(); r.read()
        if r.status != 200: raise OSError(f"The GOES archive answered {r.status} for {key.split('/')[-1]}")
        self.size = int(r.headers["Content-Length"])
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at
    def seek(self, n, how=0): self.at = n if how == 0 else self.at + n if how == 1 else self.size + n; return self.at
    def _fetch(self, blocks):
        a, b = blocks[0] * self.BLOCK, min(self.size, (blocks[-1] + 1) * self.BLOCK); err = None
        for _ in range(3):
            try:
                q = urllib.request.urlopen(urllib.request.Request(f"https://{self.host}/{self.key}", headers={"Range": f"bytes={a}-{b - 1}"}), timeout=120).read()
                if len(q) == b - a: break
            except OSError as e: err = e
        else: raise OSError(f"The GOES archive stopped answering. Try again in a minute") from err
        for i in blocks: self.got[i] = q[(i - blocks[0]) * self.BLOCK:(i - blocks[0] + 1) * self.BLOCK]
    def prefetch(self, spans):
        """Fetches byte ranges ahead of time, several at once."""
        need = sorted({i for a, n in spans for i in range(a // self.BLOCK, (a + n - 1) // self.BLOCK + 1)} - self.got.keys()); runs = []
        for i in need:
            if runs and runs[-1][-1] == i - 1 and len(runs[-1]) < 6: runs[-1].append(i)
            else: runs.append([i])
        with ThreadPoolExecutor(8) as ex: list(ex.map(self._fetch, runs))
    def readinto(self, b):
        n = min(len(b), self.size - self.at)
        if n <= 0: return 0
        self.prefetch([(self.at, n)]); done = 0
        while done < n: i, o = divmod(self.at, self.BLOCK); q = self.got[i][o:o + n - done]; b[done:done + len(q)] = q; done += len(q); self.at += len(q)
        return n


def craft(satellite, t):
    """The number of the GOES satellite that was working at a time."""
    on = [n for since, n in DUTY[satellite] if since <= t]
    if not on: raise ValueError(f"GOES-{satellite.title()} images in this format start on {DUTY[satellite][0][0]:%d %B %Y}")
    return on[-1]


def _hour(n, kind, t, part):
    k = (n, kind, f"{t:%Y%j%H}", part); fresh = dt.datetime.now(UTC) - t < dt.timedelta(hours=2)
    if k not in _lists or fresh:
        x = urllib.request.urlopen(f"https://noaa-goes{n}.s3.amazonaws.com/?list-type=2&prefix=ABI-L2-{kind}/{t:%Y/%j/%H}/{part}", timeout=40).read().decode()
        _lists[k] = [(dt.datetime.strptime(m[2], "%Y%j%H%M%S").replace(tzinfo=UTC), m[1]) for m in re.finditer(r"<Key>([^<]*_s(\d{13})\d_[^<]*)</Key>", x)]
    return _lists[k]


def _scan(satellite, kind, part, t):
    """The last scan that started at or before a time."""
    n = craft(satellite, t)
    for back in range(4):
        l = [x for x in _hour(n, kind, t - dt.timedelta(hours=back), part) if x[0] <= t]
        if l: return n, *max(l)
    raise ValueError(f"The archive has no GOES-{satellite.title()} image in the three hours before {t:%Y-%m-%d %H:%M} UTC")


def image(bands, sector="conus", time=None, satellite="east", detail="standard"):
    """One scan from the archive, as a list of Fields that share their pixels."""
    import h5py
    from .data import ABI, DETAIL
    t = _when(time) if time is not None else dt.datetime.now(UTC); letter = {"conus": "C", "fulldisk": "F", "meso1": "M", "meso2": "M"}[sector]; k = math.ceil(SIZE[sector] / DETAIL[detail]); part = f"OR_ABI-L2-MCMIP{letter}{sector[-1] if letter == 'M' else ''}-"
    n, start, key = _scan(satellite, "MCMIP" + letter, part, t); box = RUN / "goes"; box.mkdir(parents=True, exist_ok=True); stem = key.split("/")[-1].split("_e")[0]; place = box / f"{stem}-{k}-nav.npz"; have = {b: box / f"{stem}-{k}-{b:02d}.npy" for b in bands}; need = [b for b in bands if not have[b].exists()]
    if need or not place.exists():
        f = _Remote(f"noaa-goes{n}.s3.amazonaws.com", key)
        with h5py.File(f, "r") as h:
            if not place.exists():
                ax = []
                for a in "xy": d = h[a]; ax.append(d[::k].astype("f8") * d.attrs["scale_factor"][0] + d.attrs["add_offset"][0])
                g = h["goes_imager_projection"].attrs; tmp = place.with_suffix(f".{secrets.token_hex(4)}.npz"); np.savez(tmp, x=ax[0], y=ax[1], h=g["perspective_point_height"][0], lon=g["longitude_of_projection_origin"][0], a=g["semi_major_axis"][0], b=g["semi_minor_axis"][0]); tmp.replace(place)
            ds = {b: h[f"CMI_C{b:02d}"] for b in need}; f.prefetch([(c.byte_offset, c.size) for d in ds.values() for c in (d.id.get_chunk_info(i) for i in range(d.id.get_num_chunks()))])
            for b, d in ds.items():
                q = d[:][::k, ::k]; v = q.astype("f4") * d.attrs["scale_factor"][0] + d.attrs["add_offset"][0]; v[q == d.attrs["_FillValue"][0]] = np.nan; tmp = have[b].with_suffix(f".{secrets.token_hex(4)}.npy"); np.save(tmp, v * 100 if b < 7 else v); tmp.replace(have[b])           # its own name, in case another program wants the same image
        for old in sorted(box.glob("*.np?"), key=lambda p: p.stat().st_mtime)[:-400]: old.unlink(missing_ok=True)
    def nav():
        from pyproj import Proj
        with np.load(place) as z: X, Y = np.meshgrid(z["x"] * z["h"], z["y"] * z["h"]); lo, la = Proj(proj="geos", h=float(z["h"]), lon_0=float(z["lon"]), sweep="x", a=float(z["a"]), b=float(z["b"]))(X, Y, inverse=True)
        return la, lo
    nv = _Nav(load=nav); return [Field(np.load(have[b]), name=f"GOES-{n} {ABI[b][0]:g} µm {ABI[b][1]}", unit="K" if b > 6 else "%", time=f"{start:%Y-%m-%dT%H:%M:%SZ}", nav=nv) for b in bands]


def images(bands, sector, time, satellite, detail, frames=1, step=None):
    """Several scans, oldest first, step minutes apart and ending at a time."""
    t = _when(time) if time is not None else dt.datetime.now(UTC); step = step or {"conus": 5, "fulldisk": 10}.get(sector, 1)
    with ThreadPoolExecutor(3) as ex: return list(ex.map(lambda i: image(bands, sector, t - dt.timedelta(minutes=step * i), satellite, detail), range(frames - 1, -1, -1)))
