"""Where satellites are: ground tracks, swath edges and overpass times, from published orbital elements (TLE)."""
import datetime as dt, hashlib, time as _clock, urllib.parse, warnings
import numpy as np
from .engine import RUN
from .nexrad import _when
from .obs import _get

# width of the main imager's swath, in km
SWATHS = {"SUOMI NPP": 3040, "NOAA 20": 3040, "NOAA 21": 3040, "TERRA": 2330, "AQUA": 2330, "METOP-B": 2900, "METOP-C": 2900, "NOAA 15": 2900, "NOAA 18": 2900, "NOAA 19": 2900, "LANDSAT 8": 185, "LANDSAT 9": 185, "SENTINEL-2A": 290, "SENTINEL-2B": 290, "PACE": 2663}
A, F = 6378.137, 1 / 298.257223563          # WGS84


class Orbit:
    """A satellite's orbit. Works for a couple of weeks either side of the time its elements were published."""
    def __init__(self, line1, line2, name="Satellite"):
        from sgp4.api import Satrec
        self.sat, self.name = Satrec.twoline2rv(line1.strip(), line2.strip()), name.strip()
        self.epoch = dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc) + dt.timedelta(days=self.sat.jdsatepoch - 2451545.0 + self.sat.jdsatepochF)

    def _earth(self, times):
        """Position in km, turning with the earth. Good to about a kilometre."""
        t = np.array([(x - dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)).total_seconds() / 86400 for x in times]); far = np.abs([(x - self.epoch).days for x in (times[0], times[-1])]).max()
        if far > 30: raise ValueError(f"The orbit of {self.name} was published for {self.epoch:%Y-%m-%d}, too far from {times[0]:%Y-%m-%d} to be right. Give older elements with Orbit(line1, line2)")
        if far > 10: warnings.warn(f"These elements are {far} days from the time you asked for, so the track may be tens of km off")
        e, r, _ = self.sat.sgp4_array(np.full(len(t), 2451545.0), t)
        if e.any(): raise ValueError(f"The orbit of {self.name} could not be worked out for that time")
        c = t / 36525; g = np.radians((280.46061837 + 360.98564736629 * t + 0.000387933 * c ** 2) % 360)
        return np.c_[r[:, 0] * np.cos(g) + r[:, 1] * np.sin(g), -r[:, 0] * np.sin(g) + r[:, 1] * np.cos(g), r[:, 2]]

    def at(self, times):
        """(latitude, longitude, height in km) below the satellite at one or more UTC times."""
        times = [_when(x) for x in (times if isinstance(times, (list, tuple)) else [times])]; x, y, z = self._earth(times).T
        p = np.hypot(x, y); e2 = F * (2 - F); la = np.arctan2(z, p * (1 - e2))
        for _ in range(5): n = A / np.sqrt(1 - e2 * np.sin(la) ** 2); la = np.arctan2(z + e2 * n * np.sin(la), p)
        n = A / np.sqrt(1 - e2 * np.sin(la) ** 2); h = p * np.cos(la) + z * np.sin(la) - A ** 2 / n
        return np.degrees(la), np.degrees(np.arctan2(y, x)), h

    def look(self, lat, lon, times):
        """(elevation, azimuth) in degrees, as seen from a place on the ground."""
        a, o = np.radians([lat, lon]); n = A / np.sqrt(1 - F * (2 - F) * np.sin(a) ** 2); g = np.array([n * np.cos(a) * np.cos(o), n * np.cos(a) * np.sin(o), n * (1 - F) ** 2 * np.sin(a)])
        d = self._earth([_when(x) for x in times]) - g; east = d @ [-np.sin(o), np.cos(o), 0]; north = d @ [-np.sin(a) * np.cos(o), -np.sin(a) * np.sin(o), np.cos(a)]; up = d @ [np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]
        return np.degrees(np.arctan2(up, np.hypot(east, north))), np.degrees(np.arctan2(east, north)) % 360

    def passes(self, lat, lon, days=1, time=None, above=5):
        """A table of the times this satellite rises above an elevation (degrees) at a place."""
        import pandas as pd
        t0 = _when(time) if time is not None else dt.datetime.now(dt.timezone.utc); ts = [t0 + dt.timedelta(seconds=10 * i) for i in range(int(min(days, 14) * 8640) + 1)]; e, _ = self.look(lat, lon, ts); up = np.r_[False, e >= above, False]; rows = []
        for i, j in zip(np.where(~up[:-1] & up[1:])[0], np.where(up[:-1] & ~up[1:])[0]):
            k = i + int(np.argmax(e[i:j])); la = self.at([ts[i], ts[j - 1]])[0]
            rows.append({"rises": ts[i], "highest": ts[k], "sets": ts[j - 1], "elevation": round(float(e[k]), 1), "heading": "north" if la[1] > la[0] else "south"})
        d = pd.DataFrame(rows, columns=["rises", "highest", "sets", "elevation", "heading"])
        for c in ("rises", "highest", "sets"): d[c] = pd.to_datetime(d[c], utc=True).dt.floor("s")
        return d
    def __repr__(self): return f"<Orbit {self.name}, elements from {self.epoch:%Y-%m-%d}>"


def orbit(name):
    """The current orbit of a satellite, by name: 'SUOMI NPP', 'NOAA 20', 'TERRA', 'AQUA', 'GOES 19' ..."""
    key = name.upper().strip(); d = RUN / "tle"; d.mkdir(parents=True, exist_ok=True); p = d / hashlib.blake2b(key.encode(), digest_size=8).hexdigest()
    if not p.exists() or _clock.time() - p.stat().st_mtime > 6 * 3600:           # CelesTrak asks people not to fetch more often than it updates
        x = _get("https://celestrak.org/NORAD/elements/gp.php?" + urllib.parse.urlencode({"NAME": key, "FORMAT": "TLE"})).decode()
        if "\n1 " not in x: raise ValueError(f"No satellite called {name!r}. Names are as on celestrak.org, for example {', '.join(list(SWATHS)[:6])}")
        p.write_text(x)
    l = p.read_text().splitlines(); sets = [(l[i].strip(), l[i + 1], l[i + 2]) for i in range(0, len(l) - 2, 3)]; plain = lambda n: n.split("(")[0].strip()
    n, a, b = next((s for s in sets if plain(s[0]) == key), None) or next((s for s in sets if "DEB" not in s[0] and "R/B" not in s[0]), sets[0])
    return Orbit(a, b, plain(n))


def circle(lat, lon, km, n=181):
    """Points at a distance from a place."""
    from pyproj import Geod
    lo, la, _ = Geod(ellps="WGS84").fwd(np.full(n, lon), np.full(n, lat), np.linspace(0, 360, n), np.full(n, km * 1000.0)); return np.array(la), np.array(lo)


def sight_range(height, elevation=5):
    """How far away (km along the ground) a satellite at a height (km) can be and still be above an elevation (degrees)."""
    e = np.radians(elevation); return float(6371 * (np.arccos(6371 * np.cos(e) / (6371 + height)) - e))


def edges(lat, lon, width):
    """The two sides of a swath, at right angles to the track."""
    from pyproj import Geod
    g = Geod(ellps="WGS84"); a = np.asarray(g.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[0]); a = np.r_[a, a[-1]]; out = []
    for s in (-90, 90): lo, la, _ = g.fwd(lon, lat, a + s, np.full(len(lat), width * 500.0)); out.append((np.array(la), np.array(lo)))
    return out
