"""Weather and satellite data from ordinary Python. Start with show(goes(13))."""
from .field import Field
from .data import adde, goes, gfs, sample, open, Granule, HydraGranule, Grid, Collection, ABI
from .nexrad import radar, RadarVolume
from .sky import natural_color, cloud_winds, sun_height
from .session import (look, show, rgb, contour, points, line, wind, layer, panels, new_map, clear, cmaps,
                      plot_spectrum, histogram, scatter, transect, sample_line, plot_slice)
from .obs import sounding, stations, Sounding
from .orbit import orbit, Orbit
from .plots import plot_skewt, plot_section, plot_time_height, plot_hovmoller, show_stations, track, ring

# `open` is left out of `from weather import *` so it cannot replace Python's own open()
load = open
__all__ = ["Field", "adde", "goes", "gfs", "sample", "load", "show", "rgb", "contour", "points", "line", "wind", "layer", "panels", "new_map", "clear", "cmaps",
           "plot_spectrum", "histogram", "scatter", "transect", "sample_line", "radar", "plot_slice", "sounding", "stations", "show_stations", "plot_skewt",
           "plot_section", "plot_time_height", "plot_hovmoller", "orbit", "Orbit", "track", "ring", "look", "natural_color", "cloud_winds"]
