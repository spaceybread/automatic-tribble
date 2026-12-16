"""McIDAS-V from ordinary Python. Start with show(goes(13))."""
from .field import Field
from .data import adde, goes, gfs, sample, open, Granule, HydraGranule, Grid, Collection, ABI
from .session import (show, rgb, contour, points, line, wind, layer, panels, new_map, clear, cmaps,
                      plot_spectrum, histogram, scatter, transect, sample_line)

# `open` is left out of `from mcv import *` so it cannot replace Python's own open()
load = open
__all__ = ["Field", "adde", "goes", "gfs", "sample", "load", "show", "rgb", "contour", "points", "line", "wind", "layer", "panels", "new_map", "clear", "cmaps",
           "plot_spectrum", "histogram", "scatter", "transect", "sample_line"]
