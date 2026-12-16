"""Weather and satellite data from ordinary Python. Start with show(goes(13))."""
from .field import Field
from .data import adde, goes, gfs, sample, open, Granule, HydraGranule, Grid, Collection, ABI
from .nexrad import radar, RadarVolume
from .sky import natural_color, cloud_winds, sun_height
from .session import (look, look_box, outlines, color_table, show, rgb, contour, points, line, wind, layer, panels, new_map, clear, cmaps,
                      plot_spectrum, histogram, scatter, transect, sample_line, plot_slice)
from .solid import Volume, isosurface, volume_render, trajectories, show_paths, path3d, stretch, fly
from .bundle import open_bundle, bundle_to_python
from .render import save_picture
from .project import save_project, open_project
from .glm import lightning, show_lightning, flash_density
from .drawing import draw, fronts
from .geo import himawari
from .leo import polar, show_fires
from .curtain import Curtain, show_curtain, plot_curtain
from .dvorak import adt, analyze_storm, plot_storm, show_track, storm_track, storm_image, find_center
from .official import official_warnings, show_warnings, storm_reports, show_reports, severe_outlook, show_outlook, official_forecast
from .storms import find_storms, show_storms, rotation
from .gefs import ensemble, spaghetti, plume, plot_plume, Ensemble
from .obs import sounding, stations, Sounding
from .orbit import orbit, Orbit
from .plots import plot_skewt, plot_section, plot_time_height, plot_hovmoller, show_stations, track, ring

# `open` is left out of `from weather import *` so it cannot replace Python's own open()
load = open
__all__ = ["Field", "adde", "goes", "gfs", "sample", "load", "show", "rgb", "contour", "points", "line", "wind", "layer", "panels", "new_map", "clear", "cmaps",
           "plot_spectrum", "histogram", "scatter", "transect", "sample_line", "radar", "plot_slice", "sounding", "stations", "show_stations", "plot_skewt",
           "plot_section", "plot_time_height", "plot_hovmoller", "orbit", "Orbit", "track", "ring", "Volume", "isosurface", "volume_render", "trajectories", "show_paths", "path3d", "stretch", "fly", "open_bundle", "bundle_to_python", "lightning", "show_lightning", "flash_density", "draw", "fronts", "himawari", "polar", "show_fires", "Curtain", "show_curtain", "plot_curtain", "adt", "analyze_storm", "plot_storm", "show_track", "storm_track", "storm_image", "find_center", "official_warnings", "show_warnings", "storm_reports", "show_reports", "severe_outlook", "show_outlook", "official_forecast", "find_storms", "show_storms", "rotation", "ensemble", "spaghetti", "plume", "plot_plume", "save_picture", "save_project", "open_project", "run_script", "convert_script", "look_box", "outlines", "color_table", "look", "natural_color", "cloud_winds"]


def run_script(path, **names):
    """Runs an old McIDAS-V script as it is, Python 2 and all. Extra names are set before it starts."""
    from .classic import run_script
    return run_script(path, **names)


def convert_script(path, save=None):
    """Shows an old McIDAS-V script as Python 3. save writes it to a file as well."""
    from .classic import convert_script
    return convert_script(path, save)
