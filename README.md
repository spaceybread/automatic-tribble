# Weather Studio

[![Tests](https://github.com/spaceybread/automatic-tribble/actions/workflows/ci.yml/badge.svg)](https://github.com/spaceybread/automatic-tribble/actions/workflows/ci.yml)

Satellites, radar, forecasts and observations on a modern map, with ordinary Python behind every button.

Weather Studio sits on top of [McIDAS-V](https://www.ssec.wisc.edu/mcidas/software/v/), from the Space Science and Engineering Center at the University of Wisconsin-Madison, which reads, calibrates and navigates much of the data. The maps, interface and scripting are its own. It is not an official McIDAS-V release.

## Install
1. Get Python 3.11 or 3.12, Node.js, Ant, and JDK 21 with JavaFX ([Azul Zulu "JDK FX"](https://www.azul.com/downloads/?package=jdk-fx)).
2. Build McIDAS-V, the data engine, in a folder next to this one. Studio reads its jars and changes nothing in it.

       git clone https://github.com/mcidasv/mcidasv.git ../mcidasv
       (cd ../mcidasv && ant jar)

   If it stops with errors about `javafx`, Ant is using another Java. Point `JAVA_HOME` at the JDK FX and run it again.

3. Set up and start Studio.

       ./setup.sh     # once
       ./studio.sh    # prints the link to open

If your McIDAS-V build is elsewhere, set `STUDIO_ENGINE` to its `dist` folder. Without one, live and past GOES images, radar, balloons, stations and orbits still work, but forecasts and satellite files do not. Maps come from OpenFreeMap over the internet. Offline you get simple outlines.

Some examples use practice files that are not in this repository. They are greyed out until `STUDIO_SAMPLES` points to a folder that holds them. The paths are listed in `weather/data.py`.

## Four ways in, one Python session
- **Explore**: buttons. Each one writes its Python into the notebook.
- **Notebook**: CPython, saved as `.ipynb`. SciPy, JAX and TensorFlow work directly on the data.
- **Blocks**: drag pieces together and watch the Python appear. Click a block to find its line.
- **Examples**: a gallery that runs.

```python
ir = goes(13)                                   # latest GOES-East infrared
goes(13, time='2022-09-28 19:05')               # or any date since 2018
natural_color('2024-04-08 18:46')               # as the eye would see it: the 2024 eclipse
show(ir.where(ir < 235), cmap='turbo_r')        # only the cold tops
m = load('MYD021KM.A2014254.2035.hdf')          # HYDRA2 readers
show(m['B31'] - m['B32'])
scan = radar('KTLX', '2013-05-20 20:17')         # any NEXRAD radar, live or back to 1991
show(scan['velocity'])
plot_slice(scan, (35.15, -97.95), (35.45, -97.40))
plot_skewt(sounding('KOUN', '2013-05-20 12:00')) # weather balloons, or gfs().sounding(lat, lon)
show_stations()                                  # airport reports, live or past
plot_section(gfs(), 'Temperature_isobaric', (60, -95), (25, -95))
track('SUOMI NPP')                               # where it flies next
show(ir).save('infrared.kmz')                    # or .nc
```

## Arrange it your way
Every map, tool and chart is a window. Drag a tab to dock it on any side, or hold Shift to float it. The buttons on each window collapse it, fill the screen with it, or open a menu to move it without dragging. **Windows** opens and closes them. **Layouts** has ready-made arrangements, saves your own, lines up the maps and locks everything in place. Your arrangement is remembered in the browser.

A `Field` is a numpy-like array that knows its latitude, longitude, unit and time.

## For forecasters
```python
show(radar('KTBW', '2022-09-28 18:00')['unfolded'])   # wind speeds past the radar's limit put right
show_lightning(minutes=30, frames=6)                  # GOES lightning, live or back to 2018
fronts()                                              # the official analysis, live or past
draw('cold', [(42, -100), (38, -101), (34, -104)])    # or draw your own, in the Draw window or here
runs = ensemble('height', 500, time=72)               # 31 forecasts for three days from now
spaghetti(runs, 5520)                                 # one line from each
show(ensemble('rain', time=48).probability(above=25)) # the chance of 25 mm
plot_plume(43.07, -89.4)                              # all 31 for one place

storms = find_storms('KTLX', '2013-05-20 20:17')      # each storm's strength, height, direction and rotation
show_storms(storms)
show_warnings('2013-05-20 20:10')                     # official US warnings, now or past
show_reports(storm_reports('2013-05-20 19:30', states=['OK']))
show_outlook()                                        # today's severe storm risk
official_forecast(43.07, -89.4)                       # from the National Weather Service
```

## Hurricanes
```python
track = storm_track('AL092022')                       # Ian, from the National Hurricane Center
eye = storm_image(26.4, -82.5, '2022-09-28 16:00')    # whichever satellite sees it best
adt(eye, 26.4, -82.5, refine=True)                    # 130 kt, Category 4
ian = analyze_storm('AL092022', '2022-09-26', '2022-09-28 18:00')   # builds on itself, as forecasters use it
plot_storm(ian)
```

This is McIDAS-V's own Advanced Dvorak Technique 8.2.1, run by the data engine, so it needs a McIDAS-V build. It estimates strength from cloud patterns, lags behind storms that strengthen very fast, and is guidance only. For warnings, go to your weather service.

McIDAS-V's own window starts with its scene type set to "Eye", so storms without an eye come out too strong there unless you change it. Studio lets the technique choose.

## More satellites
```python
show(himawari(13))                                    # Asia and Australia, live or back to 2020
show(polar('dnb', 41, -88)['Night view'], cmap='gray')  # city lights on the last night pass
show(polar('atms', 26, -82)['16'])                    # rain, seen through the cloud
plot_skewt(polar('nucaps', 35, -97).sounding(35, -97))  # a sounding from space
show_fires(polar('fires', -10, 25))
show(load('folder of Meteosat HRIT files')['IR_108'])   # Europe and Africa, from EUMETSAT
show_curtain(load('CAL_LID_L2_VFM-Standard-V4-51.2019-07-12T04-47-04ZD.hdf').part(south=0, north=30))
show_curtain(gfs().curtain('Temperature_isobaric', (60, -95), (20, -95)))
```

Himawari and the polar satellites come from NOAA's public archives. Meteosat, CALIPSO and CloudSat files need a free account with EUMETSAT, NASA or the CloudSat team, so you download those yourself.

## Save and share
**Project** saves your maps, their data, the windows and the notebook in one `.weather` file. Anyone with Weather Studio can open it, even after the original data is gone from the servers. Opening a project never runs the code in it; that only happens when you press Run. The same menu exports the map as a picture, or as an MP4 movie of a loop, a turn round a storm, or your last flight.

```python
save_project('storm')                             # storm.weather
open_project('storm')                             # add=True keeps the maps already there
save_picture('storm.png', tilt=60, turn=30)       # no browser needed, 3-D included; .gif for a loop
```

## Coming from McIDAS-V
**Bundles** (`.mcv`, `.mcvz`, `.xidv`, `.zidv`) open from *Open a file*, or from Python:

```python
open_bundle('storm.mcv')                  # one map for every panel
print(bundle_to_python('storm.mcv'))      # the same thing as Python, to keep and change
```

Data packed in the bundle is used. Forecasts and radar scans that servers have since deleted are replaced by the latest run, or fetched from the public radar archive. Anything that cannot be carried over is listed, and the rest still opens. Nothing inside a bundle is ever run.

**Jython scripts** run as they are, Python 2 and all:

```python
run_script('old_script.py')
print(convert_script('old_script.py'))    # the same script in Python 3
from weather.classic import *             # or use the old names in new code
```

`loadADDEImage`, `loadGrid`, `loadJPSSImage`, `buildWindow`, `createLayer`, `setEnhancement`, `setProjection`, `annotate`, `captureImage`, `writeMovie` and about 130 more work, and so do the ABI, AHI, MSG and MODIS formulas from your own McIDAS-V build. Settings with no counterpart are skipped with a note. Scripts that call Java classes directly need those lines rewritten, apart from a few common ones.

## Three dimensions
```python
storm = radar('KTLX', '2013-05-31 23:22')
volume_render(storm)                                  # the storm as see-through mist
isosurface(storm, 50)                                 # the surface where it reaches 50 dBZ
box = dict(south=20, north=60, west=-130, east=-60)
wind3d = np.hypot(*(gfs().volume(f'{c}-component_of_wind_isobaric', **box) for c in 'uv'))
isosurface(wind3d, 50, color='orange')                # the jet stream
show_paths(trajectories(gfs(), (43, -89), level=500, hours=48))   # where the air goes
fly(around=(40, -95))                                 # and a flight round it
```

## For AI agents (MCP)
Agents can fetch data and results directly, with no browser and without Studio running. Run `./setup.sh` once, then point the agent at `mcp.sh`.

Claude Code:

    claude mcp add weather -- /full/path/to/this/folder/mcp.sh

Most other clients take this in their settings:

```json
{"mcpServers": {"weather": {"command": "/full/path/to/this/folder/mcp.sh"}}}
```

Then ask for whole pieces of work:
- "What's the weather doing in Madison, and how sure is the forecast?"
- "Make a moving radar map of the Moore tornado of 20 May 2013, with a 3-D slice through the storm."
- "Show only the rain under clouds colder than 215 K in Hurricane Ian, then put it on my screen."
- "Which of the storms on my screen is turning most, and is it heading for Norman?"
- "Any warnings in Kansas right now? Show me the fronts and the wind behind them."
- "Follow Hurricane Otis from space and compare with the official winds."

There are 42 tools:
- **Look around**: `find_place`, `weather_here` (warnings, airport report, satellite, radar, lightning and 31 forecasts in one answer), `weather_warnings` (now or past), `official_forecast`, `severe_outlook`, `tropical_storms_now`.
- **See your screen**: `look_at_studio` reads the maps you have open in Studio, data included, so you can say "this map". It never reads your notebook.
- **Find storms**: `find_storms` lists every storm on a radar with its strength, height, rotation and direction, and when it reaches a place. `storm_reports` says what people on the ground saw. `find_patches` finds areas past a limit in any image.
- **Get data**: GOES and Himawari images and loops, polar passes, radar scans, loops and slices, lightning, soundings, airport reports, fronts, forecasts, ensembles, hurricane tracks and strength, satellite passes, and files on your computer.
- **Work with it**: every image gets an id, so the agent can sample it, redraw it, or put it in any formula with `calculate`, even across instruments.
- **Show it**: `make_map` layers images, contours, wind, fronts, lightning, drawings and 3-D storms. `save_map` writes a picture, a GIF or a project. `open_in_studio` puts the map on your own screen, beside what you have open.

There are also three ready-made requests (weather briefing, storm case study, hurricane report), and lists of color tables and examples for agents to read. Saved files go to `exports/` and never overwrite. The agent can open any data file you can. Place names are looked up with Open-Meteo, and warnings come from the US National Weather Service.

Agents cannot run code through this unless you add `--allow-python` after `mcp.sh`, which lets them run any Python on your computer.

## Layout
- `engine/` McIDAS-V's data layer as a small headless Java service. It loads none of McIDAS-V's interface.
- `weather/` the Python library: readers, `Field`, `show()` and friends.
- `studio/` the local server and kernel, and the agent tools in `mcp_server.py`. `web/` the page.
- `tests/` run `./.venv/bin/pip install -r requirements-dev.txt` once, then `./.venv/bin/python -m pytest --cov`. `tests/run_examples.py` runs the gallery. GitHub runs the tests on every push, on Linux and macOS, in a real browser and against a fresh McIDAS-V build. They fail if less than 70% of the Python is covered.
- `web/src/thumbs/` gallery pictures, one per example, named after it.
- `COVERAGE.md` which documented McIDAS-V workflows can be reproduced.

The server listens on this computer only and needs the token in the link, because the notebook can run any code.

## License
Copyright 2026 the Weather Studio authors.

Weather Studio is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes without any warranty. See `LICENSE`, and `licenses/GPL-3.0.txt`, which it builds on.

Material from McIDAS-V, IDV and others is listed in `THIRD_PARTY.md`.
