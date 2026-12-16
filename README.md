# Weather Studio

Satellites, radar, forecasts and observations on a modern map, with ordinary Python behind every button.

Weather Studio sits on top of [McIDAS-V](https://www.ssec.wisc.edu/mcidas/software/v/), from the Space Science and Engineering Center at the University of Wisconsin-Madison, which reads, calibrates and navigates much of the data. The maps, interface and scripting are its own. It is not an official McIDAS-V release.

## Install
1. Get Python 3.11 or 3.12, Node.js, Ant, and JDK 21 with JavaFX ([Azul Zulu "JDK FX"](https://www.azul.com/downloads/?package=jdk-fx)).
2. Build McIDAS-V, the data engine, in a folder next to this one. Studio reads its jars and changes nothing in it.

       git clone https://github.com/mcidasv/mcidasv.git ../mcidasv
       (cd ../mcidasv && ant jar)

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

## For AI agents (MCP)
Agents can fetch data and results directly, with no browser and without Studio running. Run `./setup.sh` once, then point the agent at `mcp.sh`.

Claude Code:

    claude mcp add weather -- /full/path/to/this/folder/mcp.sh

Most other clients take this in their settings:

```json
{"mcpServers": {"weather": {"command": "/full/path/to/this/folder/mcp.sh"}}}
```

Then ask things like "how cold are the cloud tops near Madison?", "show me the radar over Moore on 20 May 2013 at 20:17 UTC", "when does NOAA 20 pass over tonight?" or "save the 11 minus 12 micron difference as netCDF".

There are 18 tools: satellite images, radar scans and slices, soundings, airport reports, forecast maps, series and sections, satellite passes, and files on your computer. Each answers with numbers and usually a picture. Image results get an id, so the agent can sample, subtract, redraw or save them later. Saved files go to `exports/` and never overwrite. The agent can open any data file you can.

Agents cannot run code through this unless you add `--allow-python` after `mcp.sh`, which lets them run any Python on your computer.

## Layout
- `engine/` McIDAS-V's data layer as a small headless Java service. It loads none of McIDAS-V's interface.
- `weather/` the Python library: readers, `Field`, `show()` and friends.
- `studio/` the local server and kernel, and the agent tools in `mcp_server.py`. `web/` the page.
- `tests/` run `./.venv/bin/python -m pytest`, and `tests/run_examples.py` for the gallery.
- `web/src/thumbs/` gallery pictures, one per example, named after it.
- `COVERAGE.md` which documented McIDAS-V workflows can be reproduced.

The server listens on this computer only and needs the token in the link, because the notebook can run any code.

## License
Copyright 2026 the Weather Studio authors.

Weather Studio is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes without any warranty. See `LICENSE`, and `licenses/GPL-3.0.txt`, which it builds on.

Material from McIDAS-V, IDV and others is listed in `THIRD_PARTY.md`.
