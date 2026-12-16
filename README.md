# McIDAS-V Studio

A modern front end for McIDAS-V. McIDAS-V reads, calibrates and navigates the data. Everything else is new: the maps, the interface and the scripting, which is ordinary Python.

## Install
1. Get Python 3.11 or 3.12, Node.js, Ant, and JDK 21 with JavaFX ([Azul Zulu "JDK FX"](https://www.azul.com/downloads/?package=jdk-fx)).
2. Build McIDAS-V in a folder next to this one. Studio reads its jars and changes nothing in it.

       git clone https://github.com/mcidasv/mcidasv.git ../mcidasv
       (cd ../mcidasv && ant jar)

3. Set up and start Studio.

       ./setup.sh     # once
       ./studio.sh    # prints the link to open

If your McIDAS-V build is elsewhere, set `MCV_DIST` to its `dist` folder. Without one, radar still works but satellite and forecast data do not. Maps come from OpenFreeMap over the internet. Offline you get simple outlines.

Some examples use practice files that are not in this repository. They are greyed out until `STUDIO_SAMPLES` points to a folder that holds them. The paths are listed in `mcv/data.py`.

## Four ways in, one Python session
- **Explore**: buttons. Each one writes its Python into the notebook.
- **Notebook**: CPython, saved as `.ipynb`. SciPy, JAX and TensorFlow work directly on the data.
- **Blocks**: drag pieces together and watch the Python appear. Click a block to find its line.
- **Examples**: a gallery that runs.

```python
ir = goes(13)                                   # latest GOES-East infrared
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

    claude mcp add mcidasv -- /full/path/to/mcidasv-studio/mcp.sh

Most other clients take this in their settings:

```json
{"mcpServers": {"mcidasv": {"command": "/full/path/to/mcidasv-studio/mcp.sh"}}}
```

Then ask things like "how cold are the cloud tops near Madison?", "show me the radar over Moore on 20 May 2013 at 20:17 UTC", "when does NOAA 20 pass over tonight?" or "save the 11 minus 12 micron difference as netCDF".

There are 17 tools: satellite images, radar scans and slices, soundings, airport reports, forecast maps, series and sections, satellite passes, and files on your computer. Each answers with numbers and usually a picture. Image results get an id, so the agent can sample, subtract, redraw or save them later. Saved files go to `exports/` and never overwrite. The agent can open any data file you can.

Agents cannot run code through this unless you add `--allow-python` after `mcp.sh`, which lets them run any Python on your computer.

## Layout
- `engine/` McIDAS-V's data layer as a small headless Java service. It loads none of McIDAS-V's interface.
- `mcv/` the Python library: readers, `Field`, `show()` and friends.
- `studio/` the local server and kernel, and the agent tools in `mcp_server.py`. `web/` the page.
- `tests/` run `./.venv/bin/python -m pytest`, and `tests/run_examples.py` for the gallery.
- `COVERAGE.md` which documented McIDAS-V workflows can be reproduced.

The server listens on this computer only and needs the token in the link, because the notebook can run any code.

## License
Copyright 2026 the McIDAS-V Studio authors.

McIDAS-V Studio is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes without any warranty. See `LICENSE`, and `licenses/GPL-3.0.txt`, which it builds on.

Material from McIDAS-V, IDV and others is listed in `THIRD_PARTY.md`.
