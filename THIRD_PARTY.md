# Material from other projects

These files in this repository contain material made by others, and stay under their original terms.

| File | What it holds | From | Terms |
|---|---|---|---|
| `studio/data/catalog.json` | 320 color tables, converted to RGB lists; ADDE server names | McIDAS-V `colortables.xml` and, through it, Unidata IDV. © 2007-2026 SSEC, University of Wisconsin-Madison; © UCAR/Unidata | McIDAS-V: LGPL 3 or later. IDV: LGPL 2.1 |
| `studio/data/radars.json` | NEXRAD station names and places | Unidata IDV `nexradstns.xml`, cut down to active stations. © UCAR/Unidata | LGPL 2.1 |
| `studio/data/projections.json` | Named map areas, worked out from projection definitions | McIDAS-V and Unidata IDV `projections.xml` and `stateprojections.xml`, © as above | LGPL, as above |
| `studio/data/balloons.json` | Balloon station names and places | Iowa Environmental Mesonet, Iowa State University | Station facts, credited here |
| `studio/data/outlines.npz` | Country and US state outlines | world-atlas and us-atlas by Michael Bostock, from Natural Earth and the US Census Bureau | ISC, see `studio/data/NOTICE.txt` |
| `web/src/wx_symbols.ttf` | Weather symbol font | MetPy, modified from World Weather Symbols by the OGC Meteorology and Oceanography Domain Working Group | CC BY 4.0 |

License texts are in `licenses/`. LGPL 3 builds on GPL 3, so both are there.

## Used, but not included here
- **McIDAS-V, IDV, VisAD, HYDRA2 and netCDF-Java**: Studio starts your own McIDAS-V build and calls its readers. None of their code is copied into this repository.
- **Python and JavaScript packages**: installed by `setup.sh` from PyPI and npm under their own licenses.
- **Map backgrounds**: OpenFreeMap and OpenMapTiles, with data © OpenStreetMap contributors.
- **Live data**: Unidata (GOES, GFS, NEXRAD archive), NOAA's open data archives (GOES, Himawari and JPSS satellites, lightning, GEFS), NOAA Aviation Weather Center, Iowa Environmental Mesonet, CelesTrak, the National Weather Service, the National Hurricane Center and the Weather Prediction Center. Agents look place names up with Open-Meteo (data by GeoNames, CC BY 4.0).
