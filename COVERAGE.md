# What works, compared with McIDAS-V

Checked against the user guide, the 1.9 tutorials, the 2018 and 2025 demos and the gallery.
**Yes** means there is an example that runs. **Partly** means the main picture works but named pieces are missing. **No** means not built.

## Satellite and scripting
- Yes: GOES images for any date since 2018, natural color by day and night, winds measured from cloud motion
- Yes: real-time ADDE images, enhancements, loops, band choice, masking, band differences, histograms (`example18.py`, `user-band.py`, `image-movie.py`, Formulas)
- Yes: sandwich, airmass and true-color composites; MODIS and VIIRS true color; NDVI
- Yes: overlaying text, points, tracks and tables such as earthquakes
- Partly: JPSS. VIIRS M-bands and CrIS work. Day/Night Band, ATMS, NUCAPS and fire products are untested
- Partly: geostationary. GOES ABI over ADDE and L1b files works. Himawari, MSG and FY2E are untested
- No example possible now: 1993 blizzard (`example15.py`). `pappy.ssec.wisc.edu` does not resolve, and UCAR's copy returned no images
- Untested: Joplin 2011 local AREA files, ABI cloud mask
- Yes: orbit tracks from TLE, swath edges, ground-station rings, overpass times. Elements come from CelesTrak and are current, so past tracks need your own TLE

## Models, radar, observations
- Yes: GFS fields, contours, wind as particles or barbs
- Yes: vertical cross sections with a second field as contours, time-height, Hovmöller, model soundings at any point
- No: isosurfaces, volumes, 3-D trajectories, ensembles
- Yes: NEXRAD Level II radar, live and archived: sweeps, every tilt and product, loops, composite, CAPPI, vertical slices
- Partly: radar RHI is a slice drawn outward from the radar. 3-D radar volumes do not exist yet. Velocity is shown as measured, without unfolding speeds past the radar's limit
- Yes: balloon soundings, live and past, on a Skew-T with hodograph, parcel and storm numbers (by MetPy); surface station plots, live worldwide and past by US state
- Partly: station plots show weather as METAR codes, not symbols. Stations are North American for balloons
- No: wind profilers
- No: fronts and drawing tools, flythrough, CALIPSO and CloudSat curtains, GLM
- No: ADT

## HYDRA2
- Yes: spectrum at any pixel (tested on MODIS, AIRS, CrIS, VIIRS, PACE), several probes, draggable channel, zoom
- Yes: channel arithmetic on up to four channels, RGB, broadband averages
- Yes: scatter with selection linked both ways, transects, correlation
- Yes: MODIS, AIRS, CrIS (full-resolution file tested) and VIIRS M-band imagery; PACE reflectance
- Partly: convolution is a plain average, not the instrument response functions HYDRA2 uses
- Untested: IASI, ATMS, AVHRR, HIRS, MHS, AMSU-A, MERSI, AHI, sounding retrievals, joining granules
- Yes: KMZ and netCDF export of single-band images and loops. RGB pictures export as PNG only
- No: min/max probes, curve-shaped scatter selections

## McIDAS-V behavior found along the way
- HYDRA2's `CrIS_SDR_MultiSpectralData.getSpectrum(int[])` ignores the pixel and returns the first footprint. Its lookup by location can return a neighbouring footprint where scans overlap. `Engine.spectrumAt` indexes the footprint directly. A test checks image against spectrum.
- HYDRA2 parses granule times in the computer's own time zone, so the engine runs in UTC.
- Combined `GMODO-SVM...` VIIRS files open in HYDRA2 with no products. Studio reads them in Python.

- `resources/nexradstns.csv` has wrong longitudes for radars west of Greenwich: it adds the minutes to the negative degrees (Fairbanks is at -146.498 and should be -147.502). Nothing in the source refers to it by name. Studio uses IDV's table.

## Not carried over
McIDAS-V bundles (`.mcv`) do not open in this version.
