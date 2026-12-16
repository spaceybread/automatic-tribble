# What works, compared with McIDAS-V

Checked against the user guide, the 1.9 tutorials, the 2018 and 2025 demos and the gallery.
**Yes** means there is an example that runs. **Partly** means the main picture works but named pieces are missing. **No** means not built.

## Satellite and scripting
- Yes: GOES images for any date since 2018, natural color by day and night, winds measured from cloud motion
- Yes: real-time ADDE images, enhancements, loops, band choice, masking, band differences, histograms (`example18.py`, `user-band.py`, `image-movie.py`, Formulas)
- Yes: sandwich, airmass and true-color composites; MODIS and VIIRS true color; NDVI
- Yes: overlaying text, points, tracks and tables such as earthquakes
- Yes: JPSS. VIIRS bands, Day/Night Band, CrIS, ATMS, NUCAPS soundings and fires, from your files or fetched by place and time
- Yes: GOES ABI, and Himawari. On the two strips compared, Himawari matched satpy to 0.001 K
- Partly: Meteosat (MSG). Uncompressed HRIT files work and matched satpy to 0.001 K. Compressed HRIT and EUMETSAT's native format do not
- No: FY2E
- No example possible now: 1993 blizzard (`example15.py`). `pappy.ssec.wisc.edu` does not resolve, and UCAR's copy returned no images
- Untested: Joplin 2011 local AREA files, ABI cloud mask
- Yes: orbit tracks from TLE, swath edges, ground-station rings, overpass times. Elements come from CelesTrak and are current, so past tracks need your own TLE

## Models, radar, observations
- Yes: GFS fields, contours, wind as particles or barbs
- Yes: vertical cross sections with a second field as contours, time-height, Hovmöller, model soundings at any point
- Yes: 3-D isosurfaces (one color, or colored by a second field), volume rendering, 3-D trajectories forward and backward, and flights over them
- Yes: ensembles, from the 31 runs of NOAA's GEFS: mean, spread, chances, percentiles, spaghetti maps and plumes. Checked against NOAA's own mean and spread
- Yes: NEXRAD Level II radar, live and archived: sweeps, every tilt and product, loops, composite, CAPPI, vertical slices
- Partly: radar RHI is a slice drawn outward from the radar. Scans also show as 3-D volumes and isosurfaces. Velocity is shown as measured, or unfolded. Unfolding agreed with Py-ART on at least 98.9% of points in six scans
- Yes: balloon soundings, live and past, on a Skew-T with hodograph, parcel and storm numbers (by MetPy); surface station plots, live worldwide and past by US state
- Yes: station plots with the standard weather symbols
- Partly: balloon stations are North American
- Yes: drawing tools and fronts, your own or the Weather Prediction Center's
- Yes: GOES lightning (GLM) flashes and density
- Yes: single storms found in radar scans, with motion and rotation. For the Moore and El Reno tornadoes of 2013 and Mayfield in 2021 the strongest rotation was found within a few km of the tornado. Speeds of very large storm systems tend to come out low
- Yes: US warnings now and past, storm reports, the severe storm outlook and the official forecast
- No: wind profilers
- Yes: flythrough. `fly()` goes through places, round one, or along a path, and the Project menu records it as a movie
- Yes: project files that hold maps, data, windows and notebook. Radar layers keep the sweep on show and granules the channel on show, so changing those after opening needs the original file
- Partly: CALIPSO (feature mask and level 1) and CloudSat (2B-GEOPROF) curtains. The readers follow the published formats and pass tests on files made to match them, but have not been tried on a real file yet
- Yes: curtains through forecasts and radar scans
- Yes: ADT, the Advanced Dvorak Technique for hurricane strength. It runs McIDAS-V's own 8.2.1 code on GOES and Himawari images, finds the center, and follows a storm through time. It does not use microwave data or write ATCF files. Compared with the results CIMSS published from its newer version 9, winds differed by 8 to 10 kt on average for Ian (2022), Otis (2023) and Nanmadol (2022). Against the official winds it was off by 11 kt for Ian and 21 kt for Otis, which strengthened faster than the technique can follow; CIMSS's own runs were off by 14 and 17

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
- `ADTControl` never sets `Env.OverrideSceneTypeIndex` (the line that would, `new Env()`, is commented out), so it stays at 0. `Main.RunADTAnalysis` treats 0 and over as "use this scene type", and 0 is Eye. So unless a user picks a scene, every storm is analyzed as if it had an eye. For Ian on 24 September 2022 at 11:50 UTC that gives 85 kt instead of 55. Studio passes -1.
- ADT's automatic center search (`Auto.AutoMode2`) stops with an array error at eastern longitudes, seen with Typhoon Nanmadol. Studio moves the image to 60 W for the search, and the answer back.
- HYDRA2's `CrIS_SDR_MultiSpectralData.getSpectrum(int[])` ignores the pixel and returns the first footprint. Its lookup by location can return a neighbouring footprint where scans overlap. `Engine.spectrumAt` indexes the footprint directly. A test checks image against spectrum.
- HYDRA2 parses granule times in the computer's own time zone, so the engine runs in UTC.
- Combined `GMODO-SVM...` VIIRS files open in HYDRA2 with no products. Studio reads them in Python.

- `resources/nexradstns.csv` has wrong longitudes for radars west of Greenwich: it adds the minutes to the negative degrees (Fairbanks is at -146.498 and should be -147.502). Nothing in the source refers to it by name. Studio uses IDV's table.

## Old bundles and scripts
Tried on all 30 bundles found on the development computer. 20 open, some with a layer or two left out or with newer data standing in: 10 of the 11 saved by McIDAS-V, and 10 of the 19 saved by IDV. Of the rest, 3 show planet pictures, 3 are Skew-T windows, 2 do not say where their data is, 1 is an old test file and 1 needs images its server has deleted.
- Yes: images (ADDE, AREA files, HYDRA granules), forecast grids, contours, wind barbs and streamlines, NEXRAD sweeps, isosurfaces, volumes, cross sections, station plots, range rings, transect lines, drawings, GeoJSON such as ProbSevere, several panels, color tables and ranges, units, projections, packed data
- Partly: derived fields. Wind speed, wind vectors and plain arithmetic work. Other formulas are left out with a note
- Partly: cross sections of wind speed show the two parts of the wind instead
- No: aircraft and other track data, point files, front displays, planet pictures, Skew-T windows, saved animation and layout settings
- Scripts: about 145 of McIDAS-V's functions and constants work. Layer and panel settings with no counterpart are skipped with a note. Pictures are drawn in plain latitude and longitude, so they do not match McIDAS-V's pixel for pixel, and 3-D layers stand on a flat map
- Data that servers have deleted cannot come back, such as `pappy.ssec.wisc.edu` and the 1993 blizzard
