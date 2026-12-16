import com.fasterxml.jackson.databind.*;
import com.fasterxml.jackson.databind.node.*;
import com.sun.net.httpserver.*;
import edu.wisc.ssec.adapter.*;
import edu.wisc.ssec.hydra.data.*;
import edu.wisc.ssec.mcidas.adde.DataSetInfo;
import edu.wisc.ssec.mcidasv.adt.Env;
import edu.wisc.ssec.mcidasv.adt.Functions;
import edu.wisc.ssec.mcidasv.adt.History;
import edu.wisc.ssec.mcidasv.adt.Main;
import java.io.*;
import java.net.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.*;
import ucar.nc2.dt.GridCoordSystem;
import ucar.nc2.dt.grid.*;
import ucar.unidata.geoloc.LatLonPoint;
import visad.*;
import visad.georef.EarthLocation;

/**
 * McIDAS-V's data layer as a service: ADDE images, HYDRA2 granules and CDM grids in, raw float32 arrays out.
 * It uses McIDAS-V's readers, calibration and navigation, and none of its user interface.
 * Arrays go to files in the run directory, so Python can map them without copying them through HTTP.
 */
public class Engine {
  static final ObjectMapper J = new ObjectMapper();
  static final Map<String, Object> held = new ConcurrentHashMap<>();
  static Path out;
  static int serial = 0;

  interface Op { Object run(JsonNode a) throws Exception; }
  static final Map<String, Op> ops = new HashMap<>();

  static synchronized String id(String kind) { return kind + (++serial); }

  static String write(String name, float[] v) throws IOException {
    Path p = out.resolve(name + ".f32");
    try (FileChannel c = FileChannel.open(p, StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
      ByteBuffer b = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
      for (int i = 0; i < v.length; ) {
        b.clear();
        int n = Math.min(v.length - i, b.capacity() / 4);
        b.asFloatBuffer().put(v, i, n);
        b.limit(n * 4);
        while (b.hasRemaining()) c.write(b);
        i += n;
      }
    }
    return p.toString();
  }

  /** Unwraps time sequences down to the first 2-D field. */
  static FlatField flat(Data d) throws Exception {
    while (d instanceof FieldImpl f && !(d instanceof FlatField)) d = f.getSample(0);
    if (d instanceof FlatField f) return f;
    throw new Exception("This product is not a 2-D image");
  }

  static ObjectNode field(FlatField f) throws Exception {
    if (!(f.getDomainSet() instanceof GriddedSet g) || g.getLengths().length != 2) throw new Exception("This product is not a 2-D image");
    String id = id("field");
    held.put(id, f);
    ObjectNode r = J.createObjectNode();
    float[][] v = f.getFloats(false);
    r.put("id", id).put("nx", g.getLength(0)).put("ny", g.getLength(1));
    ArrayNode paths = r.putArray("values");
    for (int i = 0; i < v.length; i++) paths.add(write(id + "_" + i, v[i]));
    Unit[][] u = f.getRangeUnits();
    r.put("unit", u != null && u[0][0] != null ? u[0][0].toString() : null);
    r.put("name", ((FunctionType) f.getType()).getFlatRange().getComponent(0).toString());
    return r;
  }

  /** Latitude and longitude for every pixel, from the field's own navigation. */
  static Object nav(JsonNode a) throws Exception {
    Object h = held.get(a.get("id").asText());
    if (h == null) throw new Exception("That field has been released");
    float[] la, lo;
    if (h instanceof FlatField f) {
      GriddedSet g = (GriddedSet) f.getDomainSet();
      RealTupleType dom = ((FunctionType) f.getType()).getDomain();
      CoordinateSystem cs = g.getCoordinateSystem() != null ? g.getCoordinateSystem() : dom.getCoordinateSystem();
      float[][] xy = g.getSamples(true), ll;
      RealTupleType t = dom;
      if (cs != null) { ll = cs.toReference(xy); t = cs.getReference(); } else ll = xy;
      boolean latFirst = t.getComponent(0).equals(RealType.Latitude);
      if (!latFirst && !t.getComponent(0).equals(RealType.Longitude)) throw new Exception("This product has no earth navigation");
      la = ll[latFirst ? 0 : 1]; lo = ll[latFirst ? 1 : 0];
    } else throw new Exception("This product has no earth navigation");
    ObjectNode r = J.createObjectNode();
    return r.put("lat", write(a.get("id").asText() + "_lat", la)).put("lon", write(a.get("id").asText() + "_lon", lo));
  }

  // ---------- ADDE
  static String adde(JsonNode a, String kind) { return "adde://" + a.get("server").asText() + "/" + kind; }

  static Object datasets(JsonNode a) throws Exception {
    Hashtable<?, ?> t = new DataSetInfo(adde(a, "datasetinfo") + "?group=" + a.get("dataset").asText() + "&type=image&compress=gzip&port=112&version=1&user=idv&proj=0").getDescriptionTable();
    TreeMap<String, String> m = new TreeMap<>();
    if (t != null) for (Map.Entry<?, ?> e : t.entrySet()) m.put(e.getValue().toString(), e.getKey().toString());
    return m;
  }

  /** What an image's directory says about it. */
  static ObjectNode directory(edu.wisc.ssec.mcidas.AreaDirectory d) {
    ObjectNode r = J.createObjectNode();
    ArrayNode b = r.putArray("bands"); if (d.getBands() != null) for (int x : d.getBands()) b.add(x);
    ArrayNode k = r.putArray("directory-block"); for (int x : d.getDirectoryBlock()) k.add(x);
    ArrayNode c = r.putArray("calinfo"); if (d.getCalInfo() != null && d.getCalInfo().length > 0 && d.getCalInfo()[0] != null) for (Object x : d.getCalInfo()[0]) c.add(String.valueOf(x));
    r.put("calibration-scale-factor", d.getCalibrationScaleFactor()).put("calibration-type", String.valueOf(d.getCalibrationType())).put("calibration-unit-name", d.getCalibrationUnitName());
    r.put("center-latitude", d.getCenterLatitude()).put("center-latitude-resolution", d.getCenterLatitudeResolution()).put("center-longitude", d.getCenterLongitude()).put("center-longitude-resolution", d.getCenterLongitudeResolution());
    r.put("elements", d.getElements()).put("lines", d.getLines()).put("memo-field", String.valueOf(d.getMemoField()).trim()).put("band-count", d.getNumberOfBands()).put("sensor-id", d.getSensorID()).put("sensor-type", String.valueOf(d.getSensorType())).put("source-type", String.valueOf(d.getSourceType()).trim());
    if (d.getNominalTime() != null) r.put("nominal-time", d.getNominalTime().toInstant().toString());
    if (d.getStartTime() != null) r.put("start-time", d.getStartTime().toInstant().toString());
    return r;
  }

  /** The images an ADDE dataset holds, without fetching them. */
  static Object images(JsonNode a) throws Exception {
    StringBuilder u = new StringBuilder(adde(a, "imagedirectory")).append("?&PORT=112&COMPRESS=gzip&USER=").append(a.path("user").asText("idv")).append("&PROJ=").append(a.path("proj").asText("0"))
      .append("&VERSION=1&DEBUG=false&TRACE=0&GROUP=").append(a.get("dataset").asText()).append("&DESCRIPTOR=").append(a.get("descriptor").asText());
    for (String k : new String[]{"band", "day", "time"}) if (a.hasNonNull(k)) u.append("&").append(k.toUpperCase()).append("=").append(a.get(k).asText());
    if (a.hasNonNull("position")) u.append("&POS=").append(a.get("position").asText());
    ArrayNode r = J.createArrayNode();
    for (edu.wisc.ssec.mcidas.AreaDirectory[] row : new edu.wisc.ssec.mcidas.AreaDirectoryList(u.toString()).getSortedDirs()) for (edu.wisc.ssec.mcidas.AreaDirectory d : row) r.add(directory(d));
    return r;
  }

  static Object image(JsonNode a) throws Exception {
    if (a.hasNonNull("file")) {            // an AREA file on this computer
      visad.data.mcidas.AreaAdapter ad = a.hasNonNull("unit") || a.hasNonNull("band") ? new visad.data.mcidas.AreaAdapter(a.get("file").asText(), 0, 0, 0, 0, a.path("band").asInt(0)) : new visad.data.mcidas.AreaAdapter(a.get("file").asText());
      ObjectNode r = field(flat(ad.getData()));
      r.put("time", ad.getAreaDirectory().getNominalTime().toInstant().toString());
      r.set("directory", directory(ad.getAreaDirectory()));
      return r;
    }
    StringBuilder u = new StringBuilder(adde(a, "imagedata")).append("?&PORT=112&COMPRESS=gzip&USER=").append(a.path("user").asText("idv")).append("&PROJ=").append(a.path("proj").asText("0"))
      .append("&VERSION=1&DEBUG=false&TRACE=0&GROUP=").append(a.get("dataset").asText()).append("&DESCRIPTOR=").append(a.get("descriptor").asText());
    for (String k : new String[]{"band", "unit", "day", "time", "latlon", "linele", "place", "id"}) if (a.hasNonNull(k)) u.append("&").append(k.toUpperCase()).append("=").append(a.get(k).asText());
    u.append("&SIZE=").append(a.path("size").asText("99999 99999")).append("&MAG=").append(a.path("mag").asText("1 1")).append("&SPAC=4&NAV=X&AUX=YES&DOC=X");
    if (a.hasNonNull("position")) u.append("&POS=").append(a.get("position").asInt());   // archives are asked by day and time instead
    visad.data.mcidas.AreaAdapter ad = new visad.data.mcidas.AreaAdapter(u.toString());
    ObjectNode r = field(flat(ad.getData()));
    edu.wisc.ssec.mcidas.AreaDirectory d = ad.getAreaDirectory();
    r.put("time", d.getNominalTime().toInstant().toString()).put("sensor", d.getSensorType()).put("sensorId", d.getSensorID());
    r.set("directory", directory(d));
    return r;
  }

  // ---------- HYDRA2
  static Object hydraOpen(JsonNode a) throws Exception {
    List<File> fs = new ArrayList<>();
    for (JsonNode p : a.get("paths")) { File f = new File(p.asText()); if (!f.exists()) throw new Exception("File not found: " + p.asText()); fs.add(f); }
    DataSourceFactory fac = new DataSourceFactory();
    edu.wisc.ssec.hydra.data.DataSource s = fs.size() == 1 && fs.get(0).isDirectory() ? fac.createDataSource(fs.get(0)) : fac.createDataSource(fs.toArray(new File[0]));
    String id = id("hydra");
    held.put(id, s);
    ObjectNode r = J.createObjectNode();
    r.put("id", id).put("description", s.getDescription()).put("reader", s.getClass().getSimpleName());
    try { r.put("time", s.getDateTime().toInstant().toString()); } catch (Exception e) { r.putNull("time"); }
    ArrayNode cs = r.putArray("choices");
    int i = 0;
    for (Object o : s.getDataChoices()) {
      DataChoice c = (DataChoice) o;
      ObjectNode n = cs.addObject().put("index", i++).put("name", c.getName()).put("group", c.getGroup() == null ? null : c.getGroup().getName());
      MultiSpectralData m = spectral(s, c);
      int k = 0; try { k = m == null ? 0 : m.getNumChannels(); } catch (Exception e) { }
      n.put("channels", k);
    }
    return r;
  }
  static MultiSpectralData spectral(edu.wisc.ssec.hydra.data.DataSource s, DataChoice c) {
    MultiSpectralData m = null;
    try { m = s.getMultiSpectralData(c); } catch (Exception e) { }
    if (m == null) try { m = s.getMultiSpectralData(c.getName()); } catch (Exception e) { }
    if (m == null && s.getDataChoices().size() == 1) try { MultiSpectralData[] all = s.getMultiSpectralData(); if (all != null && all.length > 0) m = all[0]; } catch (Exception e) { }
    return m;
  }
  static edu.wisc.ssec.hydra.data.DataSource source(JsonNode a) throws Exception {
    Object s = held.get(a.get("id").asText());
    if (s == null) throw new Exception("That granule has been closed");
    return (edu.wisc.ssec.hydra.data.DataSource) s;
  }
  static DataChoice choice(JsonNode a) throws Exception { return (DataChoice) source(a).getDataChoices().get(a.path("choice").asInt(0)); }
  static MultiSpectralData msd(JsonNode a) throws Exception {
    MultiSpectralData m = spectral(source(a), choice(a));
    if (m == null) throw new Exception("This product has no spectrum");
    return m;
  }

  static Object hydraChannels(JsonNode a) throws Exception {
    MultiSpectralData m = msd(a);
    ObjectNode r = J.createObjectNode();
    ArrayNode w = r.putArray("wavenumber");
    for (int i = 0; i < m.getNumChannels(); i++) w.add(m.getWavenumberFromChannelIndex(i));
    r.put("parameter", m.getParameter()).put("sensor", m.getSensorName());
    ArrayNode b = r.putArray("bands");
    if (m.hasBandNames()) for (String n : m.getBandNames()) b.addObject().put("name", n).put("wavenumber", m.getWavenumberFromBandName(n)).put("index", m.getChannelIndexFromWavenumber(m.getWavenumberFromBandName(n)));
    return r;
  }

  static Object hydraImage(JsonNode a) throws Exception {
    edu.wisc.ssec.hydra.data.DataSource s = source(a);
    DataChoice c = choice(a);
    FlatField f;
    MultiSpectralData m = spectral(s, c);
    if (a.hasNonNull("channel")) {
      HashMap<String, Object> sub = new HashMap<>(m.getDefaultSubset());
      int k = a.path("stride").asInt(1);
      for (Map.Entry<String, Object> e : sub.entrySet()) {
        if (!(e.getKey().equals(SwathAdapter.track_name) || e.getKey().equals(SwathAdapter.xtrack_name)) || !(e.getValue() instanceof double[] v)) continue;
        e.setValue(new double[]{v[0], v[1], k});
      }
      synchronized (s) { f = m.getImage(a.get("channel").asInt(), sub, a.hasNonNull("parameter") ? a.get("parameter").asText() : m.getParameter()); }
      ObjectNode r = field(f);
      r.put("wavenumber", m.getWavenumberFromChannelIndex(a.get("channel").asInt())).put("stride", k);
      if (r.get("name").asText().startsWith("BrightnessTemp")) r.put("unit", "K");
      return r;
    }
    synchronized (s) { f = flat(s.getData(c)); }
    return field(f);
  }

  static java.lang.reflect.Field member(Class<?> c, String n) throws Exception {
    for (; c != null; c = c.getSuperclass()) try { java.lang.reflect.Field f = c.getDeclaredField(n); f.setAccessible(true); return f; } catch (NoSuchFieldException e) { }
    throw new NoSuchFieldException(n);
  }
  static final Map<MultiSpectralData, Boolean> located = Collections.synchronizedMap(new WeakHashMap<>());

  /** The spectrum that belongs to image pixel (x, y). */
  @SuppressWarnings("unchecked")
  static FlatField spectrumAt(MultiSpectralData m, int x, int y) throws Exception {
    if (m instanceof MultiSpectralAggr) {
      MultiSpectralData[] parts = (MultiSpectralData[]) member(m.getClass(), "adapters").get(m);
      FlatField f = null;
      List<float[]> pairs = new ArrayList<>();
      for (MultiSpectralData q : parts) {
        f = spectrumAt(q, x, y);
        float[] w = f.getDomainSet().getSamples(true)[0], v = f.getFloats(false)[0];
        for (int i = 0; i < w.length; i++) pairs.add(new float[]{w[i], v[i]});
      }
      pairs.sort((g, h) -> Float.compare(g[0], h[0]));
      float[][] w = new float[1][pairs.size()], v = new float[1][pairs.size()];
      for (int i = 0; i < pairs.size(); i++) { w[0][i] = pairs.get(i)[0]; v[0][i] = pairs.get(i)[1]; }
      FunctionType t = (FunctionType) f.getType();
      FlatField r = new FlatField(t, new Irregular1DSet(t.getDomain(), w));
      r.setSamples(v, false);
      return r;
    }
    if (m instanceof CrIS_SDR_MultiSpectralData) {
      // HYDRA2's getSpectrum(int[]) always returns the first footprint, and its search by location can return a
      // neighbour where scans overlap. The image is laid out by CrIS_SDR_Utility.ifov_order, so invert that exactly.
      int k = 0;
      for (int i = 0; i < 9; i++) if (CrIS_SDR_Utility.ifov_order[i][0] == y % 3 && CrIS_SDR_Utility.ifov_order[i][1] == x % 3) k = i;
      HashMap<String, Object> sel = (HashMap<String, Object>) member(m.getClass(), "spectrumSelect").get(m);
      sel.put(SpectrumAdapter.x_dim_name, new double[]{x / 3, x / 3, 1});
      sel.put(SpectrumAdapter.y_dim_name, new double[]{y / 3, y / 3, 1});
      sel.put(SpectrumAdapter.FOVindex_name, new double[]{k, k, 1});
      FlatField raw = m.getSpectrumAdapter().getData(sel);
      java.lang.reflect.Method c = MultiSpectralData.class.getDeclaredMethod("convertSpectrum", FlatField.class, String.class);
      c.setAccessible(true);
      return (FlatField) c.invoke(m, raw, m.getParameter());
    }
    if (member(m.getClass(), "cs").get(m) == null || !located.containsKey(m)) {
      // until a full image has been read, the reader's navigation is missing or only covers a subset
      HashMap<String, Object> sub = new HashMap<>(m.getDefaultSubset());
      for (String k : new String[]{SwathAdapter.track_name, SwathAdapter.xtrack_name}) if (sub.get(k) instanceof double[] v) sub.put(k, new double[]{v[0], v[1], 1});
      CoordinateSystem cs = m.getSwathAdapter().getNavigation().getVisADCoordinateSystem(sub);
      if (cs != null) m.setCoordinateSystem(cs);
      located.put(m, true);
    }
    return m.getSpectrum(new int[]{x, y});
  }

  /** Full spectrum at each [x, y] pixel. */
  static Object hydraSpectra(JsonNode a) throws Exception {
    MultiSpectralData m = msd(a);
    ArrayNode r = J.createArrayNode();
    float[] wn = null;
    ObjectNode o = J.createObjectNode();
    for (JsonNode p : a.get("pixels")) {
      FlatField f;
      synchronized (source(a)) { f = spectrumAt(m, p.get(0).asInt(), p.get(1).asInt()); }
      if (f == null) throw new Exception("There is no spectrum at that point");
      float[] v = f.getFloats(false)[0];
      if (wn == null) wn = f.getDomainSet().getSamples(true)[0];
      ArrayNode n = r.addArray();
      for (float x : v) if (Float.isFinite(x)) n.add(x); else n.addNull();
    }
    o.set("values", r);
    ArrayNode w = o.putArray("wavenumber");
    if (wn != null) for (float x : wn) w.add(x);
    return o.put("parameter", m.getParameter());
  }

  // ---------- grids (netCDF, GRIB, HDF, OPeNDAP ... anything the CDM understands)
  static Object gridOpen(JsonNode a) throws Exception {
    GridDataset d = GridDataset.open(a.get("path").asText());
    String id = id("grid");
    held.put(id, d);
    ObjectNode r = J.createObjectNode().put("id", id).put("title", d.getTitle());
    ArrayNode vs = r.putArray("variables");
    for (ucar.nc2.dt.GridDatatype g : d.getGrids()) {
      GridCoordSystem cs = g.getCoordinateSystem();
      ObjectNode n = vs.addObject().put("name", g.getFullName()).put("description", g.getDescription()).put("unit", g.getUnitsString());
      n.put("nx", g.getXDimension() == null ? 0 : g.getXDimension().getLength()).put("ny", g.getYDimension() == null ? 0 : g.getYDimension().getLength());
      ArrayNode z = n.putArray("levels");
      if (cs.getVerticalAxis() != null) { double[] lv = cs.getVerticalAxis().getCoordValues(); for (double x : lv) z.add(x); n.put("levelUnit", cs.getVerticalAxis().getUnitsString()); }
      ArrayNode t = n.putArray("times");
      if (cs.hasTimeAxis1D()) for (Object x : cs.getTimeAxis1D().getCalendarDates()) t.add(x.toString());
    }
    return r;
  }
  static Object gridGet(JsonNode a) throws Exception {
    GridDataset d = (GridDataset) held.get(a.get("id").asText());
    if (d == null) throw new Exception("That file has been closed");
    GeoGrid g = d.findGridByName(a.get("variable").asText());
    if (g == null) throw new Exception("No variable named " + a.get("variable").asText());
    ucar.ma2.Array v;
    synchronized (d) { v = g.readDataSlice(a.path("time").asInt(0), a.path("level").asInt(0), -1, -1); }
    GridCoordSystem cs = g.getCoordinateSystem();
    int ny = g.getYDimension().getLength(), nx = g.getXDimension().getLength(), n = nx * ny;
    float[] val = new float[n], la = new float[n], lo = new float[n];
    ucar.ma2.IndexIterator it = v.getIndexIterator();
    for (int i = 0; i < n; i++) { double x = it.getDoubleNext(); val[i] = g.isMissingData(x) ? Float.NaN : (float) x; }
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) { LatLonPoint p = cs.getLatLon(i, j); la[j * nx + i] = (float) p.getLatitude(); lo[j * nx + i] = (float) p.getLongitude(); }
    String id = id("field");
    ObjectNode r = J.createObjectNode().put("id", id).put("nx", nx).put("ny", ny).put("unit", g.getUnitsString()).put("name", g.getFullName());
    r.putArray("values").add(write(id + "_0", val));
    return r.put("lat", write(id + "_lat", la)).put("lon", write(id + "_lon", lo));
  }

  /** A block of a grid, always ordered time, level, row, column. Ranges are inclusive. */
  static Object gridCube(JsonNode a) throws Exception {
    GridDataset d = (GridDataset) held.get(a.get("id").asText());
    if (d == null) throw new Exception("That file has been closed");
    GeoGrid g = d.findGridByName(a.get("variable").asText());
    if (g == null) throw new Exception("No variable named " + a.get("variable").asText());
    int rank = g.getVariable().getRank();
    int[] dims = { g.getTimeDimensionIndex(), g.getZDimensionIndex(), g.getYDimensionIndex(), g.getXDimensionIndex() };
    String[] keys = { "t", "z", "y", "x" };
    int[] from = new int[rank], size = new int[rank], shape = new int[4];
    java.util.Arrays.fill(size, 1);
    for (int k = 0; k < 4; k++) {
      if (dims[k] < 0) { shape[k] = 1; continue; }
      int lo = a.get(keys[k]).get(0).asInt(), hi = a.get(keys[k]).get(1).asInt();
      from[dims[k]] = lo; size[dims[k]] = shape[k] = hi - lo + 1;
    }
    ucar.ma2.Array v;
    synchronized (d) { v = g.getVariable().read(from, size); }
    int nt = shape[0], nz = shape[1], ny = shape[2], nx = shape[3], p = 0;
    float[] val = new float[Math.multiplyExact(Math.multiplyExact(nt * nz, ny), nx)];
    ucar.ma2.Index ix = v.getIndex();
    int[] at = new int[rank];
    for (int t = 0; t < nt; t++) for (int z = 0; z < nz; z++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
      int[] w = { t, z, j, i };
      for (int k = 0; k < 4; k++) if (dims[k] >= 0) at[dims[k]] = w[k];
      double x = v.getDouble(ix.set(at));
      val[p++] = g.isMissingData(x) ? Float.NaN : (float) x;
    }
    ObjectNode r = J.createObjectNode();
    ArrayNode s = r.putArray("shape"); for (int n : shape) s.add(n);
    return r.put("values", write(id("cube"), val));
  }

  static Object release(JsonNode a) throws Exception {
    Object o = held.remove(a.get("id").asText());
    if (o instanceof GridDataset g) g.close();
    if (o instanceof edu.wisc.ssec.hydra.data.DataSource s) DataSourceFactory.removeDataSource(s);
    return true;
  }

  // ---------- Advanced Dvorak Technique
  static void put(Object o, String name, Object v) throws Exception { java.lang.reflect.Field f = o.getClass().getDeclaredField(name); f.setAccessible(true); f.set(o, v); }

  static float[][] square(String path) throws IOException {
    FloatBuffer b = ByteBuffer.wrap(Files.readAllBytes(Path.of(path))).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); float[][] r = new float[200][200];
    for (float[] row : r) b.get(row);
    return r;
  }

  /**
   * McIDAS-V's own ADT, run the way its window runs it. It keeps everything in static fields, so one at a time.
   * The image is 200 x 200 temperatures, north at the top and west on the left, with the storm in the middle.
   */
  static synchronized Object adt(JsonNode a) throws Exception {
    float lat = (float) a.get("lat").asDouble(), lon = (float) a.get("lon").asDouble(); boolean full = a.path("full").asBoolean(false); String history = a.hasNonNull("history") ? a.get("history").asText() : null;
    Env.DeleteTF = Env.AutoTF = Env.OverTF = Env.OverSceneTF = Env.UsePMWTF = false; Env.InitStrengthTF = Env.CBSearchTF = Env.Vmax1or10TF = true; Env.LandFlagTF = a.path("land").asBoolean(true); Env.UserDefineDomain = 0;
    Env.OverrideSceneTypeIndex = a.path("scene").asInt(-1);      // 0 and over forces a scene type, so "choose it yourself" has to be negative
    Env.InitRawTValue = a.path("initial").asDouble(1.0); Env.MWScore = -100000.0; Env.MWJulianDate = 1900001; Env.MWHHMMSSTime = 0; Env.RMWSize = -99.0;
    Env.UseCKZTF = a.path("ckz").asBoolean(false); Env.CKZGaleRadius = a.path("gale").asDouble(300.0); Env.CKZPenv = a.path("around").asDouble(1012.0); Env.DEBUG = 0; Env.SelectedLatitude = lat; Env.SelectedLongitude = lon;
    java.lang.reflect.Field cur = History.class.getDeclaredField("IRCurrentRecord"); cur.setAccessible(true);
    java.lang.reflect.Constructor<?> make = Class.forName("edu.wisc.ssec.mcidasv.adt.IRHistoryRecord").getDeclaredConstructor(); make.setAccessible(true); cur.set(null, make.newInstance()); History.InitCurrent(true);
    int date = a.get("date").asInt(), time = a.get("time").asInt(); edu.wisc.ssec.mcidasv.adt.Data.IRData_JulianDate = date; edu.wisc.ssec.mcidasv.adt.Data.IRData_HHMMSSTime = time; edu.wisc.ssec.mcidasv.adt.Data.IRData_NumberRows = edu.wisc.ssec.mcidasv.adt.Data.IRData_NumberColumns = 200; edu.wisc.ssec.mcidasv.adt.Data.IRData_CenterLatitude = lat; edu.wisc.ssec.mcidasv.adt.Data.IRData_CenterLongitude = lon;
    float[][] la = square(a.get("lats").asText()), lo = square(a.get("lons").asText()); edu.wisc.ssec.mcidasv.adt.Data.IRData_Temperature = square(a.get("values").asText()); edu.wisc.ssec.mcidasv.adt.Data.IRData_Latitude = la; edu.wisc.ssec.mcidasv.adt.Data.IRData_Longitude = lo;
    edu.wisc.ssec.mcidasv.adt.Data.IRData_ImageResolution = Functions.distance_angle(la[100][100], lo[100][100], la[101][100], lo[100][100], 1)[0]; Env.DomainID = Functions.adt_oceanbasin(lat, lon)[1];
    Object r = cur.get(null); put(r, "date", date); put(r, "time", time); put(r, "latitude", (double) lat); put(r, "longitude", (double) lon); put(r, "sattype", a.path("satellite").asInt(0)); put(r, "vza", a.path("angle").asInt(0)); put(r, "autopos", a.path("fix").asInt(0));
    Main m = new Main(); ObjectNode o = J.createObjectNode(); boolean find = a.path("find").asBoolean(false); double ci = 0;
    History past = new History();                                // forget the last storm
    if (find) {                                                  // only looks for the center near here. How far to trust that depends on how strong the storm has been
      if (history != null && Files.exists(Path.of(history))) past.ReadHistoryFile(history);
      m.GetARCHERPosition();
    } else {
      String text = m.RunADTAnalysis(full, history);
      if (text == null) throw new Exception("The analysis could not be run. McIDAS-V's land map may be missing from this build");
      o.put("text", text).put("version", Env.ADTVersion);
    }
    r = cur.get(null);
    for (java.lang.reflect.Field f : r.getClass().getDeclaredFields()) {
      f.setAccessible(true); Object v = f.get(r);
      if (v instanceof Integer n) o.put(f.getName(), n); else if (v instanceof Double n) { o.put(f.getName(), n); if (f.getName().equals("CI")) ci = n; }
    }
    if (find) return o;
    o.put("pressure", Functions.adt_getpwval(0, ci, lat, lon)).put("wind", Functions.adt_getpwval(1, ci, lat, lon)).put("resolution", edu.wisc.ssec.mcidasv.adt.Data.IRData_ImageResolution);
    if (full && history != null) { History.InsertHistoryRecord(full, history); o.put("records", History.WriteHistoryFile(history)); }
    return o;
  }

  public static void main(String[] argv) throws Exception {
    int port = Integer.parseInt(argv[0]);
    out = Paths.get(argv[1]);
    Files.createDirectories(out);
    byte[] token = System.getenv("STUDIO_TOKEN").getBytes();
    ops.put("ping", a -> "ok"); ops.put("nav", Engine::nav); ops.put("datasets", Engine::datasets); ops.put("image", Engine::image); ops.put("images", Engine::images);
    ops.put("hydra_open", Engine::hydraOpen); ops.put("hydra_channels", Engine::hydraChannels); ops.put("hydra_image", Engine::hydraImage); ops.put("hydra_spectra", Engine::hydraSpectra);
    ops.put("grid_open", Engine::gridOpen); ops.put("grid_get", Engine::gridGet); ops.put("grid_cube", Engine::gridCube); ops.put("release", Engine::release); ops.put("adt", Engine::adt);
    HttpServer s = HttpServer.create(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), port), 0);
    s.setExecutor(Executors.newFixedThreadPool(8));
    s.createContext("/", x -> {
      int code = 200; ObjectNode r = J.createObjectNode();
      try {
        String t = x.getRequestHeaders().getFirst("X-Token");
        if (t == null || !MessageDigest.isEqual(token, t.getBytes())) { code = 403; r.put("error", "forbidden"); }
        else {
          Op op = ops.get(x.getRequestURI().getPath().substring(1));
          if (op == null) throw new Exception("Unknown operation");
          byte[] b = x.getRequestBody().readAllBytes();
          r.set("ok", J.valueToTree(op.run(b.length == 0 ? J.createObjectNode() : J.readTree(b))));
        }
      } catch (Throwable e) {
        e.printStackTrace();
        Throwable c = e; while (c.getCause() != null) c = c.getCause();
        r.removeAll(); r.put("error", c.getMessage() == null ? c.toString() : c.getMessage());
      }
      byte[] b = J.writeValueAsBytes(r);
      x.getResponseHeaders().set("Content-Type", "application/json");
      x.sendResponseHeaders(code, b.length); x.getResponseBody().write(b); x.close();
    });
    s.start();
    System.out.println("engine ready on " + port);
  }
}
