"""Needs sample granules. Set STUDIO_SAMPLES to a folder laid out like SSEC/inquiries."""
import os
from pathlib import Path
import numpy as np
import pytest
from weather import data

S = Path(os.environ.get("STUDIO_SAMPLES", Path(__file__).resolve().parents[2] / "inquiries"))
FILES = {"modis": "MOD02/MYD021KM.A2014254.2035.005.2014255172612.hdf", "airs": "2535/AIRS.2023.08.08.124.L1B.AIRS_Rad.v5.0.25.0.G23221105157.hdf",
         "cris": "2780/GCRSO-SCRIF-SCRIS_npp_d20190909_t1925279_e1933257_b40767_c20240912225738614583_noac_ops.h5",
         "viirs": "3055/GMODO-SVM03-SVM04-SVM05_npp_d20150217_t1949404_e1955208_b17145_c20150218214441548199_noaa_ops.h5",
         "pace": "3161/PACE_OCI.20240902T180431.L2.OC_AOP.V2_0.NRT.nc"}


def load(k):
    if not (S / FILES[k]).exists(): pytest.skip("sample file not here")
    return data.open(S / FILES[k])


@pytest.mark.parametrize("k", list(FILES))
def test_spectrum_matches_image(k):
    """Clicking a pixel must show that pixel's spectrum. HYDRA2 gets this wrong for CrIS if asked by pixel."""
    g = load(k); i = len(g.coords) // 3
    f = g[float(g.coords[i])]; i = g._key(float(g.coords[i])); rng = np.random.default_rng(0); n = 0
    for _ in range(200):
        r, c = int(rng.integers(f.shape[0])), int(rng.integers(f.shape[1]))
        if not np.isfinite(f.values[r, c]) or not np.isfinite(f.lat[r, c]): continue
        assert g.spectrum(pixel=(c, r))[1][i] == pytest.approx(float(f.values[r, c]), abs=2e-3), (k, r, c)
        n += 1
        if n == 25: break
    assert n >= 5


def test_granule_time_is_utc():
    assert load("modis").time == "2014-09-11T20:35:00Z"


def test_abi_l2_profile_has_levels():
    p = S / "2673/OR_ABI-L2-LVTPC-M3_G16_s20181471257261_e20181471300034_c20181471301362.nc"
    if not p.exists(): pytest.skip("sample file not here")
    g = data.open(p); f = g.get("LVT", level=500)
    assert len(g.variables["LVT"]["levels"]) == 101 and 230 < f.mean() < 275
