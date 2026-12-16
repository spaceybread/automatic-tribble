import numpy as np
import pytest
from weather import Field

la, lo = np.meshgrid(np.linspace(50, 30, 21), np.linspace(-100, -80, 31), indexing="ij")
def F(v, **k): return Field(np.broadcast_to(np.float32(v), la.shape).copy(), la, lo, **k)


def test_arithmetic_keeps_place_and_unit():
    d = F(280, name="a", unit="K") - F(270, name="b", unit="K")
    assert d.name == "a - b" and d.unit == "K" and d.mean() == 10 and np.array_equal(d.lat, la.astype("f4"))
def test_ratio_has_no_unit(): assert (F(4, unit="K") / F(2, unit="K")).unit is None
def test_comparison_is_a_mask(): assert (F(1) > 0).dtype == bool
def test_sizes_must_match():
    with pytest.raises(ValueError, match="different sizes"): F(1) + Field(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)))
def test_nearest(): assert F(1).nearest(50, -100) == (0, 0) and F(1).nearest(30, -80) == (20, 30)
def test_scipy_and_jax_round_trip():
    import jax.numpy as jnp
    from scipy.ndimage import gaussian_filter
    assert F(3).apply(gaussian_filter, 1).mean() == pytest.approx(3) and F(4).apply(jnp.sqrt).mean() == pytest.approx(2)
def test_longitudes_past_180_wrap():
    f = Field(np.zeros((2, 2)), np.zeros((2, 2)), np.array([[170, 190], [170, 190]])); assert f.lon[0, 1] == -170
def test_fill_navigation_becomes_nan():
    f = Field(np.zeros((2, 2)), np.array([[-999, 1], [1, 1]]), np.array([[-999, 1], [1, 1]])); assert np.isnan(f.lat[0, 0]) and f.lon[1, 1] == 1
