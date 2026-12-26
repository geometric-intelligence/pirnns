import numpy as np

from scripts.analyze_cubic_finite_data_scaling import (
    first_log_interpolated_crossing,
    offset_power_law_fit,
    power_law_fit,
)


def test_power_law_fit_recovers_known_exponent():
    x = 2.0 ** np.arange(2, 12)
    y = 7.5 * x**-0.63
    fit = power_law_fit(x, y)
    assert np.isclose(fit["exponent"], 0.63, atol=1e-12)
    assert np.isclose(fit["amplitude"], 7.5, atol=1e-12)
    assert np.isclose(fit["r_squared_log"], 1.0, atol=1e-12)


def test_offset_power_law_fit_recovers_floor_and_exponent():
    x = 2.0 ** np.arange(2, 15)
    y = 4.2 * x**-0.75 + 0.04
    fit = offset_power_law_fit(x, y)
    assert np.isclose(fit["exponent"], 0.75, atol=2e-3)
    assert np.isclose(fit["floor"], 0.04, atol=2e-3)
    assert fit["r_squared_log"] > 0.99999


def test_log_interpolated_crossing():
    p = np.asarray([4.0, 8.0, 16.0])
    values = np.asarray([0.5, 0.8, 1.0])
    crossing = first_log_interpolated_crossing(p, values, threshold=0.9)
    assert np.isclose(crossing, np.sqrt(8.0 * 16.0))
