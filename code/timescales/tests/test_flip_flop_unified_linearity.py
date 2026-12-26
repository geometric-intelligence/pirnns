import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from analyze_flip_flop_unified_linearity import (  # noqa: E402
    _filter_alignment,
    _origin_impulse_response,
    _relative_filter_distance,
    _spectral_relevance,
)


def test_single_mode_origin_system_matches_wiener_filter_and_pole():
    q = 0.93
    system = {
        "A": np.asarray([[q]]),
        "B": np.asarray([[1.0]]),
        "C": np.asarray([[1.0]]),
    }
    expected = q ** np.arange(12)
    np.testing.assert_allclose(_origin_impulse_response(system, 11), expected)

    spectral = _spectral_relevance(system, target_pole=q)
    assert spectral["uniform_pole_distance"] == pytest.approx(0.0)
    assert spectral["readout_weighted_pole_distance"] == pytest.approx(0.0)
    assert spectral["residue_weighted_pole_distance"] == pytest.approx(0.0)
    assert spectral["residue_energy_effective_rank"] == pytest.approx(1.0)


def test_filter_geometry_uses_input_covariance_inner_product():
    gram = np.asarray([[2.0, 0.25], [0.25, 0.5]])
    reference = np.asarray([1.0, 0.4])
    np.testing.assert_allclose(
        _relative_filter_distance(reference, reference, gram), 0.0
    )
    assert _filter_alignment(2.0 * reference, reference, gram) == pytest.approx(2.0)
    assert _relative_filter_distance(
        2.0 * reference, reference, gram
    ) == pytest.approx(1.0)
