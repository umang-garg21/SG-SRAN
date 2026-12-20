import numpy as np
import pytest

from analysis.run_reviewer_phase3_stable_saved_output_parity_attempt11 import (
    compare_site_quaternions,
    summarize_errors,
    validate_sites,
)


def test_attempt11_site_alignment_preserves_order_and_rejects_reordering():
    sites = np.column_stack((np.arange(1024) // 256, np.arange(1024) % 256))

    assert np.array_equal(validate_sites(sites, sites.copy()), sites)
    with pytest.raises(AssertionError, match="coordinates/order differ"):
        validate_sites(sites, sites[::-1])


def test_attempt11_stable_angle_recovers_known_rotation():
    angle = np.deg2rad(1.0)
    target = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (1024, 1))
    pred = target.copy()
    pred[:, 0] = np.cos(angle / 2.0)
    pred[:, 3] = np.sin(angle / 2.0)
    identity = np.array([[1.0, 0.0, 0.0, 0.0]])

    errors = compare_site_quaternions(pred, target, identity)

    assert np.allclose(errors, 1.0, atol=1e-12)


def test_attempt11_saved_output_gate_is_inclusive_at_002_degrees():
    passing = summarize_errors(np.full(1024, 0.02))
    failing = summarize_errors(np.r_[np.full(1023, 0.02), 0.020001])

    assert passing["gate_pass"] is True
    assert passing["sites_over_tolerance"] == []
    assert failing["gate_pass"] is False
    assert failing["sites_over_tolerance"] == [1023]
