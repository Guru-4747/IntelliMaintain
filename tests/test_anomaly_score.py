"""The anomaly score must not saturate: different fault signals should get different scores."""
import pytest

from intellimaintain.ml.classifier import anomaly_from_raw

Q50, Q99 = 0.4375, 0.5600  # healthy-window quantiles of the shipped model


def test_healthy_median_scores_zero_and_below_median_is_clamped():
    assert anomaly_from_raw(Q50, Q50, Q99) == 0.0
    assert anomaly_from_raw(Q50 - 0.1, Q50, Q99) == 0.0


def test_edge_of_healthy_range_is_one_half():
    assert anomaly_from_raw(Q99, Q50, Q99) == pytest.approx(0.5)


def test_score_is_monotonic_bounded_and_does_not_saturate():
    raws = [0.60, 0.667, 0.70, 0.729, 0.80, 1.0]  # spread of real CWRU fault scores and beyond
    scores = [anomaly_from_raw(r, Q50, Q99) for r in raws]
    assert scores == sorted(scores) and len(set(scores)) == len(scores)
    assert all(0.5 < s < 1.0 for s in scores)


def test_degenerate_quantiles_do_not_crash():
    assert 0.0 <= anomaly_from_raw(0.7, 0.5, 0.5) <= 1.0
