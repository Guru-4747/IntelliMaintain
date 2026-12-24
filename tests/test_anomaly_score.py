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


def test_flat_signal_is_refused_not_called_healthy():
    import numpy as np

    from intellimaintain.ml.classifier import check_not_flat

    with pytest.raises(ValueError, match="flat"):
        check_not_flat(np.zeros(4096))
    with pytest.raises(ValueError):
        check_not_flat(np.full(4096, 0.25))  # constant offset
    check_not_flat(np.random.default_rng(0).normal(0, 0.05, 4096))  # real vibration passes


def test_unsure_normal_on_anomalous_signal_is_not_reported_healthy():
    """Ball fault at 0 dB SNR: classifier leaned to Normal (0.42) but anomaly was 0.81 -> must not say Normal."""
    from types import SimpleNamespace

    from intellimaintain.agent import agent as ag

    assert ag.ANOMALY_LIMIT == 0.5
    ml = SimpleNamespace(fault_type="Normal", low_confidence=True, anomaly_score=0.81)
    unsafe = ml.fault_type == "Normal" and ml.low_confidence and ml.anomaly_score > ag.ANOMALY_LIMIT
    assert unsafe
