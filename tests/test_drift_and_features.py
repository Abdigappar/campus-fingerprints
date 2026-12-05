"""Unit tests for the drift metrics and the feature builder."""
import numpy as np
import pandas as pd

from src.drift import alert, drift_report, psi
from src.features import to_model_frame


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_detects_a_big_shift():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=5000), rng.normal(1.0, 1, size=5000)) > 0.25


def test_drift_report_and_alert():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.uniform(size=3000)})
    same = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.uniform(size=3000)})
    moved = same.assign(a=same["a"] + 2)
    assert not alert(drift_report(ref, same, ["a", "b"]))
    rep = drift_report(ref, moved, ["a", "b"])
    assert alert(rep) and rep["a"]["status"] == "major" and rep["b"]["status"] == "stable"


def test_feature_builder_logs_and_handles_zero_days():
    df = to_model_frame([{"clicks": 0, "active_days": 0}, {"clicks": 99, "active_days": 9}])
    assert df.loc[0, "log_clicks"] == 0 and df.loc[0, "log_clicks_per_day"] == 0
    assert np.isclose(df.loc[1, "log_clicks"], np.log(100))
    assert np.isclose(df.loc[1, "log_clicks_per_day"], np.log1p(11))
