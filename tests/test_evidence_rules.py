"""Rules that keep weak evidence from being reported as a finding."""

import inspect
import resource
import sys
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from conftest import make_cfg
from openkeystroke.config import DefenseConfig, DefenseStep
from openkeystroke.dashboard.backend import normalize_summary
from openkeystroke.defense import is_effective
from openkeystroke.evaluation import bootstrap_ci, compute_metrics, peak_rss_mb
from openkeystroke.experiments import create_experiment, run_experiment
from openkeystroke.models.classical import LogReg
from openkeystroke.registry import Workspace

SIG, NOT_SIG, FEW = "significant_reduction", "no_significant_reduction", "insufficient_seeds"


@pytest.mark.parametrize(
    ("gain", "evidence", "expected"),
    [
        (0.2, {"static": SIG, "adaptive": SIG}, True),
        (0.2, {"static": SIG, "adaptive": NOT_SIG}, False),
        (0.2, {"static": FEW, "adaptive": FEW}, False),
        (0.2, {"static": SIG}, False),
        (0.2, {"adaptive": SIG}, False),
        (0.2, {}, False),
        (0.0, {"static": SIG, "adaptive": SIG}, False),
        (None, {"static": SIG, "adaptive": SIG}, False),
    ],
)
def test_effective_needs_significance_against_both_attackers(gain, evidence, expected):
    assert is_effective(gain, evidence) is expected


def test_one_seed_never_makes_a_defense_effective(tmp_path):
    ws = Workspace(tmp_path / "ws")
    lowpass = DefenseConfig(name="lp1k", steps=[DefenseStep(type="lowpass", params={"cutoff_hz": 1000})])
    eid = create_experiment(ws, make_cfg("defense_comparison", seeds=[0], defenses=[lowpass]))
    assert run_experiment(ws, eid) == "COMPLETED"
    summary = ws.store.get_json(eid, "summary.json")
    assert {d["evidence"] for d in summary["degradation"]} == {FEW}
    assert not any(p["eligible"] for p in summary["defense_points"])
    assert summary["pareto"][0]["frontier"] == [] and summary["pareto"][0]["n_eligible"] == 0


def test_stored_summaries_are_re_evaluated_with_the_current_rule():
    group = {"variant": "base", "protocol": "session_disjoint", "model": "logreg"}
    point = {**group, "privacy_gain": 0.3, "log_spectral_distance_db": 1.0, "eligible": True}
    old = {
        "defense_points": [
            {**point, "name": "weak", "evidence": {"static": FEW, "adaptive": FEW}},
            {**point, "name": "strong", "evidence": {"static": SIG, "adaptive": SIG}},
        ],
        "pareto": [{**group, "frontier": ["weak", "strong"], "n_eligible": 2}],
    }
    new = normalize_summary(old)
    assert [p["eligible"] for p in new["defense_points"]] == [False, True]
    assert new["pareto"][0]["frontier"] == ["strong"] and new["pareto"][0]["n_eligible"] == 1


def test_single_cluster_gets_no_interval():
    y = np.array([0, 1, 0, 1])
    pred = np.array([0, 1, 1, 1])
    assert bootstrap_ci(y, pred, 2, groups=np.zeros(4), n_boot=50) == {}
    assert bootstrap_ci(y, pred, 2, groups=np.array([0, 0, 1, 1]), n_boot=50)["accuracy"]["n_clusters"] == 2


def test_logreg_and_metrics_use_no_deprecated_sklearn_options():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 4))
    y = np.repeat(np.arange(3), 30)
    X[np.arange(90), y] += 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        weak, strong = (LogReg(3, (4,), {"C": c}, 0) for c in (0.01, 10.0))
        weak.fit(X, y)
        strong.fit(X, y)
        compute_metrics(y, strong.predict_proba(X), ["a", "b", "c"])
    assert np.abs(weak.est.coef_).sum() < np.abs(strong.est.coef_).sum()

    if "C" in inspect.signature(LogisticRegression).parameters:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced")
            reference.fit(weak.scaler(X), y)
        np.testing.assert_allclose(weak.est.coef_, reference.coef_, atol=1e-6)


@pytest.mark.parametrize(("platform", "raw"), [("darwin", 300 * 1024 * 1024), ("linux", 300 * 1024)])
def test_peak_memory_is_in_megabytes(monkeypatch, platform, raw):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda _: type("Usage", (), {"ru_maxrss": raw})())
    assert peak_rss_mb() == 300
