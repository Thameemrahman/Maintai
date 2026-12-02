import numpy as np
import pytest

from maintai.evaluate import bootstrap_ci, cost_scenarios, metrics_at, select_threshold


def test_metrics_known_values():
    y = np.array([1, 1, 0, 0, 0, 0]); s = np.array([.9, .4, .6, .2, .1, .05])
    m = metrics_at(y, s, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 3, 1)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx(0.625)


def test_accuracy_misleading_for_never_flag():
    y = np.array([1] + [0] * 99); s = np.zeros(100)
    m = metrics_at(y, s, 0.5)
    assert m["accuracy_(not_primary)"] == pytest.approx(0.99) and m["recall"] == 0.0


def test_threshold_uses_only_supplied_scores_and_maximises_f2():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0]); s = np.array([.9, .8, .3, .7, .2, .1, .05, .01])
    thr, tbl = select_threshold(y, s)
    assert tbl["f2"].max() == pytest.approx(tbl.loc[tbl.threshold == thr, "f2"].iloc[0])


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < .1).astype(int); s = y * .6 + rng.random(600) * .5
    ci = bootstrap_ci(y, s, 0.5, n_boot=200)
    assert ci["recall"][0] <= metrics_at(y, s, .5)["recall"] <= ci["recall"][1]


def test_cost_scenarios_columns():
    m = {"n": 100, "positives": 5, "fp": 3, "fn": 1}
    t = cost_scenarios(m, [1, 10])
    assert list(t["model_cost"]) == [4, 13] and list(t["never_flag_cost"]) == [5, 50]
