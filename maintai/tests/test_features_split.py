import math

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from maintai import config as C
from maintai.data import load_raw
from maintai.features import PhysicsFeatures, build_pipeline, transformed_feature_names
from maintai.split import chronological_split, get_xy, make_splits


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_physics_features_formulas_and_input_not_mutated():
    X = pd.DataFrame([{"Type": "H", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
                       "Rotational speed [rpm]": 1500.0, "Torque [Nm]": 40.0, "Tool wear [min]": 200.0}])
    before = X.copy()
    F = PhysicsFeatures().transform(X)
    assert F.loc[0, "temp_diff_K"] == pytest.approx(10.0)
    assert F.loc[0, "power_W"] == pytest.approx(40 * 1500 * 2 * math.pi / 60)
    assert F.loc[0, "strain_minNm"] == pytest.approx(8000)
    assert F.loc[0, "strain_ratio"] == pytest.approx(8000 / 13000)
    pd.testing.assert_frame_equal(X, before)


def test_physics_features_reject_missing_columns():
    with pytest.raises(ValueError, match="missing input columns"):
        PhysicsFeatures().transform(pd.DataFrame({"Type": ["L"]}))


def test_pipeline_has_no_leakage_columns(df):
    X, y = get_xy(df.iloc[:2000], None)
    assert set(X.columns) == set(C.FEATURES)
    p = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    names = transformed_feature_names(p)
    leak = set(C.ID_COLS) | {C.TARGET} | set(C.FAILURE_MODES)
    assert not any(n in leak for n in names)
    assert len(names) == 3 + 5 + 4  # onehot(Type) + raw numeric + engineered


def test_scaler_fitted_on_training_data_only(df):
    tr, te = df.iloc[:3000], df.iloc[3000:6000]
    X, y = get_xy(tr)
    p = build_pipeline(LogisticRegression(max_iter=500), "raw").fit(X, y)
    sc = p.named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(sc.mean_, X[C.NUMERIC_FEATURES].mean().to_numpy())
    assert not np.allclose(sc.mean_, te[C.NUMERIC_FEATURES].mean().to_numpy(), atol=1e-6)


def test_split_sizes_disjoint_stratified_reproducible(df):
    s1, s2 = make_splits(df), make_splits(df)
    for k in s1:
        np.testing.assert_array_equal(s1[k], s2[k])
    allidx = np.concatenate(list(s1.values()))
    assert len(allidx) == len(df) and len(set(allidx)) == len(df)
    assert [len(s1[k]) for k in ("train", "validation", "test")] == [6999, 1500, 1501]
    y = df[C.TARGET].to_numpy()
    assert [int(y[s1[k]].sum()) for k in ("train", "validation", "test")] == [237, 51, 51]


def test_chronological_split_is_contiguous(df):
    ch = chronological_split(df)
    assert df["UDI"].to_numpy()[ch["train"]].max() < df["UDI"].to_numpy()[ch["test"]].min()
