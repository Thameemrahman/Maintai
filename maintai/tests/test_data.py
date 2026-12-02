import pandas as pd
import pytest

from maintai import config as C
from maintai.audit import audit_dataset
from maintai.data import SchemaError, load_raw, validate_schema


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_load_and_schema_ok(df):
    validate_schema(df)
    assert list(df.columns) == C.EXPECTED_COLUMNS  # BOM stripped, exact order
    assert df.shape == (10_000, 14)


def test_missing_column_raises(df):
    with pytest.raises(SchemaError, match="missing columns"):
        validate_schema(df.drop(columns=["Torque [Nm]"]))


def test_wrong_row_count_raises(df):
    with pytest.raises(SchemaError, match="rows"):
        validate_schema(df.iloc[:-1])


def test_non_binary_target_raises(df):
    bad = df.copy(); bad.loc[0, C.TARGET] = 2
    with pytest.raises(SchemaError, match="non-binary"):
        validate_schema(bad)


def test_bad_type_level_raises(df):
    bad = df.copy(); bad.loc[0, "Type"] = "X"
    with pytest.raises(SchemaError, match="Type"):
        validate_schema(bad)


def test_features_exclude_leakage_columns():
    leak = set(C.ID_COLS) | {C.TARGET} | set(C.FAILURE_MODES)
    assert leak.isdisjoint(C.FEATURES)
    assert len(C.FEATURES) == 6


def test_audit_internal_consistency(df):
    r = audit_dataset(df)
    assert r["missing_total"] == 0
    assert r["target"]["n_failure"] + r["target"]["n_no_failure"] == len(df)
    assert r["target"]["n_failure"] == int(df[C.TARGET].sum())
    # documented generating rules must reproduce the HDF/PWF/OSF flags exactly
    for m in ("HDF", "PWF", "OSF"):
        c = r["rule_concordance"][m]
        assert c["rule_only"] == 0 and c["flag_only"] == 0
