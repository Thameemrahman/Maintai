"""Predictor + API tests run against a tiny artifact trained inside the test (independent of full training)."""
import json

import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from maintai import config as C
from maintai.artifacts import feature_ranges, save_artifact
from maintai.data import load_raw
from maintai.features import build_pipeline
from maintai.predict import InputValidationError, Predictor
from maintai.split import get_xy

OK = {"Type": "M", "Air temperature [K]": 300.1, "Process temperature [K]": 310.2,
      "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 100}
API_OK = {"type": "M", "air_temperature_k": 300.1, "process_temperature_k": 310.2,
          "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 100}


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    X, y = get_xy(load_raw())
    pipe = build_pipeline(RandomForestClassifier(n_estimators=30, class_weight="balanced", random_state=0, n_jobs=1), "engineered", False).fit(X, y)
    mp, jp = d / "m.joblib", d / "m.json"
    save_artifact(pipe, {"model_name": "mini_rf", "threshold": 0.4, "feature_ranges_train": feature_ranges(X), "risk_band_factor": 0.5,
                         "feature_set": "engineered"}, mp, jp)
    return mp, jp


@pytest.fixture(scope="module")
def predictor(mini):
    return Predictor.load(*mini)


def test_single_prediction_schema(predictor):
    r = predictor.predict_one(OK)
    assert set(r) == {"failure_probability", "predicted_failure", "threshold", "risk_band", "warnings"}
    assert 0 <= r["failure_probability"] <= 1 and r["threshold"] == 0.4
    assert r["risk_band"] in {"Low", "Elevated", "High"}


def test_alias_names_equal_canonical(predictor):
    a = predictor.predict_one(OK)["failure_probability"]
    b = predictor.predict_one({k: v for k, v in zip(C.API_ALIASES, OK.values())})["failure_probability"]
    assert a == pytest.approx(b)


def test_batch_equals_single(predictor):
    rows = [OK, {**OK, "Torque [Nm]": 70.0, "Tool wear [min]": 230}]
    batch = predictor.predict_records(rows)
    for row, b in zip(rows, batch):
        assert predictor.predict_one(row)["failure_probability"] == pytest.approx(b["failure_probability"])


@pytest.mark.parametrize("field", ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"])
def test_outcome_fields_rejected(predictor, field):
    with pytest.raises(InputValidationError, match="outcome labels"):
        predictor.predict_one({**OK, field: 0})


def test_missing_extra_invalid_rejected(predictor):
    with pytest.raises(InputValidationError, match="missing"):
        predictor.predict_one({k: v for k, v in OK.items() if k != "Torque [Nm]"})
    with pytest.raises(InputValidationError, match="unexpected field"):
        predictor.predict_one({**OK, "foo": 1})
    with pytest.raises(InputValidationError, match="Type must be"):
        predictor.predict_one({**OK, "Type": "Z"})
    with pytest.raises(InputValidationError, match="non-numeric"):
        predictor.predict_one({**OK, "Torque [Nm]": float("nan")})
    with pytest.raises(InputValidationError, match="sanity bounds"):
        predictor.predict_one({**OK, "Rotational speed [rpm]": -5})


def test_id_columns_only_ignored_when_asked(predictor):
    row = {**OK, "UDI": 1, "Product ID": "M1"}
    with pytest.raises(InputValidationError):
        predictor.predict_one(row)
    assert len(predictor.predict_frame([row], ignore_id_columns=True)) == 1


def test_out_of_training_range_warns(predictor):
    r = predictor.predict_one({**OK, "Torque [Nm]": 120.0})
    assert any("training range" in w for w in r["warnings"])


def test_missing_artifact_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        Predictor.load(tmp_path / "nope.joblib", tmp_path / "nope.json")


@pytest.fixture()
def client(mini, monkeypatch):
    from maintai import api
    orig = Predictor.load.__func__  # capture BEFORE patching (avoids self-recursion)
    monkeypatch.setattr(api.Predictor, "load", classmethod(lambda cls, *a, **k: orig(cls, *mini)))
    with TestClient(api.app) as c:
        yield c


def test_api_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model-info").json()
    assert info["threshold"] == 0.4 and "Machine failure" in info["excluded_from_inputs"]


def test_api_predict_and_batch(client):
    r = client.post("/predict", json=API_OK); assert r.status_code == 200
    body = r.json(); assert 0 <= body["failure_probability"] <= 1
    b = client.post("/predict/batch", json={"records": [API_OK, {**API_OK, "type": "H"}]}); assert b.status_code == 200
    assert b.json()["n"] == 2 and b.json()["predictions"][0]["failure_probability"] == pytest.approx(body["failure_probability"])


@pytest.mark.parametrize("bad", [{**API_OK, "type": "Z"}, {**API_OK, "torque_nm": -1}, {**API_OK, "extra": 1},
                                 {**API_OK, "Machine failure": 1}, {k: v for k, v in API_OK.items() if k != "torque_nm"}])
def test_api_rejects_bad_input(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_api_503_when_model_missing(monkeypatch):
    from maintai import api
    def boom(cls, *a, **k): raise FileNotFoundError("model artifact missing")
    monkeypatch.setattr(api.Predictor, "load", classmethod(boom))
    with TestClient(api.app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=API_OK).status_code == 503


REAL = C.MODEL_PATH.exists() and C.METADATA_PATH.exists()


@pytest.mark.skipif(not REAL, reason="trained artifact not present (run scripts/train.py)")
def test_real_artifact_roundtrip_and_threshold_matches_metadata():
    p = Predictor.load()
    meta = json.loads(C.METADATA_PATH.read_text())
    assert p.threshold == meta["threshold"]
    r = p.predict_one(OK)
    assert 0 <= r["failure_probability"] <= 1
    X, y = get_xy(load_raw().iloc[:200])
    assert len(p.predict_frame(X)) == 200


def test_viz_functions_return_figures(predictor):
    import matplotlib.pyplot as plt
    from maintai import viz
    rec = dict(OK)
    figs = [viz.gauge_fig(0.01, 0.4, 0.5), viz.whatif_fig(predictor, rec, "Torque [Nm]"), viz.position_fig(load_raw(), rec, "Torque vs rotational speed"),
            viz.confusion_fig({"tn": 5, "fp": 1, "fn": 1, "tp": 3})]
    assert all(hasattr(f, "savefig") for f in figs)
    plt.close("all")
