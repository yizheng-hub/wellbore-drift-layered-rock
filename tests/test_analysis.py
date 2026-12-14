import numpy as np
import pytest
from drift.synthetic import example
from drift.validation import evaluate, screen, CANDIDATES
from drift import displacement, trajectory, two, gao


def test_nested_and_endpoint_isolation():
    data = example()
    scores = evaluate(**data)
    key = "example-0"
    for name in ("Eq10", "Gao", "selected"):
        for h, f in scores[name]["folds"].items():
            if "training_wells" in f["model"]:
                assert h not in f["model"]["training_wells"]
    data["sections"][0]["true_EN_m"] = [-12.0, 45.0]
    other = evaluate(**data)
    for name in scores:
        a, b = [r[name]["folds"][key] for r in (scores, other)]
        assert a["choice"] == b["choice"]
        assert a["sections"][0]["prediction"] == b["sections"][0]["prediction"]
        assert a["sections"][0]["vector_error_m"] != b["sections"][0]["vector_error_m"]


def test_profile_isolation():
    data = example()
    a = evaluate(**data, estimate_load=True)
    data["sections"][0]["profiles"][0]["wob"] = 300.0
    b = evaluate(**data, estimate_load=True)
    for name in a:
        assert a[name]["folds"]["example-0"] == b[name]["folds"]["example-0"]


def test_models():
    s = example()["sections"][0]
    t = np.asarray(s["initial_tangent"])
    n = np.asarray(s["normal"])
    assert abs(gao.force_vector(t, n, 0.4) @ t) < 1e-12
    strike = two.strike(s["down_dip_azimuth_deg"])
    assert abs(strike @ n) < 1e-12
    m = dict(kind="normal_strike_natural", eta_n_per_m=0.001, eta_s_per_m=-0.003)
    p = [dict(s["profiles"][0], normal=n, phi=s["down_dip_azimuth_deg"])]
    x = trajectory.path_predict(p, {"end": s["length_m"]}, m)["end"]
    y, v = trajectory.integrate(p, np.array([0.0, 0.0, 1.0]), m)
    np.testing.assert_allclose(x["EN_m"], y, atol=1e-8)
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_screen():
    d = example()
    assert len(displacement.evaluate(d["sections"])) == 8
    out = screen(**d, rankings={"linear": [list(CANDIDATES)]})
    assert np.isclose(out["linear"]["rmse_m"], evaluate(**d)["selected"]["rmse_m"])
    assert out["uniform"]["rmse_m"] > 0
    with pytest.raises(ValueError):
        screen(**d, rankings={"bad": [["N1"]] * 2})
