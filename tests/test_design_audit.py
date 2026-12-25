import json
from copy import deepcopy

import pytest

from autorerep.openlab.design_audit import design_facts


def study(code):
    return {
        "project": {
            "data_note": "X and Q have shape [items,21]. Columns 0:11 are history, 11:21 are predictions."
        },
        "study_results": {
            "trials": [
                {
                    "id": "D17",
                    "code": code,
                    "modules": {},
                    "role": "control",
                    "result": {"executions": [{"returncode": 0}]},
                }
            ]
        },
    }


def test_source_matches_captured_trial_even_when_workspace_was_overwritten(tmp_path):
    s = study("def predict(X,y,Q):\n return Q[:,-3:].mean(1)")
    original = deepcopy(s)
    private = tmp_path / "private"
    private.mkdir()
    for name in ("D17", "D17-protocol"):
        (private / f"{name}.json").write_text(
            json.dumps(s["study_results"]["trials"][0])
        )
    (tmp_path / "work").mkdir()
    (tmp_path / "work/candidate.py").write_text("irrelevant")
    result = design_facts(s, tmp_path)["D17"]
    assert not result["conflict"]
    assert "protocol and receipt" in result["basis"]
    assert "[18,21)" in str(result["issues"])
    assert "predicted values" in str(result["issues"])
    assert result["checks"] == [
        {
            "code": "tail_slice",
            "start": 18,
            "stop": 21,
            "block_start": 11,
            "block_stop": 21,
            "meaning": "predicted values",
        }
    ]
    assert s == original


@pytest.mark.parametrize(
    "change",
    [{"code": "altered"}, {"role": "confirmation"}, {"modules": {"x.py": "changed"}}],
)
def test_mismatch_invalidates_attribution_without_exposing_private_source(
    tmp_path, change
):
    s = study("def predict(X,y,Q):return Q")
    private = tmp_path / "private"
    private.mkdir()
    trial = s["study_results"]["trials"][0]
    (private / "D17.json").write_text(json.dumps({**trial, **change}))
    result = design_facts(s, tmp_path)["D17"]
    assert result["conflict"] and result["issues"] and not result["steps"]
    assert "changed" not in str(result)


def test_label_alignment_and_single_covariance_shrink_are_distinct_from_proposal():
    s = study("""
def predict(X,y,Q):
    Z=X[y]-M[y]
    C += Z.T @ Z
    C /= float(n)
    beta=0.23
    C=(1-beta)*C + beta*mu*np.eye(d)
    return Q
""")
    s["study_results"]["trials"][0]["derivation"] = (
        "Blend two estimators with class-balanced weights."
    )
    result = design_facts(s)["D17"]
    assert not result["conflict"]
    assert "coefficients 0.23" in str(result["steps"])
    assert "one explicit" in str(result["issues"])
    assert "row indexing" in str(result["issues"])
    assert "divided by n" in str(result["issues"])
    assert result["checks"] == [
        {"code": "label_index", "line": 3, "indices": "y", "left": "X", "right": "M"},
        {"code": "shrinkage", "count": 1, "coefficient": 0.23},
        {"code": "sample_weighting", "divisor": "n"},
    ]


def test_fitted_intercept_and_peak_step_not_misreported_as_fixed_zero():
    s = study("""def predict(X,y,Q):
    offset=0.
    boost=0.
    for split in splits:
        offset=best[1]
        if ok:
            boost=winner
    P=w*Q+(1-w)*center+offset
    P[rows,P.argmax(1)] += boost
    return P
""")
    result = design_facts(s)["D17"]
    assert result["checks"] == [
        {
            "code": "reassigned",
            "variable": "offset",
            "initial_line": 2,
            "update_line": 5,
        },
        {
            "code": "reassigned",
            "variable": "boost",
            "initial_line": 3,
            "update_line": 7,
        },
    ]
    evidence = " ".join(result["steps"])
    assert "offset ← best[1]" in evidence and "boost ← winner" in evidence
    assert "offset ← 0" not in evidence and "boost ← 0" not in evidence
    assert "+ offset" in evidence and "argmax(1)] += boost" in evidence


def test_conditional_reassignment_does_not_propagate_initial_shrinkage_strength():
    s = study("""def predict(X,y,Q):
    beta=0.123
    if needs_fit:
        beta=optimize(X)
    C=(1-beta)*C + beta*mu*np.eye(d)
    return Q
""")
    s["study_results"]["trials"][0]["derivation"] = "two estimators"
    result = design_facts(s)["D17"]
    assert "0.123" not in str(result)
    assert {"code": "shrinkage", "count": 1, "coefficient": "beta"} in result["checks"]


def test_called_helper_scanned_without_running_or_copying_source():
    s = study("""
def unused():
    return Q[:,-1:].mean(1)
def mapping(value, exponent):
    return np.power(value,exponent)
def predict(X,y,Q):
    # confidential marker
    raise RuntimeError("do not run")
    p=uniform_filter(Q[:,0],size=5,mode='reflect')
    secret = np.mean(Q)
    path = np.log('/private/value')
    return mapping(p,2)
""")
    result = design_facts(s)["D17"]
    assert not result["issues"]
    assert "power(value, exponent)" in str(result)
    assert "uniform_filter" in str(result)
    for marker in ("secret", "confidential", "RuntimeError", "private", "do not run"):
        assert marker not in str(result)


def test_unmeasured_or_missing_implementation_is_not_reconstructed():
    s = study("")
    s["study_results"]["trials"].append(
        {"id": "D18", "code": "def predict(X,y,Q):return X"}
    )
    result = design_facts(s)
    assert set(result) == {"D17"}
    assert not result["D17"]["steps"]
    assert "Missing" in str(result["D17"]["issues"])
