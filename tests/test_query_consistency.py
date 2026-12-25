"""Offline regression tests for query identity and causal batch checks."""

import json

import numpy as np
import pytest

from autorerep.openlab import query_consistency as qc

PRED = "def predict(X,y,groups,Q): return Q"
INDEPENDENT = "Predictions for independent queries of the same form as X."
STREAM = (
    "Chronological batches of 64. For row i use no windows beyond the end of its batch."
)


@pytest.mark.parametrize(
    "contract,mode",
    [
        (INDEPENDENT, ("independent", 8)),
        (
            "Q are arbitrary individual new clips. No sample-order dependence.",
            ("independent", 8),
        ),
        ("No dependence on query order.", ("order", 8)),
        (
            "Each Q is a subject. Within-subject statistics allowed, no row-order shortcuts.",
            None,
        ),
        ("Use only development samples.", None),
        ("In batches of 128. For row i never use future batches.", ("prefix", 128)),
        ("No future batches.", None),
        ("No future batches. batch_size=32", ("prefix", 32)),
        ("No future rows.", ("prefix", 1)),
        (STREAM, ("prefix", 64)),
    ],
)
def test_contract(contract, mode):
    assert qc._mode(contract) == mode
    assert qc.applies(contract, PRED) == bool(mode)


def test_interface_and_shape():
    assert not qc.applies(INDEPENDENT, "def predict(X,y,Q,seed): pass")
    assert not qc.applies(INDEPENDENT, "def predict(X,y,roi,Q): pass")
    assert not qc.applies(INDEPENDENT, "def predict(X,y,Q)")
    assert not qc.applies(INDEPENDENT + " Q logits, not images", PRED)
    assert not qc.applies(
        INDEPENDENT, "def predict(X,y,Q): return classifier.fit(X,y).predict(Q)"
    )
    compile(qc.program("candidate.py"), "guest", "exec")
    compile(qc.program("candidate.py", STREAM), "guest", "exec")


def test_only_query_feature_no_expensive_training():
    source = """
def _feat(Q): return Q
def unused(Q): return Q
def predict(X,y,groups,Q):
    return model.fit(unused(X),y).predict(_feat(Q))
"""
    assert qc._targets(source) == ["_feat"]


def test_prefix_not_row_order_for_stream():
    q = np.arange(256.0).reshape(128, 2)

    def causal(z):
        blocks = z.reshape(-1, 64, 2)
        return (blocks - blocks.mean(1, keepdims=True)).reshape(-1, 2)

    assert qc._compare(causal, q, "prefix")["prefix"]["changed"] == 0
    assert qc._compare(lambda z: z - z.mean(0), q, "prefix")["prefix"]["changed"] == 64


def test_permutation_is_not_independence():
    q = np.arange(16.0).reshape(8, 2)
    x = qc._compare(lambda z: z - z.mean(0), q, "independent")
    assert x["prefix"]["changed"] == 4
    assert x["permutation"]["changed"] == 0
    r = qc.summarize({"operators": {"_feat": x}})
    assert r["changed"] == ["_feat"] and r["prediction_change_observed"] is None
    json.dumps(r, allow_nan=False)
    assert qc._compare(lambda z: np.arange(len(z)), q, "order")["permutation"][
        "changed"
    ] == len(q)


def test_nonrepeatable_and_invalid_results_are_not_proof():
    q = np.arange(12, dtype=int)
    calls = iter([1, 2])
    x = qc._compare(lambda z: z + next(calls), q, "independent")
    assert qc.summarize({"operators": {"predict": x}})["status"] == "unmeasured"
    with pytest.raises(ValueError):
        qc._compare(lambda z: np.array([0]), q, "prefix")
    y = qc._compare(lambda z: z * 2, q, "independent")
    assert not qc.summarize({"operators": {"predict": y}})["prediction_change_observed"]
