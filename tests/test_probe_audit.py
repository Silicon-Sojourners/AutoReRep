"""Read-only checks against synthetic recorded commands, with no model or GPU."""

import shlex
from copy import deepcopy

import pytest

from autorerep.openlab.probe_audit import probe_facts


def journal(source, output, finding):
    return {
        "commands": [
            {
                "command": f"cd /work && python3 -c {shlex.quote(source)}",
                "returncode": 0,
                "output": output,
            }
        ],
        "grounding": {
            "observations": [
                {
                    "id": "O17",
                    "command": 1,
                    "finding": finding,
                    "source": "obsolete snippet",
                    "output": "score 100.0",
                }
            ]
        },
    }


def facts(s):
    return probe_facts(s)["O17"]


@pytest.mark.parametrize(
    "failure", ["returncode", "traceback", "empty", "zero", "missing"]
)
def test_non_measurements_cannot_support_claims(failure):
    s = journal("pass", "score 1.0", "score 1.0")
    if failure == "returncode":
        s["commands"][0]["returncode"] = 1
    elif failure == "traceback":
        s["commands"][0]["output"] += "\nTraceback (most recent call last):"
    elif failure == "empty":
        s["commands"][0]["output"] = " "
    else:
        s["grounding"]["observations"][0]["command"] = 0 if failure == "zero" else 2
    result = facts(s)
    assert result["conflict"] and result["issues"]
    assert result["readings"] == []


def test_use_actual_logs_not_copied_or_unrelated_decimals():
    s = journal(
        "raise AssertionError()",
        "mean 0.1236\nprivate.txt score 3.77\nsecret=12345 loss 1.0",
        "mean 0.124 but slope 0.773",
    )
    before = deepcopy(s)
    result = facts(s)
    assert s == before
    assert not result["conflict"]
    assert result["readings"] == ["mean 0.1236"]
    assert "0.773" in result["issues"][0]
    assert "0.124" not in result["issues"][0]
    assert "private" not in str(result)


def test_not_every_negative_log_is_a_cross_entropy():
    source = """
q = softmax(logits)
scores = unit(vectors) @ unit(prototypes).T
loss = -np.log(scores[i, y]).mean()
"""
    result = facts(journal(source, "score 0.252", "CE 0.252"))
    assert "cross-entropy" in str(result["issues"])
    assert "normalization" in str(result["operations"])
    assert result["checks"] == [{"code": "unnormalized_log"}]
    assert not result["conflict"]


def test_indexed_measurement_and_fraction_retain_distinct_print_bindings():
    source = """
print('regionIoU mean',a.mean(),'uncited',x[i])
print(i,'frac',(p[i]>=0.5).mean().round(3),'fg',a[i].round(3))
"""
    out = "regionIoU mean 0.75\n6 frac 0.425 fg 0.831"
    result = facts(journal(source, out, "image 6"))
    bindings = str(result["operations"])
    assert "regionIoU mean = a.mean()" in bindings
    assert "frac = (p[i] >= 0.5).mean()" in bindings
    assert "fg = a[i]" in bindings
    assert "uncited" not in bindings


@pytest.mark.parametrize(
    "normalization",
    ["p = torch.softmax(out,dim=1)", "p=np.exp(out);p/=p.sum(1,keepdims=True)"],
)
def test_same_operand_probability_transform(normalization):
    source = normalization + "\nce=-np.log(p[i,y]).mean()"
    result = facts(journal(source, "ce 1.022", "ce 1.022"))
    assert not result["issues"]
    assert "softmax" in str(result["operations"])


def test_numeric_grid_keeps_ties_and_does_not_extrapolate():
    source = """
anchor = features[:, -1]
for j in [1,5]:
    for w in [0.25,0.5]:
        prediction = w*f[:,j]+(1-w)*anchor
        print(j,w,np.abs(prediction-target[:,j]).mean())
"""
    out = "1 0.25 3.02\n1 0.5 3.02\n5 0.25 0.7\n5 0.5 0.6"
    result = facts(journal(source, out, "10-step mean; all groups <0.5 j5"))
    assert "0.25, 0.5" in result["readings"][0]
    assert "0.6 at [0.5]" in result["readings"][1]
    assert result["checks"][0] == {
        "code": "grid_minima",
        "groups": [1, 1, 5],
        "weights": [0.25, 0.5, 0.5],
        "last_column": True,
    }
    assert all(
        part in str(result["issues"]) for part in ("[1, 5]", "window mean", "not less")
    )
    other = source.replace(
        "anchor = features[:, -1]",
        "unused=features[:, -1]\nanchor=features[:, -10:].mean(1)",
    )
    assert not facts(journal(other, out, "10-step mean"))["checks"][0]["last_column"]


def test_probe_values_are_not_promoted_to_formal_scores_or_full_sample_tables():
    s = journal(
        "pass",
        "mIoU 0.78345\n13 yfrac 0.3 qfrac 0.8 fg 0.4\n15 yfrac 0.9 qfrac 0.9 fg 1.0",
        "image 13 fg 0.4",
    )
    s["study_results"] = {
        "metric": "miou",
        "unit": "%",
        "trials": [{"result": {"baseline": 77.2}}],
    }
    result = facts(s)
    assert "13 yfrac" in str(result["readings"])
    assert "15 yfrac" not in str(result["readings"])
    assert "baseline" in str(result["issues"])
    assert result["checks"] == [
        {
            "code": "aggregation",
            "metric": "miou",
            "unit": "%",
            "observed": pytest.approx(78.345),
            "official": 77.2,
        }
    ]
    s["study_results"]["trials"][0]["result"]["baseline"] = 78.345
    assert not facts(s)["issues"]


def test_centering_and_missing_measurements():
    source = "a=features-offset\nb=truth-offset\np=np.linalg.lstsq(A,b)"
    result = facts(
        journal(
            source, "0 slope [0.2 0.31]\n4 slope [0.9 0.48]", "slope 0.31 and mae 1.9"
        )
    )
    assert "shared reference" in str(result["operations"])
    assert "1.9" in str(result["issues"])
    assert result["checks"] == [
        {"code": "residual_regression", "groups": [0, 4], "slopes": [0.31, 0.48]},
        {"code": "unmatched_values", "values": [1.9]},
    ]
