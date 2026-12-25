import pytest

from autorerep.local import Workspace, save_json
from autorerep.openlab.project_result import project_result
from autorerep.run_views import project_view, summary


def study():
    return {
        "id": "a" * 32,
        "lab": {"kind": "autonomous"},
        "project": {"id": "abc"},
        "status": "completed",
        "benchmark": {
            "metric": "accuracy",
            "status": "scored",
            "test_count": 100,
            "result": dict(
                metric="accuracy",
                n=100,
                baseline={"accuracy": 0.5},
                candidate={"accuracy": 0.6},
                delta=0.1,
                low=0.03,
                high=0.18,
                p_value=0.02,
            ),
        },
    }


def panel(r, delta):
    r["source_protocol"] = {
        "seed_panel": {"development": [17], "replication": [73, 101, 137]}
    }
    r["benchmark"]["seed_review"] = {
        "same_program": True,
        "replication": dict(
            mean=delta,
            n=3,
            positive=3 if delta > 0 else 0,
            low=delta - 0.02,
            high=delta + 0.02,
            all_supported=delta > 0.02,
        ),
        "rows": [dict(role="development", seed=17, delta=0.1)]
        + [
            dict(
                role="replication",
                improved=max(0, round(100 * delta)),
                harmed=max(0, round(-100 * delta)),
                loss_delta=0.0,
                seed=k,
                n=100,
                baseline=0.4,
                candidate=0.4 + delta,
                delta=delta,
                low=delta - 0.02,
            )
            for k in (73, 101, 137)
        ],
    }


@pytest.mark.parametrize(
    ("delta", "status"), [(0.01, "positive"), (-0.01, "negative"), (0, "flat")]
)
def test_only_replication_counts(delta, status):
    r = study()
    panel(r, delta)
    result = summary(r)["project_result"]
    assert (result["status"], result["delta"], result["n_seeds"]) == (status, delta, 3)
    assert result["baseline"] == pytest.approx(0.4)
    assert result["candidate"] == pytest.approx(0.4 + delta)
    assert result["positive_seeds"] == (3 if delta > 0 else 0)


def test_missing_seed_does_not_expose_development_result():
    r = study()
    panel(r, 0.04)
    r["benchmark"]["seed_review"]["rows"].pop()
    assert project_result(r) == dict(basis="none", status="unknown")
    del r["benchmark"]["seed_review"]
    assert project_result(r)["status"] == "unknown"


def test_equal_net_counts_are_a_tie_in_both_views():
    r = study()
    panel(r, 0)
    b = r["benchmark"]
    b["test_count"] = b["result"]["n"] = 1880
    review = b["seed_review"]
    for row, net in zip(review["rows"][1:], [-2, -1, 3], strict=True):
        row.update(
            n=1880,
            improved=max(net, 0),
            harmed=max(-net, 0),
            delta=net / 1880,
            candidate=0.4 + net / 1880,
        )
    original = -7.228014483236696e-20
    review["replication"].update(mean=original, positive=1)
    item = summary(r)
    assert item["project_result"]["status"] == "flat"
    assert item["benchmark"]["outcome"]["replication_mean"] == 0
    assert "−0.0000" not in item["executive_summary"]["zh"]
    assert "-0.0000" not in item["executive_summary"]["zh"]
    assert review["replication"]["mean"] == original


def test_family_audit_is_separate(tmp_path):
    w = Workspace(tmp_path)
    r = study()
    panel(r, 0.04)
    w.save(r)
    assert project_result(r)["status"] == "positive"
    for p, status in ((0.13, "positive"), (0.04, "supported")):
        save_json(w.folder(r["id"]) / "family_review.json", {"holm_p": p})
        view = project_view(w.load(r["id"]), w, r["id"])
        assert summary(view)["project_result"]["status"] == status
    assert "family_review" not in w.load(r["id"])


def test_probe_signal_is_not_independent_test_support():
    r = study()
    assert project_result(r)["status"] == "supported"
    r["benchmark"]["result"]["low"] = 0
    assert project_result(r)["status"] == "positive"
    r["benchmark"]["result"]["n"] = 99
    assert project_result(r)["status"] == "unknown"
    r["status"] = "running"
    assert project_result(r) == dict(basis="none", status="unknown")
    del r["benchmark"]
    r.update(
        status="completed",
        evidence=[
            dict(
                id="P1",
                kind="hypothesis",
                n_groups=80,
                validity="U",
                scoring="accuracy",
                means=dict(specialist=0.65, baseline=0.6),
                checks=[dict(name="increment", low=-0.02, high=0.08, margin=0.05)],
            )
        ],
    )
    assert project_result(r) == dict(basis="probe", status="positive")
