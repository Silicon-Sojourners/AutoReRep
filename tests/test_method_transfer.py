"""Offline workbench tests for the KB handoff and evidence-aware reroutes."""

from types import SimpleNamespace

import pytest

from autorerep.knowledge import KnowledgeBase, transfer
from autorerep.openlab import cycle


class Sources(KnowledgeBase):
    def _read_examples(self):
        for i in range(1, 5):
            self._add(
                f"M-F0{i}-001",
                "method",
                f"Operator {i}",
                f"F0{i}",
                "## 1. Principle\nDef\n## 4. Inputs\nTensor\n## 6. Implementation\n"
                + "script" * 800
                + "\n## 9. Diagnostics\nSanity\n## 10. Counterexample\nConstant",
                {},
            )
        for i in range(1, 6):
            uid = f"U-D01-00{i}"
            self._add(
                uid,
                "unit",
                f"Mechanism {i}",
                "D01",
                "## 4. Operation\nCenter\n## 6. Assumptions\nBalanced"
                "\n## 12. Scope\nLocal only\n## 14. Proposed test\nAblate",
                {},
            )
            self._link(f"R{i}", uid, f"M-F0{min(i, 4)}-001", "applies", "page 2")
        self._link("C", "U-D01-001", "M-F02-001", "contrasts", "page 7")


def research():
    return {
        "stage": "Method Router",
        "cards": {},
        "active_hypothesis": "H1",
        "hypotheses": [{"id": "H1", "claim": "Mechanism", "estimand": "response"}],
        "grounding": {"observations": [{"id": "O1"}]},
        "prerequisites": [],
        "routes": [],
        "evidence": [],
    }


def test_operator_handoff_never_adopts_a_method_or_confuses_contrasts():
    state = research()
    kb = Sources()
    choices = transfer.operator_candidates(kb, state)
    assert choices["hypothesis"] == "H1" and choices["actions_to_read"]
    assert not state["cards"]
    unindexed = {r["boundary_only"] for r in choices["failure_cases_only"]}
    assert "U-D01-001/M-F02-001" in unindexed
    for i, unit, _, method, *_ in choices["actions_to_read"]:
        assert state["lookup"][i] == [unit, method]
        assert unit + "/" + method not in unindexed


def test_real_tools_use_positive_edges_and_stable_indices():
    s = research()
    agent = SimpleNamespace(s=s, kb=Sources())
    tools = {t.name: t for t in cycle.available(agent, [])}
    rows = tools["search_units"].invoke({"queries": ["U-D01-001"]})
    assert len(rows) == 1 and rows[0][3] == "M-F01-001" and not s["cards"]
    index = rows[0][0]
    (card,) = tools["read_units"].invoke({"indices": [index]})
    assert card["operator"] == "Center" and card["premise"] == "Balanced"
    assert card["interface"] == "Tensor" and card["counterexample"] == "Constant"
    assert card["contrasts"] == ["M-F02-001"]
    assert card["proposed_test"] == "Ablate" and card["transfer_limit"] == "Local only"
    (more,) = tools["read_units"].invoke(
        {"indices": [index], "section": "method.6", "offset": 4500}
    )
    assert more["length"] == 4800 and more["text"] == "script" * 50
    assert (
        transfer.read(agent.kb, s, [index], section="method.6 code")[0]["length"]
        == 4800
    )
    with pytest.raises(ValueError, match="numbered"):
        transfer.read(agent.kb, s, [index], section="related_work")
    assert "U-D01-001/M-F02-001" not in s["cards"]
    # A contrast can be traced to a genuinely supporting unit elsewhere.
    (fresh,) = transfer.search(agent.kb, s, ["M-F02-001"])
    assert fresh[1] == "U-D01-002"
    (again,) = transfer.search(agent.kb, s, ["U-D01-001"])
    assert again[0] == index and again[-1] is True
    assert transfer.search(agent.kb, s, ["zzzzzzz"]) == []
    with pytest.raises(ValueError, match="zero-based"):
        transfer.read(agent.kb, s, [-1])


def choices(s, kb):
    rows = transfer.search(kb, s, ["mechanism"])
    assert len({x[3] for x in rows[:4]}) == 4
    cards = transfer.read(kb, s, [x[0] for x in rows[:4]])
    return [
        cycle.Choice(
            unit=c["unit_id"],
            method=c["method_id"],
            role=role,
            status="confirmed",
            support="O1",
            reason="measured",
            fit=3,
            level="F",
            cost=1,
            controls=1,
            diagnostics=1,
        )
        for c, role in zip(cards, [*transfer.ROLES, "specialist"], strict=True)
    ]


def test_prior_failure_is_exposed_but_does_not_veto_reuse_or_promote_weaker_work():
    s, kb = research(), Sources()
    candidates = choices(s, kb)
    first, pool = cycle.choose(s, candidates)
    s["routes"].append({"id": "R1", "hypothesis": "H1", "methods": pool, **first})
    s["evidence"].append(
        {
            "id": "P1",
            "kind": "hypothesis",
            "route": "R1",
            "validity": "X",
            "direction": None,
            "checks": [{"name": "control_1_lower", "passed": False}],
        }
    )
    p = transfer.handoff(s)["route_history"][0]["tests"][0]
    assert p["validity"] == "X" and p["direction"] is None
    assert p["unmet"] == ["control_1_lower"]
    reroute, _ = cycle.choose(s, candidates)
    assert reroute["specialist"] != first["specialist"]
    for c in candidates:
        if c.method == reroute["specialist"]:
            c.fit = 2
    assert cycle.choose(s, candidates)[0] == first
    assert (
        cycle.choose(s, [c for c in candidates if c.method in first.values()])[0]
        == first
    )
    assert transfer.search(kb, s, [first["specialist"]])[0][6] == 1
    s.update(stage="Experiment")
    basis = transfer.handoff(s)["method_basis"]
    assert basis["specialist"]["method_id"] == first["specialist"]
    assert basis["confirmation"]["counterexample"] == "Constant"
    s.update(stage="Intervention", directions=[{"route": "R1"}])
    s["routes"].append({"id": "R2", "hypothesis": "H2", "methods": [], **reroute})
    assert transfer.active_bundle(s)["id"] == "R1"
    assert transfer.handoff(s)["method_basis"] == basis


def test_route_reserves_unique_baseline_when_specialist_has_two_choices():
    s = research()
    a, _b, c, d = choices(s, Sources())
    rival = a.model_copy(update={"role": "baseline"})
    selected, _ = cycle.choose(s, [a, rival, c, d])
    assert selected == {
        "specialist": d.method,
        "baseline": a.method,
        "confirmation": c.method,
    }
    s.update(stage="Method Router", routes=[{"id": "R1"}])
    assert transfer.active_bundle(s) is None


def test_partial_or_stale_reads_do_not_create_eligibility():
    s, kb = research(), Sources()
    (boundary,) = transfer.search(kb, s, ["U-D01-001"], contrasts=True)
    assert boundary["boundary_only"] == "U-D01-001/M-F02-001"
    assert boundary["counterexample"] == "Constant"
    assert not s["lookup"] and not s["cards"]
    transfer.search(kb, s, ["U-D01-001"])
    s["lookup"].append(["U-D01-001", "M-F02-001"])
    with pytest.raises(ValueError, match="positive relation"):
        transfer.read(kb, s, [0, 1])
    assert not s["cards"]
