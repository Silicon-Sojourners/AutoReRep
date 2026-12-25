"""Offline V2 retrieval, role hand-off and numerical four-arm fit diagnostics."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from langchain.tools import tool

from autorerep.knowledge import KnowledgeBase, transfer
from autorerep.local import read_json
from autorerep.openlab import (
    cycle,
    hub_routing,
    hub_synthesis,
    inspiration,
    research_kernel,
)


class Library(KnowledgeBase):
    def _read_examples(self):
        for i, op in enumerate(("Covariance", "Slope", "Spectrum", "Gradient"), 1):
            method, unit = f"M-F0{i}-001", f"U-D0{i}-001"
            self._add(method, "method", op, f"F0{i}", "## 4. Input\npaired image", {})
            self._add(
                unit,
                "unit",
                op,
                f"D0{i}",
                f"## 4. Operation\n{op}\n"
                f"## 7. Test\nMeasure {op}\n## 13. Transfer\nStable keys",
                {"record_status": "model_reviewed_draft" if i == 4 else "formal"},
            )
            self._link(f"R{i}", unit, method, "applies", f"section {i}")
        self._link("C", "U-D04-001", "M-F01-001", "contrasts", "covariance rank")


@pytest.fixture
def agent(tmp_path):
    state = {
        "kernel_version": 2,
        "active_hypothesis": "H1",
        "stage": "Method Router",
        "hub": {"decisions": []},
        "prerequisites": [],
        "routes": [],
        "evidence": [],
        "cards": {},
        "hypotheses": [
            {
                "id": "H1",
                "claim": "Covariance",
                "prediction": "rank",
                "site": "z",
                "estimand": "spectrum",
                "observations": ["O1"],
                "falsifier": "gradient",
            }
        ],
        "grounding": {
            "version": 1,
            "data": {"relations": ["paired"]},
            "observations": [
                {
                    "id": "O1",
                    "command": 1,
                    "output": "paired",
                    "sites": ["z"],
                    "finding": "slope",
                }
            ],
        },
        "commands": [{"returncode": 0, "output": "paired"}],
    }
    kb = Library()
    state["lookup"] = [[f"U-D0{i}-001", f"M-F0{i}-001"] for i in range(1, 5)]
    transfer.read(kb, state, [0, 1, 2, 3])
    return SimpleNamespace(
        kb=kb, s=state, base=tmp_path, root=tmp_path, file_tools=list
    )


def args():
    return {
        "methods": [
            {
                "index": i,
                "role": role,
                "support": "O1",
                "fit": 3,
                "cost": 1,
                "level": "F",
                "status": "confirmed",
                "reason": "paired",
                "transfer": {
                    "correspondence": "direct",
                    "operation": op,
                    "failure_mode": failure,
                    "premise": "paired",
                    "relation": "paired",
                    "prediction": "known sign",
                    "required_controls": [1],
                },
            }
            for i, (role, op, failure) in enumerate(
                zip(
                    transfer.ROLES,
                    ["map covariance", "scale pair", "rotate eigenspace"],
                    ["outliers", "low norm", "multiplicity"],
                    strict=True,
                )
            )
        ],
        "controls": [
            {
                "arm_a": "left mask",
                "arm_b": "right mask",
                "mechanism": "matched_intensity",
                "zero_under_claim": "exchangeable",
                "sensitivity": "asymmetric location",
            }
        ],
        "rationale": "Paired response",
    }


def test_automatic_retrieval_scoped_to_fit_premises(agent):
    s = agent.s
    s["cards"].clear()
    cycle.available(agent, [])
    original = s["hub"]["retrieval"]
    assert original["coverage"]["units"] == 4 and original["objections"]
    assert all(c["process"].startswith("Measure") for c in original["candidates"])
    assert not s["cards"]
    cycle.available(agent, [])
    assert s["hub"]["retrieval"] is original
    s["prerequisites"].append(
        {"id": "K1", "method": "M-F01-001", "hypothesis": "H1", "status": "falsified"}
    )
    cycle.available(agent, [])
    now = s["hub"]["retrieval"]
    assert "M-F01-001" in now["excluded_by_premise"]
    assert all("M-F01-001" not in c["key"] for c in now["candidates"])
    assert inspiration.search(agent.kb, s, ["M-F01-001"])[0][0] == 0
    s["hypotheses"].append(dict(s["hypotheses"][0], id="H2"))
    s["active_hypothesis"] = "H2"
    cycle.available(agent, [])
    assert s["hub"]["retrieval"]["excluded_by_premise"] == []
    q = {
        "id": "Q2",
        "hypothesis": "H2",
        "rival": "H1",
        "version": 1,
        "question": "Gradient differences",
        "result": {"observed": "higher", "consistent_with": "H1"},
    }
    s["inquiry_log"] = {"comparisons": [q]}
    cycle.available(agent, [])
    assert s["hub"]["retrieval"]["revision"][-1] == "Q2"
    assert any(c["why"] == "Q2" for c in s["hub"]["retrieval"]["candidates"])


def test_panel_and_fit_routers_share_identical_operational_plan(agent):
    p = args()
    s = agent.s
    p["methods"][0]["transfer"]["required_controls"] = [2]
    p["methods"][1]["transfer"]["required_controls"] = []
    p["controls"].append(dict(p["controls"][0], arm_a="top mask", arm_b="bottom mask"))
    s["grounding"]["observations"][0].update(
        status="observed", artifact="probe", output=""
    )
    s["commands"][0]["output"] = ""
    bundle = hub_routing.tools(agent)[1].invoke(p)
    assert bundle["eligible"] and len(bundle["controls"]) == 2
    route = s["routes"].pop()
    assert [r["controls"] for r in route["methods"]] == [1, 0, 1]
    for method in p["methods"]:
        uid, mid = s["lookup"][method.pop("index")]
        method.update(unit=uid, method=mid, controls=100, diagnostics=100)
    cycle._panel_tools(agent)[0].invoke(p)
    assert s["routes"] == [route]
    assert (
        transfer.handoff(s)["method_basis"]["specialist"]["transfer"]["operation"]
        == "map covariance"
    )
    s["commands"][0]["returncode"] = 1
    assert not hub_routing.snapshot(s)["eligible"]
    assert bundle["eligible"]


@pytest.mark.parametrize(
    "failure",
    ["proxy", "unmeasured", "alias", "common_error", "draft", "missing", "numeric"],
)
def test_descriptive_routes_remain_explorable_without_granting_f(agent, failure):
    p = args()
    specialist, _, confirmation = p["methods"]
    if failure == "alias":
        confirmation["transfer"]["operation"] = "  Map   Covariance"
    if failure == "proxy":
        specialist["transfer"]["correspondence"] = "proxy"
    if failure == "common_error":
        confirmation["transfer"]["failure_mode"] = specialist["transfer"][
            "failure_mode"
        ]
    if failure == "unmeasured":
        specialist["transfer"]["relation"] = "not grounded"
    if failure == "draft":
        specialist["index"] = 3
    if failure == "missing":
        specialist.pop("transfer")
    if failure == "numeric":
        specialist["transfer"]["premise_kind"] = "quantitative"
    bundle = hub_routing.tools(agent)[1].invoke(p)
    assert not bundle["eligible"] and bundle["id"] == "R1"
    assert any("limitations" in x for x in bundle["transfer"].values())
    assert not agent.s["evidence"]


def test_alternative_breaks_collision_and_obsolete_controls_are_removed(agent):
    s = agent.s
    p = args()
    chosen = deepcopy(p["methods"][2])
    chosen.update(index=3, cost=5, support="K1")
    p["methods"][2]["transfer"]["failure_mode"] = "outliers"
    p["methods"][2]["transfer"]["required_controls"] = [2]
    p["methods"].append(chosen)
    p["controls"].append(dict(p["controls"][0], arm_a="top mask"))
    s["commands"].append({"returncode": 0, "output": ""})
    s["prerequisites"].append(
        {
            "id": "K1",
            "method": "M-F04-001",
            "hypothesis": "H1",
            "status": "confirmed",
            "source": 2,
            "minimum": 0,
            "maximum": 2,
            "value": 1,
            "readout": {"site": "z", "use_npz": True},
        }
    )
    bundle = hub_routing.tools(agent)[1].invoke(p)
    assert bundle["eligible"] and len(bundle["controls"]) == 1
    assert bundle["confirmation"] == "M-F04-001"
    assert not s["routes"][-1]["methods"][-1]["dominated"]
    assert bundle["transfer"]["confirmation"]["source_status"] == "model_reviewed_draft"
    assert bundle["transfer"]["confirmation"]["measured_premise"]["value"] == 1
    s["prerequisites"][0]["readout"]["site"] = "other"
    assert not hub_routing.snapshot(s)["eligible"]


def combination():
    return {
        "a": 0,
        "b": 1,
        "a_only": "centered",
        "b_only": "scaled",
        "joint": "interaction beyond sum",
        "falsifier": "no extra effect",
        "scope": "fit groups",
        "metric": "scaled units",
        "direction": "positive",
        "minimum": 0.1,
    }


@pytest.mark.parametrize("mode", ["benchmark", "study_results", "panels"])
def test_branch_bound_synthesis_survives_the_router_handoff(agent, mode):
    s = agent.s
    s["project"] = {}
    agent.active = {"turns": []}
    if mode != "panels":
        s[mode] = {"trials": []}

    @tool
    def shell(command: str):
        """Not expected to run at design time."""
        raise AssertionError

    def names():
        options = research_kernel.research_tools(agent, cycle.available(agent, [shell]))
        return {t.name: t for t in options}

    tools = names()
    assert "route_methods" in tools and "check_synthesis" not in tools
    if mode == "panels":
        p = args()
        for method in p["methods"]:
            uid, mid = s["lookup"][method.pop("index")]
            method.update(unit=uid, method=mid, controls=1, diagnostics=1)
        tools["route_methods"].invoke(dict(p, synthesis=combination()))
    else:
        # Free exploratory pair, no F route or artificial third method required.
        test = {
            "derivation": "center then scale",
            "rival": "magnitude",
            "falsifier": "no effect",
            "synthesis": combination(),
        }
        if mode == "study_results":
            tools["design_experiment"].invoke(
                dict(test, indices=[0, 1], limitation="no formal panel")
            )
        else:
            tools["plan_comparison"].invoke(dict(test, cards=list(s["cards"])[:2]))
    assert "check_synthesis" in names()
    s["project"]["holdout_used"] = True
    assert "check_synthesis" not in names()


@pytest.mark.parametrize(
    "mode", ["mean", "ratio_of_sums", "misaligned", "additive", "reversal"]
)
def test_joint_design_cannot_claim_synergy_from_the_best_arm_alone(agent, mode):
    s = agent.s
    (agent.base / "private").mkdir()
    np.save(agent.base / "private/fit_groups.npy", ["first", "second"])
    proposal = combination()
    if mode == "ratio_of_sums":
        proposal["reduction"] = mode
    p = dict(args(), synthesis=proposal)
    hub_routing.tools(agent)[1].invoke(p)
    s["stage"] = "Experiment"

    @tool
    def shell(command: str):
        """Supply paired observations at a simulated sandbox boundary."""
        protocol = read_json(agent.base / "J1/protocol.json")
        assert protocol["synthesis"]["minimum"] == 0.1 and "source" not in protocol
        output = command.split("/work/")[1].splitlines()[0]
        rows = np.repeat([[0], [1]], 4, axis=1)
        values = np.array([[1, 2, 3, 4], [2, 3, 4, 6]], dtype=float)
        if mode == "misaligned":
            rows[:, 1] = [1, 0]
        if mode == "additive":
            values[1, 3] = 5
        if mode == "reversal":
            values[1, 3] = 4
        if mode == "ratio_of_sums":
            values = np.stack([values, np.array([[1] * 4, [2] * 4])], axis=2)
        np.savez(agent.root / output, values=values, rows=rows)
        return {"output": "", "command_id": 2, "returncode": 0}

    row = hub_synthesis.check_tool(agent, [shell]).invoke({"command": "fit"})
    assert not s["evidence"] and not s["hub"]["decisions"]
    assert row == s["hub"]["syntheses"][-1]
    if mode == "misaligned":
        assert "error" in row and "measurement" not in row
    else:
        result = hub_synthesis.assess(agent.base / "J1")
        assert result == row["measurement"]
        assert result["interaction"] == pytest.approx(
            {"mean": 0.5, "ratio_of_sums": 1 / 3, "additive": 0.0, "reversal": -0.5}[
                mode
            ]
        )
        assert result["prediction_met"] == (mode in {"mean", "ratio_of_sums"})
        assert not result["robust_to_one_group"]
    s["active_hypothesis"] = "H2"
    assert hub_synthesis.check_tool(agent, [shell]) is None
