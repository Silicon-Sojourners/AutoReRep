"""Route on grounded measurements. Simulate only the offline command transport."""

import json
from types import SimpleNamespace

import pytest
from langchain.tools import tool

from autorerep.knowledge import KnowledgeBase, transfer
from autorerep.local import read_json
from autorerep.openlab.hub_routing import snapshot, suggestions, tools


@pytest.fixture
def agent(tmp_path):
    kb = KnowledgeBase()
    sources = {e["target"]: e["source"] for e in kb.graph()["edges"] if e["executable"]}
    obs = {"id": "O1", "command": 1, "output": "embedding 32x6", "sites": ["embedding"]}
    s = {
        "stage": "Method Router",
        "active_hypothesis": "H1",
        "routes": [],
        "prerequisites": [],
        "grounding": {"version": 1, "observations": [obs]},
        "cards": {},
        "hypotheses": [{"id": "H1", "site": "embedding"}],
        "commands": [{"returncode": 0, "output": obs["output"]}],
        "lookup": [[u, m] for m, u in sources.items()],
    }
    transfer.read(kb, s, [0, 1, 2, 3])

    @tool
    def shell(command: str):
        """Return a simulated shell receipt after checking the persisted protocol."""
        k = read_json(tmp_path / f"K{1 + len(s['prerequisites'])}" / "protocol.json")
        assert "value" not in k and k["command"] == command
        output = "Traceback (most recent call last):\n0" if command == "broken" else "6"
        if command.startswith("{"):
            output = command
        cmd = {"command": command, "output": output, "returncode": 0}
        s["commands"].append(cmd)
        return dict(command_id=len(s["commands"]), **cmd)

    a = SimpleNamespace(s=s, base=tmp_path, file_tools=lambda: [shell])
    a.pilot, a.router = tools(a)
    return a


@pytest.mark.parametrize(
    "text,status",
    [
        ('{"statistic": 6.4}', "confirmed"),
        ('{"statistic": 22}', "falsified"),
        ('{"statistic": true}', "unresolved"),
        ('{"statistic": 6, "statistic": 7}', "unresolved"),
        ('{"statistic": 6, "loss": 1}', "unresolved"),
    ],
)
def test_predeclared_statistic_has_one_unambiguous_value(agent, text, status):
    receipt = agent.pilot.invoke(
        dict(
            method=agent.s["lookup"][0][1],
            condition="width",
            minimum=4,
            maximum=8,
            command=text,
        )
    )
    assert receipt["status"] == status


def plan():
    methods = [
        {
            "index": i,
            "role": role,
            "support": "O1",
            "reason": "Uses observed features",
            "fit": 2,
            "cost": 1,
            "level": "F",
            "status": "confirmed",
        }
        for i, role in enumerate(transfer.ROLES)
    ]
    null = {
        "arm_a": "sample at +d",
        "arm_b": "sample at -d",
        "mechanism": "matched_intensity",
        "zero_under_claim": "Symmetric margins",
        "sensitivity": "Local slope",
    }
    return {
        "methods": methods,
        "controls": [null],
        "rationale": "Same prediction under distinct assumptions",
    }


def test_binding_is_explicit_ranked_and_frozen(agent):
    s, p = agent.s, plan()
    assert not snapshot(s)["eligible"]
    p["methods"].reverse()
    p["methods"].append(dict(p["methods"][2], index=3, fit=1, cost=3))
    chosen = agent.router.invoke(p)
    assert chosen["eligible"] and chosen["units"] == list(s["cards"])[:3]
    assert "sample at -d" in chosen["controls"][0]
    pool = s["routes"][0]["methods"]
    assert all(c["relation_id"] and c["command"] == 1 for c in pool)
    assert pool[-1]["dominated"]
    assert s["stage"] == "Method Router"
    saved = json.loads(json.dumps(chosen))
    s["routes"][0]["paired_nulls"][0]["arm_a"] = "another arm"
    assert chosen == saved
    s["active_hypothesis"] = "H2"
    assert not snapshot(s)["eligible"]
    s["active_hypothesis"] = "H1"
    s["grounding"]["version"] += 1
    assert not snapshot(s)["eligible"]


@pytest.mark.parametrize(
    "problem",
    [
        "unread",
        "duplicate",
        "off-site",
        "invented",
        "failed",
        "output",
        "unresolved",
        "null",
        "reverse",
    ],
)
def test_false_support_never_creates_route(agent, problem):
    s, p = agent.s, plan()
    m = p["methods"][0]
    a = p["controls"][0]
    if problem == "unread":
        m["index"] = 4
    if problem == "duplicate":
        m["index"] = 1
    if problem == "off-site":
        s["hypotheses"][0]["site"] = "other"
    if problem == "invented":
        m["support"] = "my inference"
    if problem == "failed":
        s["commands"][0]["returncode"] = 1
    if problem == "output":
        s["commands"][0]["output"] = "different"
    if problem == "unresolved":
        m["status"] = "unresolved"
    if problem == "null":
        a["arm_a"] = a["arm_b"]
    if problem == "reverse":
        p["controls"].append(dict(a, arm_a=a["arm_b"], arm_b=a["arm_a"]))
    with pytest.raises(ValueError):
        agent.router.invoke(p)
    assert not s["routes"] and not snapshot(s)["eligible"]


def test_analogy_remains_available_for_design_only(agent):
    p = plan()
    p["methods"][0]["status"] = "analogy"
    result = agent.router.invoke(p)
    assert not result["eligible"] and len(result["units"]) == 3
    assert agent.s["routes"][0]["methods"][0]["level"] == "D"


def test_only_matched_predeclared_pilots_resolve_pending_conditions(agent):
    s, p = agent.s, plan()
    args = {
        "method": s["lookup"][0][1],
        "condition": "dimension",
        "command": "broken",
        "minimum": 4,
        "maximum": 8,
    }
    assert agent.pilot.invoke(args)["status"] == "unresolved"
    with pytest.raises(ValueError, match="unresolved"):
        agent.router.invoke(p)
    repaired = agent.pilot.invoke(
        dict(args, command="width", retry_of="K1", maximum=99)
    )
    assert repaired["maximum"] == 8 and repaired["status"] == "confirmed"
    p["methods"][1]["support"] = "K2"
    with pytest.raises(ValueError):
        agent.router.invoke(p)
    p["methods"][1]["support"] = "O1"
    p["methods"][0]["support"] = "K2"
    frozen = agent.router.invoke(p)
    assert frozen["eligible"]
    agent.pilot.invoke(
        dict(args, command="width", condition="another condition", maximum=5)
    )
    assert not snapshot(s)["eligible"] and frozen["eligible"]
    excluded = suggestions(s)["cards"][0]
    assert not excluded["O"] and not excluded["K"]
    assert "falsified" in excluded["issues"][0]
    p["methods"][0]["support"] = "O1"
    with pytest.raises(ValueError, match="falsified"):
        agent.router.invoke(p)
    p["methods"].append(dict(p["methods"][0], index=3))
    assert agent.router.invoke(p)["specialist"] == s["lookup"][3][1]


def test_citation_map_separates_independent_methods_and_measured_sites(agent):
    s = agent.s
    assert suggestions({}) == {}
    first = next(iter(s["cards"].values()))
    s["cards"]["second-unit/" + first["method_id"]] = dict(
        first, index=15, unit_id="second-unit"
    )
    s["grounding"]["observations"].append(
        dict(s["grounding"]["observations"][0], id="O2", sites=["elsewhere"])
    )
    args = {
        "method": first["method_id"],
        "condition": "dimension",
        "command": "width",
        "minimum": 4,
        "maximum": 8,
    }
    agent.pilot.invoke(args)
    result = suggestions(s)
    assert len(result["cards"]) == 5 and result["distinct_methods"] == 4
    assert all(card["O"] == ["O1"] for card in result["cards"])
    assert [card["index"] for card in result["cards"] if card["K"] == ["K1"]] == [0, 15]
    s["active_hypothesis"] = "H2"
    s["hypotheses"].append({"id": "H2", "site": "elsewhere"})
    assert all(not c["K"] and c["O"] == ["O2"] for c in suggestions(s)["cards"])


def test_rejected_route_retains_role_specific_repair_information(agent):
    s, p = agent.s, plan()
    s["hub"] = {"decisions": []}
    agent.pilot.invoke(
        {
            "method": s["lookup"][0][1],
            "condition": "dimension",
            "command": "broken",
            "minimum": 4,
            "maximum": 8,
        }
    )
    p["methods"][1]["support"] = "K1"
    with pytest.raises(ValueError) as error:
        agent.router.invoke(p)
    text = str(error.value)
    assert (
        "print(float(stat))" in text and "print(float(stat))" in agent.pilot.description
    )
    assert all(role in text for role in transfer.ROLES)
    assert "O1" in text and "retry_of" in text
    assert not s["routes"] and not s["hub"]["decisions"]
    attempt = s["hub"]["route_attempts"][0]
    assert attempt["hypothesis"] == "H1" and attempt["site"] == "embedding"
    specialist, baseline, _ = attempt["roles"]
    assert not specialist["O"] and not specialist["K"]
    assert "unresolved" in specialist["issues"][0]
    assert (
        baseline["O"] == ["O1"] and baseline["requested"] == "K1" and not baseline["K"]
    )
