"""The router sees evidence-linked options, never selected methods or sealed outcomes."""

import json
from copy import deepcopy
from types import SimpleNamespace

from autorerep.knowledge import KnowledgeBase, transfer
from autorerep.openlab import cycle, inspiration


class Library(KnowledgeBase):
    def _read_examples(self):
        names = ["Covariance shrinkage", "Neighbor alignment", "Gradient", "Ghost"]
        for i, name in enumerate(names, 1):
            self._add(
                f"M-F0{i}-001",
                "method",
                name,
                f"F0{i}",
                "## 1. Principle\n" + name + "\n## 4. Inputs\nRows and coordinates\n"
                "## 6. Code\n"
                + ("body" * 5000)
                + "\n## 10. Counterexample\nRepeated vectors",
                {"name_en": name},
            )
        for i, text in enumerate(
            (
                "centered projection",
                "local manifold",
                "derivative",
                "rank",
                "singular covariance",
            ),
            1,
        ):
            uid = f"U-D01-00{i}"
            self._add(
                uid,
                "unit",
                f"Study {i}",
                "D01",
                f"## 4. Operation\n{text}\n## 6. Assumptions\nIndependent groups",
                {"record_status": "model_reviewed_draft" if i == 1 else "formal"},
            )
            if i < 4:
                self._link(f"R{i}", uid, f"M-F0{i}-001", "diagnoses", f"Section {i}")
        self._link("C1", "U-D01-004", "M-F01-001", "contrasts", "rank caveat")
        self._link("C2", "U-D01-001", "M-F03-001", "contrasts", "gradient caveat")
        self._link("blank", "U-D01-005", "M-F04-001", "applies", " ")


def study():
    return {
        "stage": "Experiment",
        "cards": {},
        "active_hypothesis": "H1",
        "hypotheses": [{"id": "H1", "claim": "covariance", "estimand": "sensitivity"}],
        "routes": [],
        "benchmark": {
            "inquiry": {"operator_mode": True, "executable_math": True, "trials": []}
        },
    }


def test_suggestions_preserve_source_status_and_require_explicit_read():
    kb, s = Library(), study()
    out = inspiration.suggestions(kb, s)
    assert out["hypothesis"] == "H1"
    assert {k: v for k, v in out["coverage"].items() if k != "matched_units"} == {
        "units": 5,
        "methods": 4,
        "links": 5,
        "positive_units": 3,
        "positive_methods": 3,
        "positive_links": 3,
    }
    assert out["coverage"]["matched_units"] > 0
    assert "bodybody" not in json.dumps(out)
    assert not s["cards"] and not s["routes"]
    hint = out["inspirations"][0]
    assert hint["relation_id"] == "R1"
    assert hint["status"] == "model_reviewed_draft"
    assert hint["key"] == "U-D01-001/M-F01-001"
    assert hint["premise"] == "Rows and coordinates"
    assert {b["boundary_only"] for b in out["failure_cases_only"]} >= {
        "U-D01-004/M-F01-001"
    }
    for row in out["actions_to_read"]:
        index, unit, _, method, *_ = row
        assert s["lookup"][index] == [unit, method]
        assert unit not in ("U-D01-004", "U-D01-005")
        assert not (unit == "U-D01-001" and method == "M-F03-001")
    (card,) = transfer.read(kb, s, [hint["index"]])
    assert (
        card["relation_id"] == hint["relation_id"]
        and card["operator"] == "centered projection"
    )
    assert set(s["cards"]) == {hint["key"]}


def test_router_and_experiment_tools_share_indices_only_for_new_studies():
    agent = SimpleNamespace(kb=Library(), s=study())
    q = agent.s["benchmark"]["inquiry"]
    agent.s["stage"] = "Method Router"
    cycle.available(agent, [])
    cycle.available(agent, [])
    assert q["retrieval_history"] == [q["suggestions"]]
    hint = q["suggestions"]["inspirations"][0]
    agent.s["stage"] = "Experiment"
    tools = {t.name: t for t in cycle.available(agent, [])}
    rows = tools["search_units"].invoke({"queries": ["协方差"]})
    assert rows[0][0] == hint["index"] and not agent.s["cards"]
    tools["read_units"].invoke({"indices": [rows[0][0]]})
    assert set(agent.s["cards"]) == {hint["key"]}
    legacy = SimpleNamespace(kb=agent.kb, s=study())
    legacy.s["benchmark"]["inquiry"].pop("executable_math")
    original = {t.name: t for t in cycle.available(legacy, [])}
    assert original["search_units"].invoke({"queries": ["协方差"]}) == []


def test_search_preserves_multiple_anchors_prior_use_and_lookup_indices():
    kb, s = Library(), study()
    s["benchmark"]["inquiry"]["trials"] = [{"cards": ["U-D01-001/M-F01-001"]}]
    rows = inspiration.search(kb, s, ["协方差", "neighbor", "gradient"], limit=3)
    assert [r[3] for r in rows] == ["M-F01-001", "M-F02-001", "M-F03-001"]
    assert rows[0][6:] == [1, False]
    transfer.read(kb, s, [rows[0][0]])
    (again,) = inspiration.search(kb, s, "协方差", limit=1)
    assert again[0] == rows[0][0] and again[-1]
    assert inspiration.search(kb, s, "qwertyuiop") == []
    assert inspiration.search(kb, s, [" ", ""]) == []
    assert inspiration.search(kb, s, ["covariance"], limit=0) == []


def test_exact_ids_and_explicit_contrasts_still_use_original_lookup():
    kb, s = Library(), study()
    before = deepcopy(s)
    for requests, boundary in (
        (["u-d01-004"], True),
        (["gradient"], True),
        (["m-f02-001", "projection"], False),
    ):
        result = inspiration.search(kb, s, requests, contrasts=boundary)
        assert result and result == transfer.search(
            kb, before, requests, contrasts=boundary
        )
        if boundary:
            assert s["lookup"] == [] and all("boundary_only" in row for row in result)
    assert s == before


def test_brief_uses_fit_profile_and_counterevidence_without_validation_or_test_state():
    kb, s = Library(), study()
    q = s["benchmark"]["inquiry"]
    q["profile"] = {
        "n": 12,
        "width": 30,
        "groups": 8,
        "effective_rank": 3.6,
        "rank": 9,
        "class_support": [4, 8],
        "neighbor_accuracy": 0.83,
        "permutation_mean": 0.5,
    }
    q["trials"] = [
        {
            "stats": {"harmed": 3, "stress_reversal": True},
            "operator": {
                "effect": {
                    "actual": {"changed": 0, "delta": 0.0},
                    "reverse": {"delta": 0.01},
                }
            },
        }
    ]
    other = deepcopy(s)
    other["benchmark"].update(
        test={"rank": -1, "name": "gradient"}, validation={"changed": 2}
    )
    other["benchmark"]["inquiry"]["selection"] = {"test_metric": 0.9}
    output = inspiration.suggestions(kb, s)
    assert output == inspiration.suggestions(kb, other)
    assert output["signals"][0] == "n=12, d=30: centered covariance is rank deficient"
    assert "no decision changes" in output["signals"]
    assert "a control matches or exceeds the proposal" in output["signals"]
    assert any(h["method"] == "Neighbor alignment" for h in output["inspirations"])
    assert {h["role"] for h in output["inspirations"]} >= {"primary", "complement"}


def test_unlinked_and_unnumbered_libraries_do_not_invent_premises():
    class Empty(KnowledgeBase):
        def _read_examples(self):
            pass

    assert inspiration.suggestions(Empty(), study()) == {}
    kb = KnowledgeBase()
    graph = inspiration.suggestions(kb, study(), "representation gradient")
    assert graph["coverage"]["units"] == kb.stats()["units"]
    assert all(h["premise"] == "" for h in graph["inspirations"])
