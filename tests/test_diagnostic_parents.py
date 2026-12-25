"""Fit diagnostics trace hypothesis revisions without conferring formal authority."""

from types import SimpleNamespace

import pytest

from autorerep.openlab import cycle


def study():
    return {
        "stage": "Exploration",
        "grounding": {
            "model": {"sites": ["encoder"]},
            "observations": [{"id": "O1", "sites": ["encoder"]}],
        },
        "hypotheses": [{"id": "H1"}],
        "evidence": [],
        "route": [{"id": "memo"}],
        "prerequisites": [{"id": "K1"}],
        "benchmark": {
            "inquiry": {
                "trials": [
                    {"id": "D1", "interpretation": "The first gain was unstable."},
                    {"id": "D2", "interpretation": "The second control failed."},
                    {"id": "D3", "interpretation": "  "},
                    {"id": "D4"},
                ]
            }
        },
    }


def invoke(state, parents, observations=("O1",)):
    tools = {t.name: t for t in cycle.available(SimpleNamespace(s=state), [])}
    hypothesis = {
        "claim": "Only the rare group shifts.",
        "estimand": "change in accuracy",
        "site": "encoder",
        "prediction": "positive on rare examples",
        "falsifier": "no change",
        "observations": list(observations),
    }
    return tools["hypothesize"].invoke(
        {"hypotheses": [hypothesis], "choose_index": 0, "parents": parents}
    )


@pytest.mark.parametrize(
    ("parents", "expected"),
    [
        ([], ["D2"]),
        (["H1"], ["H1", "D2"]),
        (["H1", "D1"], ["H1", "D1", "D2"]),
        (["D2", "H1", "D2"], ["D2", "H1"]),
    ],
)
def test_revisit_keeps_interpreted_diagnostic_alongside_explicit_parents(
    parents, expected
):
    s = study()
    s["revisiting"] = "D2"
    invoke(s, parents)
    assert s["hypotheses"][-1]["parents"] == expected
    assert s["evidence"] == []
    assert "revisiting" not in s
    assert s["active_hypothesis"] == "H2"
    assert s["stage"] == "Method Router"


def test_diagnostic_parent_keeps_notes_separate_and_requires_site_observation():
    s = study()
    with pytest.raises(ValueError, match="genuine O"):
        invoke(s, ["D1"], observations=["D1"])
    invoke(s, ["D1", "memo", "K1"])
    revised = s["hypotheses"][-1]
    assert revised["parents"] == ["D1"]
    assert revised["context_ids"] == ["memo", "K1"]
    assert revised["observations"] == ["O1"]


def test_interpretation_returns_to_exploration_with_diagnostic_origin(tmp_path):
    s = study()
    s["stage"] = "Experiment"
    s["benchmark"]["inquiry"]["trials"] = [{"id": "D1", "hypothesis": "H1"}]
    agent = SimpleNamespace(s=s, base=tmp_path)
    tools = {t.name: t for t in cycle.available(agent, [])}
    tools["interpret_diagnostic"].invoke(
        {
            "interpretation": "The gain disappeared in the last fold.",
            "revision": "Reconsider the subgroup explanation.",
            "rethink_hypothesis": True,
        }
    )
    assert s["stage"] == "Exploration" and s["revisiting"] == "D1"
    invoke(s, ["H1"])
    assert s["hypotheses"][-1]["parents"] == ["H1", "D1"]


@pytest.mark.parametrize("invalid", ["D3", "D4", "D99", "P1"])
def test_unsupported_parent_never_sneaks_in_on_a_valid_revisit(invalid):
    s = study()
    s["revisiting"] = "D2"
    with pytest.raises(ValueError, match="Interpreted training diagnostics"):
        invoke(s, ["H1", invalid])
    assert s["revisiting"] == "D2"
    assert s["hypotheses"] == [{"id": "H1"}]


def test_formal_cycle_retains_only_explicit_parent_when_revisiting_a_hypothesis():
    s = study()
    s.pop("benchmark")
    s.update(revisiting="H1", evidence=[{"id": "P1"}])
    with pytest.raises(ValueError, match="earlier formal"):
        invoke(s, ["D1"])
    invoke(s, ["P1"])
    assert s["hypotheses"][-1]["parents"] == ["P1"]
