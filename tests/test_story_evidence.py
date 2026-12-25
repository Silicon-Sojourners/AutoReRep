import copy
import json

import pytest

from autorerep.openlab.story_evidence import build_packet


def test_column_provenance_excludes_source_and_sample_values():
    s = study()
    s["project"]["data_note"] = "Last columns are forecasts."
    trial = s["study_results"]["trials"][0]
    trial["code"] = (
        "a = X[:, -7:].mean(1)\nprint('private')\ny = X[:, :8]\nz = X[:, labels]"
    )
    packet = build_packet(s)
    assert packet["protocol"]["input_layout"] == s["project"]["data_note"]
    assert {"array": "X", "columns": "-7:"} in packet["nodes"]["D1"]["column_slices"]
    assert "private" not in json.dumps(packet)
    assert "labels" not in json.dumps(packet)
    trial["code"] = "unfinished("
    assert "column_slices" not in build_packet(s)["nodes"]["D1"]


def study():
    return {
        "status": "completed",
        "goal": "Improve accuracy",
        "project": {"dataset": "Classification", "files": ["private.py"]},
        "grounding": {
            "observations": [
                {
                    "id": "O1",
                    "finding": "A cluster shifted.",
                    "output": "raw sample",
                    "source": "import private_module",
                }
            ]
        },
        "hypotheses": [
            {"id": "H1", "claim": "Class means drift.", "observations": ["O1"]}
        ],
        "prerequisites": [
            {
                "id": "K1",
                "hypothesis": "H1",
                "method": "M1",
                "condition": "Means move",
                "value": 2,
                "status": "unresolved",
            }
        ],
        "directions": [{"id": "D1"}, {"id": "D2"}],
        "study_results": {
            "metric": "accuracy",
            "higher": True,
            "train_count": 30,
            "test_count": 10,
            "trials": [
                {
                    "id": "D1",
                    "hypothesis": "H1",
                    "parents": ["H1"],
                    "role": "control",
                    "derivation": "Attempt the simpler alternative.",
                    "formula": "x_i^2",
                    "code": "import private_module",
                    "modules": {"private.py": "payload"},
                    "result": {
                        "baseline": 78,
                        "candidate": 81,
                        "n": 30,
                        "details": {"samples": ["raw sample"], "guard_ok": True},
                    },
                }
            ],
        },
        "evidence": [
            {
                "id": "E1",
                "direction_id": "D1",
                "kind": "performance",
                "analysis": "draft",
                "stage": "fit",
                "level": "D",
            }
        ],
        "hub": {
            "status": "closed",
            "decisions": [
                {
                    "id": "J1",
                    "trial": "D1",
                    "hypothesis": "H1",
                    "evidence": "E1",
                    "audit": {
                        "validity": "V",
                        "interval": [-1, 3],
                        "fold_gains": [1, -1],
                    },
                    "controls": [{"reference": "reference", "gain": -2}],
                    "choice": "close",
                    "rationale": "draft",
                }
            ],
        },
    }


def test_clickable_observations_to_decision_without_inventing_a_target_or_checks():
    s = study()
    before = copy.deepcopy(s)
    packet = build_packet(s)
    assert s == before
    nodes = packet["nodes"]
    assert list(nodes) == ["O1", "H1", "D1", "E1", "J1"]
    assert nodes["H1"]["observations"] == ["O1"]
    assert nodes["D1"]["role"] == "control"
    assert nodes["D1"]["proposed_formula"] == "x_i^2"
    assert nodes["D1"]["fit"]["details"] == {"guard_ok": True}
    assert nodes["J1"]["audit"]["fold_gains"] == [1, -1]
    assert nodes["J1"]["controls"] == [{"reference": "reference", "gain": -2}]
    assert not packet["selection"]["target_scored"]
    assert "value" not in packet["method_checks_not_citations"][0]


def test_corrected_review_and_scored_target_are_separate_from_fit_and_design():
    s = study()
    s["study_results"].update(
        selected="D1",
        final={"n": 10, "baseline": 70, "candidate": 80, "interval": [-2, 16]},
        implementation_review={
            "verdict": "discrepancy",
            "note": {"en": "Only one step ran."},
            "original_summary": {"en": "draft"},
        },
    )
    s["evidence"].append({"id": "I1", "stage": "target", "direction_id": "D1"})
    packet = build_packet(s)
    assert packet["selection"]["target_scored"]
    assert packet["nodes"]["I1"]["target"]["candidate"] == 80
    assert packet["nodes"]["D1"]["fit"]["candidate"] == 81
    assert packet["implementation_review"]["note"] == "Only one step ran."
    assert "draft" not in json.dumps(packet)
    s["study_results"]["selected"] = "D2"
    assert "target" not in build_packet(s)["nodes"]["I1"]


def test_failed_command_invalidates_a_recorded_check_without_mutating_the_journal():
    s = study()
    s["prerequisites"][0].update(source=1, status="confirmed")
    s["commands"] = [{"returncode": 0, "output": "Traceback (most recent call last):"}]
    check = build_packet(s)["method_checks_not_citations"][0]
    assert check["status"] == "unresolved"
    assert "value" not in check
    assert s["prerequisites"][0]["status"] == "confirmed"


def test_packet_excludes_private_fields_secrets_and_embedded_programs():
    s = study()
    s["grounding"]["observations"][0]["finding"] += (
        "\n```python\nimport private_module\n```"
    )
    s["goal"] += " api_key=" + "secret_value_for_test"
    packet = json.dumps(build_packet(s))
    for private in (
        "secret_value_for_test",
        "private.py",
        "private_module",
        "raw sample",
        "draft",
    ):
        assert private not in packet


@pytest.mark.parametrize(
    "changes", [{"status": "running"}, {"retired": True}, {"study_results": None}]
)
def test_unfinished_or_withdrawn_runs_are_excluded(changes):
    with pytest.raises(ValueError):
        build_packet({**study(), **changes})
