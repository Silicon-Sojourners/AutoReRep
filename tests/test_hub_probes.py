"""V2 fit instruments, including optional real CPU PyTorch on the local sandbox."""

import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
from langchain.tools import tool

from autorerep.local import read_json
from autorerep.openlab import cycle, hub_probes, repo_files, repoexec


@pytest.fixture
def agent(tmp_path):
    (tmp_path / "explore").mkdir()
    (tmp_path / "work").mkdir()
    np.savez(
        tmp_path / "explore/fit.npz",
        X=np.arange(6).reshape(3, 2),
        y=np.arange(3),
        groups=[0, 0, 1],
    )
    state = {
        "kernel_version": 2,
        "active_hypothesis": "H1",
        "stage": "Exploration",
        "project": {},
        "current": "H1",
        "prerequisites": [],
        "commands": [],
        "cards": {"U1/M1": {"method_id": "M1"}},
        "hypotheses": [],
        "grounding": {
            "version": 1,
            "model": {"sites": ["x"], "modifiable": []},
            "observations": [{"id": "O1", "sites": ["x"]}],
        },
    }
    return SimpleNamespace(
        base=tmp_path,
        root=tmp_path / "work",
        s=state,
        resources=lambda: {"image": repoexec.PROJECT_IMAGE, "gpu": False},
    )


def instruments(agent, readings):
    state = agent.s
    responses = iter(readings)

    @tool
    def shell(command: str):
        """Stub only for offline host-side tests."""
        raw = next(responses)
        if isinstance(raw, dict):
            file = re.search(r"ARR_PROBE=/work/(\w+\.npz)", command)[1]
            np.savez(agent.root / file, **raw)
            raw = "saved"
        result = {"returncode": 0, "output": raw, "command": command}
        state["commands"].append(result)
        return {**result, "command_id": len(state["commands"])}

    tools = cycle.available(agent, [shell])
    _, _, k = cycle._discovery_tools(agent, [shell])
    return k, next(t for t in tools if t.name == "observe_site")


def premise(**kw):
    return {
        "command": "python probe.py",
        "method": "U1/M1",
        "condition": "average error",
        "minimum": 0,
        "maximum": 1,
        **kw,
    }


@pytest.mark.parametrize(
    "output,expected",
    [
        ("RESULT 0.5", "confirmed"),
        ('{"statistic":0.3,"other":-3}', "confirmed"),
        ('{"statistic":true}', "unresolved"),
        ('{"statistic":1,"statistic":2}', "unresolved"),
        ("Traceback (most recent call last):\n0.4", "unresolved"),
        ("nan", "unresolved"),
        ("0.3 1.9", "unresolved"),
        ("2.0", "falsified"),
    ],
)
def test_scalar_replay(agent, output, expected):
    k, _ = instruments(agent, [output])
    row = k.invoke(premise())
    assert row["status"] == expected
    assert row == hub_probes.assess_premise(agent.base / "K1")
    assert read_json(agent.base / "K1/protocol.json")["status"] == "unresolved"
    assert len(agent.s["commands"]) == 1
    json.dumps(row, allow_nan=False)


def test_unresolved_retry_preserves_registered_readout_and_bounds(agent):
    tool, _ = instruments(
        agent, ['{"other":0.1}', '{"cost":[0.25,1.25], "reported":1.25}']
    )
    first = tool.invoke(premise(readout={"field": "cost", "reduction": "mean"}))
    assert first["execution"] == "ok" and first["reading"] == "invalid"
    repaired = tool.invoke(
        premise(
            retry_of="K1", condition="cheat", maximum=0.1, readout={"field": "other"}
        )
    )
    assert repaired["status"] == "confirmed" and repaired["value"] == 0.75
    assert repaired["reported_discrepancy"] == {"reported": 1.25, "host": 0.75}
    assert (
        repaired["condition"] == first["condition"]
        and repaired["readout"] == first["readout"]
    )
    assert not list(cycle.prerequisite_issues(agent.s))
    repaired["readout"]["site"] = "another"
    assert list(cycle.prerequisite_issues(agent.s))


def test_oracle_and_tautological_bounds_are_diagnoses_only(agent):
    tool, _ = instruments(agent, ["0.8", "0.6", "True"])
    for spec in [{"oracle": True}, {"domain": "probability"}, {"domain": "boolean"}]:
        k = tool.invoke(premise(readout=spec))
        assert k["status"] == "unresolved" and k["reading"] == "ok"


def test_group_matrix_reduction_and_direction_discrepancy(agent):
    tool, _ = instruments(
        agent,
        [
            {"statistic": [0, 0, 2], "groups": [10, 10, 11]},
            {"statistic": np.diag([3.0, 4.0])},
            {"statistic": [2.5, 3.5], "minus": [1.5, 2.5], "predicted": [-1.0, 1.0]},
            {"statistic": [1, 2], "predicted": [[1, 2]]},
        ],
    )
    group, matrix, sign, wrong_shape = (
        tool.invoke(premise(readout={"use_npz": True, **readout}))
        for readout in [
            {"reduction": "group_mean"},
            {"reduction": "spectral_norm"},
            {"check": "local_error", "reduction": "max_abs", "step": 0.5},
            {"check": "formula_error", "reduction": "mean"},
        ]
    )
    assert group["value"] == 1 and matrix["value"] == 4
    assert (
        sign["opposite_signs"] == 1
        and sign["status"] == "falsified"
        and sign["value"] == 2
    )
    assert wrong_shape["status"] == "unresolved"
    assert sign == hub_probes.assess_premise(agent.base / "K3")
    assert not list(agent.root.iterdir())


def observe(**kw):
    return {
        "site": "x",
        "question": "Activation magnitude",
        "unit": "activation",
        "axes": ["row", "feature"],
        "preprocessing": "raw",
        "setup": "pass",
        **kw,
    }


def test_site_pairs_require_ordered_keys_and_same_preprocessing(agent):
    raw = {"values": np.ones((2, 2)), "keys": [0, 2]}
    _, tool = instruments(
        agent,
        [
            raw,
            {**raw, "values": np.zeros((2, 2))},
            {**raw, "keys": [2, 0]},
            raw,
            {**raw, "keys": [0, 3]},
        ],
    )
    original = agent.s["grounding"]
    first = tool.invoke(observe())
    assert first["id"] == "O2" and first["value"] == 1
    second = tool.invoke(observe(paired_to="O2"))
    assert second["paired_mean_difference"] == -1
    assert tool.invoke(observe(paired_to="O2"))["status"] == "unresolved"
    assert (
        tool.invoke(observe(paired_to="O2", preprocessing="changed"))["status"]
        == "unresolved"
    )
    assert tool.invoke(observe())["status"] == "unresolved"
    assert (
        len(original["observations"]) == 1
        and len(agent.s["grounding"]["observations"]) == 3
    )
    agent.s["study_results"] = {"metric": "top1"}
    with pytest.raises(ValueError, match="Frozen"):
        tool.invoke(observe(observation_type="torch"))


@pytest.mark.parametrize("changed", ["traced", "noop"])
def test_instrumentation_and_noop_cannot_change_endpoint(agent, changed):
    reading = {
        "keys": [0, 2],
        "values": np.ones((2, 2)),
        "plain": [0.0, 1.0],
        "traced": [0.0, 1.0],
        "noop": [0.0, 1.0],
        "calls": 1,
        "endpoints": [0],
    }
    reading[changed][1] = 0.0
    _, tool = instruments(agent, [reading])
    result = tool.invoke(observe(site="block", observation_type="torch"))
    assert result["status"] == "unresolved" and "changed" in result["error"]
    assert agent.s["grounding"]["model"]["sites"] == ["x"]


@pytest.mark.skipif(
    os.getenv("ARR_RUN_TORCH_PROBES") != "1", reason="Opt-in local Docker Torch smoke"
)
def test_torch_shared_layer_and_disconnected_branch(agent):
    tools = cycle.available(agent, repo_files.file_tools(agent))
    tool = next(t for t in tools if t.name == "observe_site")
    setup = """
import torch
import numpy as np
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=torch.nn.ReLU()
        self.ignored=torch.nn.ReLU()
    def forward(self,x):
        self.ignored(x)
        a=self.shared(x)
        b=self.shared(x+2)
        return {'skip': x, 'result': a+b}
model=Model().eval()
keys=[0,2]
args=(torch.tensor(np.load('/data/fit.npz')['X'][keys],dtype=torch.float32),)
"""

    def run(site, call, paired_to=""):
        return tool.invoke(
            observe(
                setup=setup,
                observation_type="torch",
                site=site,
                call=call,
                paired_to=paired_to,
            )
        )

    a = run("shared", 1)
    assert a["status"] == "observed", a
    assert a["endpoints"] == [1] and a["calls"] == 2 and a["unchanged"] and a["noop"]
    b = run("shared", 2, a["id"])
    assert b["status"] == "observed", b
    assert b["paired_mean_difference"] == 2
    ignored = run("ignored", 1)
    assert (
        ignored["status"] == "unresolved" and "No tensor data path" in ignored["error"]
    )
    assert agent.s["grounding"]["model"]["modifiable"] == []
