"""Exercise a derived selector error, measured repair and host replay in CPU PyTorch.

Run with AUTOREREP_TEST_SLOW=1 and the project's existing Docker image.
The fixture uses generated training tensors only and does not spend GPU time.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import derivation, equation_checks, fit_inquiry, repoexec
from tools.audit_prospective import _implementation


def _program(condition):
    return derivation.program(
        [],
        "None",
        [
            "scores=h.softmax(-1)",
            "top=scores.topk(2,dim=-1)",
            "gap=top.values[:,0]-top.values[:,1]",
            "winner=top.indices[:,0]",
            "runner=top.indices[:,1]",
            f"target=torch.where({condition}, winner, runner)",
            "axis=F.one_hot(target,h.shape[1])-F.one_hot(winner,h.shape[1])",
        ],
        "0.2*h.norm(dim=1,keepdim=True)*F.normalize(axis.float(),dim=1)",
    )


def _measure(programs):
    runtime = (
        Path(fit_inquiry.__file__)
        .with_name("operator_runtime.py")
        .read_text(encoding="utf8")
    )
    script = (
        runtime
        + """
import json
from types import SimpleNamespace
torch.set_num_threads(1)
model=torch.nn.Sequential(torch.nn.Identity(), torch.nn.Softmax(dim=1))
def predict(m,x):
    return m(torch.tensor(x,dtype=torch.float32)).numpy()
support=np.eye(3,dtype=np.float32)
X=np.array([[3,0,-1],[1,.95,.5],[.9,0,1],[-1,.1,2],[.7,.85,.4],[.1,4,0]],np.float32)
record={"baseline":predict(model,X).tolist()}
"""
    )
    for key, source in programs.items():
        script += (
            source
            + f"""
program=SimpleNamespace(fit_operator=fit_operator,displacement=displacement)
run=intervention(model,predict,program,'0',support,np.arange(3),3,7)
with torch.no_grad():
    result,g=run(X)
record[{key!r}]=[result.tolist(),g.tolist()]
"""
        )
    script += "\nprint(json.dumps(record))\n"
    cp = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--entrypoint=python",
            repoexec.PROJECT_IMAGE,
            "-B",
            "-",
        ],
        input=script.encode(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=90,
    )
    return json.loads(cp.stdout)


@pytest.mark.skipif(
    os.getenv("AUTOREREP_TEST_SLOW") != "1",
    reason="requires the project CPU PyTorch image",
)
def test_repair_against_observed_rows(tmp_path):
    programs = {"D1": _program("winner == runner"), "D2": _program("gap >= 0.25")}
    result = _measure(programs)
    base = np.array(result["baseline"])
    desired = (np.sort(base, axis=1)[:, -1] - np.sort(base, axis=1)[:, -2]) < 0.25
    assert desired.tolist() == [False, True, True, False, True, False]
    declared = equation_checks.constraints("gap < 0.25", [0.19999, 0.20001])
    previous = None
    for key, src in programs.items():
        folder = tmp_path / key
        folder.mkdir()
        (folder / "candidate.py").write_text(src, encoding="utf8")
        spec = derivation.record(
            src,
            site="0",
            cards=["A"],
            origin=["target"],
            prior=previous["formal"] if previous else None,
        )
        row = {
            "id": key,
            "parent": previous["id"] if previous else "",
            "site": "0",
            "formal": spec,
            "cards": ["A"],
            "operator": {"prediction": {"constraints": declared}},
        }
        save_json(folder / "prediction.json", row)
        candidate, geometry = map(np.array, result[key])
        pairs = {"baseline": base, "candidate": candidate}
        np.savez(folder / "paired.npz", **pairs)
        np.savez(folder / "operator.npz", geometry=geometry)
        evidence = equation_checks.evidence(spec, declared, folder, previous)
        row["consistency"] = {
            "observed": fit_inquiry.measurement_audit(folder),
            "rules": [],
            "implementation": evidence,
        }
        save_json(folder / "result.json", row)
        derivation.verify(tmp_path, row)
        assert _implementation(folder, pairs, row, previous) == evidence
        rule, scale = evidence["checks"]
        print(
            key,
            "active",
            row["consistency"]["observed"]["nonzero_displacements"],
            "mask deviations",
            rule["violations"],
            "scale deviations",
            scale["violations"],
        )
        assert scale["verdict"] == "observed"
        if key == "D1":
            assert evidence["findings"][0]["kind"] == "selector_identity"
            assert rule["extra"] == 3 and rule["missing"] == 0
            assert np.all(geometry[:, 1] > 0)
        else:
            assert not evidence["findings"]
            assert np.array_equal(geometry[:, 1] > 0, desired)
            assert np.allclose(candidate[~desired], base[~desired])
            assert (candidate[desired].argmax(1) != base[desired].argmax(1)).all()
            assert evidence["retest"]["checks"] == [
                {
                    "rule": "activity_rule",
                    "before": 3,
                    "after": 0,
                    "verdict": "observed",
                }
            ]
        previous = row
