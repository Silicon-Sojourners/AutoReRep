"""Program provenance, mathematical obligations and outcome checks."""

import ast

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import derivation as d
from autorerep.openlab.fit_inquiry import measurement_audit


def code(threshold="0.1"):
    return d.program(
        [
            "centers = torch.stack([h[y==i].mean(0) for i in y.unique()])",
            "a = centers.mean(0)",
        ],
        "{'mu':a}",
        ["vec = state['mu'] - h", f"gate = vec.norm() > {threshold}"],
        "vec * gate",
    )


def test_formula_is_the_source_and_changes_refer_to_the_named_parent():
    body = code()
    meta = d.record(
        body,
        site="hidden",
        cards=["A", "B"],
        origin=["fit.centers", "limit"],
        novel=["query.gate"],
    )
    assert meta["bindings"] == {"A": "E1", "B": "limit"}
    assert meta["proposed_contributions"] == ["E5"]
    assert meta["steps"][3]["uses"] == ["h", "state"]
    for step in meta["steps"]:
        a, b = step["lines"]
        src = "\n".join(body.splitlines()[a - 1 : b]).strip()
        assert ast.unparse(ast.parse(src).body[0].value) == step["expression"]
    assert ast.dump(ast.parse(body)) == ast.dump(ast.parse(meta["program"]))
    revised = d.record(
        "# gate is always on\n" + code("0.125"), site="hidden", cards=[], prior=meta
    )
    assert revised["changed"] == ["E5"] and revised["removed"] == ["E5"]
    assert "vec.norm() > 0.125" in revised["conditions"]
    assert not any("always" in x for x in revised["conditions"])
    with pytest.raises(ValueError, match="one actual"):
        d.record(body, site="hidden", cards=["A"], origin=["return"])
    with pytest.raises(ValueError, match="per design card"):
        d.record(body, site="hidden", cards=["A", "B"], origin=["E1"])


@pytest.mark.parametrize(
    "rows",
    [
        ["a = b+1", "b = h"],
        ["h = 42"],
        ["a,b=h"],
        ["a = h; x = 3"],
        ["a = 1", "a = 2"],
        ["a = (r:=h)"],
        ["a = [z+k for k in y]"],
    ],
)
def test_fresh_names_and_order(rows):
    with pytest.raises(ValueError):
        d.program(rows, "h", [], "h")


def test_combined_reference_is_unambiguous_only_with_the_right_symbol_and_id():
    source = "def fit_operator(h,p,y,buffers):\n    z=h\n    z=z.mean(0)\n    return z\n\ndef displacement(state,h):\n    return state-h\n"

    def resolve(token):
        return d.record(source, site="block", cards=["A"], origin=[token])["bindings"][
            "A"
        ]

    assert resolve("fit.z (E2)") == resolve("E2") == "E2"
    for token in ("fit.z", "fit.z (E3)", "fit.bad (E2)"):
        with pytest.raises(ValueError, match="one actual"):
            resolve(token)


@pytest.mark.parametrize(
    "state,expected",
    [
        ("T", "T = state"),
        ("(y, T)", "T = state[1]"),
        ("{'basis':T}", "T = state['basis']"),
    ],
)
def test_show_only_exact_bindings_for_an_unresolved_fit_symbol(state, expected):
    with pytest.raises(ValueError, match="Undefined") as error:
        d.program(["T=h.mean(0)"], state, ["v=h-T+unbound"], "v")
    assert expected in str(error.value)
    assert "unbound =" not in str(error.value)
    assert expected in d.program(["T=h.mean(0)"], state, [expected, "v=h-T"], "v")


@pytest.mark.parametrize(
    "fit,state,delta,field",
    [
        (["a = ("], "a", "h", "state"),
        (["mu=h"], "state = {'mu':mu}", "h", "state"),
        ([], "h", "d = torch.zeros_like(h)", "delta"),
    ],
)
def test_invalid_equations_can_be_revised_in_the_same_tool_turn(
    fit, state, delta, field
):
    with pytest.raises(ValueError, match=f"return expression in {field}"):
        d.program(fit, state, [], delta)


def test_no_query_access_to_uncarried_symbols_or_evaluation_on_host(tmp_path):
    with pytest.raises(ValueError, match="through state"):
        d.program(["x=h.mean(0)"], "x", [], "h-x")
    path = tmp_path / "should-not-exist"
    src = d.program([], f"open({str(path)!r}, 'w')", [], "h")
    assert d.record(src, site="hidden", cards=[])["steps"][0]["symbol"] == "return"
    assert not path.exists()


def test_lexical_slice_keeps_citations_separate_from_paths_and_dynamic_control():
    program = d.program(["mu=h.mean(0)"], "mu", ["dead=state + h", "s=h.norm()"], "h/s")
    spec = d.record(program, site="layer", cards=["U/M"], origin=["query.dead"])
    links = d.dependencies(spec)
    assert spec["bindings"] == {"U/M": "E3"}
    assert links["outside_return"] == ["E1", "E2", "E3"]
    assert links["inputs"]["E5"] == ["E4"]
    spec = d.record(code(), site="layer", cards=[])
    assert d.dependencies(spec)["inputs"]["E4"] == ["E3"]
    assert not d.dependencies(spec)["outside_return"]
    control = code().replace(
        "return vec * gate", "if gate:\n        return vec\n    return h*0"
    )
    assert d.dependencies(d.record(control, site="layer", cards=[])) is None


def test_measured_counterexample_to_claim_is_distinct_from_its_source(tmp_path):
    root = tmp_path / "D1"
    root.mkdir()
    (root / "candidate.py").write_text(code(), encoding="utf8")
    formal = d.record(code(), site="hidden", cards=["U/M"], origin=["E1"], novel=["E5"])
    base = np.array([[0.6, 0.3, 0.1], [0.5, 0.25, 0.25], [0.4, 0.31, 0.29]])
    trial = np.array([[0.1, 0.2, 0.7], [0.1, 0.55, 0.35], [0.4, 0.31, 0.29]])
    np.savez(root / "paired.npz", baseline=base, candidate=trial)
    np.savez(root / "operator.npz", geometry=np.array([[1, 0.1], [1, 0.2], [1, 0]]))
    audit = measurement_audit(root)
    prediction = {"max_switch_rank": 2, "active_band": [2, 3]}
    row = {
        "id": "D1",
        "parent": "",
        "site": "hidden",
        "cards": ["U/M"],
        "formal": formal,
        "operator": {"prediction": prediction},
    }
    save_json(root / "prediction.json", row)
    rules = d.claims(audit, prediction)
    assert [(r["verdict"], r["violations"]) for r in rules] == [
        ("contradicted", 1),
        ("observed", 0),
    ]
    assert d.claims(audit, {"max_switch_rank": 3})[0]["verdict"] == "unobserved"
    assert d.claims(audit, {"active_band": [3, 3]})[0]["verdict"] == "contradicted"
    row["consistency"] = {"observed": audit, "rules": rules}
    d.verify(tmp_path, row)
    (root / "candidate.py").write_text(code("0.22"), encoding="utf8")
    with pytest.raises(ValueError):
        d.verify(tmp_path, row)
    (root / "candidate.py").write_text(code(), encoding="utf8")
    row["consistency"]["rules"][0]["violations"] = 0
    with pytest.raises(ValueError, match="behavior"):
        d.verify(tmp_path, row)
    assert (
        d.claims(
            {**audit, "switches": 0, "baseline_rank_of_new_winner": {}}, prediction
        )[0]["verdict"]
        == "unobserved"
    )


def test_conditional_masks_count_disjoint_rows_and_strict_equality(tmp_path):
    (tmp_path / "candidate.py").write_text(
        "def displacement(s,h):\n    return h * (s < 0.75) * (0.5 <= h)\n",
        encoding="utf8",
    )
    np.savez(
        tmp_path / "paired.npz",
        baseline=np.array([[0.6, 0.4], [0.75, 0.25], [0.1, 0.9]]),
    )
    np.savez(tmp_path / "operator.npz", geometry=np.array([[1, 0], [1, 1], [1, 0]]))
    masks = {v["reference"]: v for v in d.gate_contrasts(tmp_path)}
    m = masks["max(p) < 0.75"]
    assert m["expected"] == m["active"] == 1
    assert m["missing"] == m["extra"] == 1
    assert masks["0.5 <= top1(p)-top2(p)"]["expected"] == 2
    assert m["line"] == 2
    path = tmp_path / "candidate.py"
    source = "TAU = 0.75\ndef displacement(s,h):\n    return h * (s < TAU)\n"
    path.write_text(source)
    named = d.gate_contrasts(tmp_path)[0]
    assert named["reference"] == m["reference"] and named["comparison"] == "s < TAU"
    assert named["extra"] == m["extra"] and named["line"] == 3
    path.write_text(source + "TAU = 0.6\n")
    assert not d.gate_contrasts(tmp_path)
    path.write_text(source.replace("(s,h)", "(s,h,TAU)"))
    assert not d.gate_contrasts(tmp_path)


def test_only_a_host_training_capture_can_be_shared():
    from autorerep.openlab.fit_inquiry import exploratory_profile

    s = {"benchmark": {"inquiry": {"executable_math": True}}}
    assert exploratory_profile(s) is None
    q = s["benchmark"]["inquiry"]
    for bad in ("../../private", True, 0, -1):
        q["profile"] = {"layer_id": bad}
        assert exploratory_profile(s) is None
    q["profile"] = {"layer_id": 2}
    assert exploratory_profile(s) == "layer2.npz"
    del q["executable_math"]
    assert exploratory_profile(s) is None


def test_failed_probes_are_not_listed_as_available_evidence():
    from autorerep.openlab.benchmark import eligible_commands

    s = {"commands": [{"returncode": c} for c in (1, 0, -9, 0)]}
    assert eligible_commands(s) == [2, 4]


def test_broadcast_estimate_distinguishes_distances_from_intermediate_copies():
    from autorerep.openlab.fit_inquiry import workspace_sizes

    estimate = workspace_sizes({"n": 1024, "width": 512}, 6144)
    assert estimate["float64_MiB"] == {"N,D": 4, "N,N": 8, "N,N,D": 4096}
    assert workspace_sizes({}, 4096) == {}
