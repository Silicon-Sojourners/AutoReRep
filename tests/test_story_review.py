"""The author must use the measured path even when the prose sounds plausible."""

from types import SimpleNamespace

import pytest

from autorerep.openlab import research_story as editor
from autorerep.openlab import story_review as review


@pytest.fixture
def records():
    packet = {
        "selection": {"target_scored": False},
        "nodes": {
            "O1": {
                "kind": "observation",
                "finding": "Tempting but inaccurate summary.",
            },
            "H1": {
                "kind": "hypothesis",
                "observations": ["O1"],
                "claim": "Noise could matter.",
            },
            "D1": {"kind": "design", "hypothesis": "H1", "proposed_formula": "x+7"},
            "E1": {"kind": "evidence", "direction_id": "D1", "validity": "U"},
            "J1": {"kind": "decision", "trial": "D1", "evidence": "E1"},
            "O2": {"kind": "observation", "finding": "unrelated"},
        },
        "protocol": {"unit": "m"},
    }
    rows = {
        "O1": {"readings": ["before 0.18 after 0.31"]},
        "D1": {"steps": ["p ← x*x"]},
        "E1": {
            "basis_key": "recomputed",
            "unit": "m",
            "fold_gains": [0.1, 0.01],
            "baseline": 3.7,
            "candidate": 3.645,
            "gain": 0.055,
            "interval": [0.001, 0.11],
        },
    }
    return packet, rows


def choice():
    return review.Inspection(observation="O1", design="D1")


def sample():
    return {
        "title": "A question",
        "observation": "From 0.18 to 0.31.",
        "hypothesis": "Noise might matter.",
        "design": "Check by [eq].",
        "lesson": "Training gain, uncertain cause.",
        "equation": "x^2",
    }


def translations():
    return {
        "zh": {
            "title": "一个问题",
            "observation": "从0.18至0.31。",
            "hypothesis": "噪声可能有影响。",
            "design": "检验 [eq]。",
            "lesson": "训练有增益，成因未明。",
        },
        "fr": {
            "title": "Une question",
            "observation": "De 0,18 à 0,31.",
            "hypothesis": "Hypothèse du bruit.",
            "design": "Vérifier [eq].",
            "lesson": "Gain en entraînement.",
        },
    }


def chain(packet, rows):
    refs = review.select(choice(), review.paths(packet, rows))
    return review.assemble(
        review.Manuscript(**sample()), review.Translations(**translations()), refs
    )


def test_record_binding_preserves_provenance_and_excludes_misleading_secondary_text(
    records,
):
    packet, rows = records
    paths = review.paths(packet, rows)
    selected = review.select(choice(), paths)
    bound = review.material(packet, rows, selected)
    assert set(bound["nodes"]) == {"O1", "H1", "D1", "E1", "J1"}
    assert "x+7" not in str(bound) and "Tempting" not in str(bound)
    assert bound["nodes"]["E1"]["primary"]["interval_relation"] == "strictly positive"
    assert bound["diagnostics"]["E1"][0]["positive"] == 2
    assert chain(packet, rows)["lesson"]["refs"] == ["E1", "J1"]
    for key in ("O1", "E1", "D1"):
        changed = {**rows, key: {**rows[key], "conflict": True}}
        with pytest.raises(ValueError):
            review.select(choice(), review.paths(packet, changed))


def test_wrong_percent_or_partition_cannot_pass_as_a_measured_gain(records):
    packet, rows = records
    story = chain(packet, rows)
    assert not review.verify_readings(story, rows)
    story["lesson"]["zh"] = "降幅为5.5%。"
    assert "lesson" in review.verify_readings(story, rows)
    story["lesson"]["zh"] = "降幅为1.49%。"
    assert not review.verify_readings(story, rows)
    story["observation"]["en"] = "The probe read 3.645."
    assert "observation" in review.verify_readings(story, rows)


def test_unnormalized_log_and_negated_confidence_interval(records):
    packet, rows = records
    rows["O1"]["checks"] = [{"code": "unnormalized_log"}]
    story = chain(packet, rows)
    story["observation"]["zh"] = "交叉熵是0.18。"
    assert "observation" in review.verify_readings(story, rows)
    record = review.material(
        packet, rows, review.select(choice(), review.paths(packet, rows))
    )
    story["lesson"]["zh"] = "区间未排除无增益。"
    assert "lesson" in review.check_status(story, record)
    story["lesson"]["zh"] = "区间不含零。"
    assert not review.check_status(story, record)
    assert not review.diagnostics({"E1": {"segmentation": {"official": "pooled"}}})


def test_reviewer_cannot_veto_with_unknown_sources_or_absent_quotes(records):
    packet, rows = records
    story = chain(packet, rows)
    error = review.Objection(
        section="design", quote="Missing quote", refs=["D1"], correction="x"
    )
    assert not review.actionable([error], story, packet)
    error.quote = story["design"]["en"]
    error.refs = ["D404"]
    assert not review.actionable([error], story, packet)


class Session:
    def __init__(self, calls):
        self.calls = iter(calls)
        self.history = []

    def bind_tools(self, tools, *, tool_choice):
        schema = tools[0].__name__

        def handle(messages):
            expected, payload = next(self.calls)
            assert expected == schema
            self.history.append((expected, messages[1].content))
            return SimpleNamespace(
                content="",
                usage_metadata={"total_tokens": 7},
                tool_calls=[{"name": schema, "args": payload}],
            )

        return SimpleNamespace(invoke=handle)


def test_fresh_verification_after_specific_repair_never_uses_prior_edit(records):
    packet, rows = records
    retranslated = translations()
    retranslated["zh"]["lesson"] = "无关段落被错误地重新翻译。"
    session = Session(
        [
            ("Inspection", choice().model_dump()),
            ("Manuscript", {**sample(), "observation": "From 0.18 to 0.91."}),
            ("Outcome", {"title": "A question", "lesson": sample()["lesson"]}),
            ("Translations", translations()),
            ("Proofread", {"errors": []}),
            ("Revision", {"text": "From 0.18 to 0.31.", "equation": ""}),
            ("Translations", retranslated),
            ("Proofread", {"errors": []}),
        ]
    )
    result = editor.compose(
        session, "model", packet, previous={"title": "Editorial hints"}, rows=rows
    )
    assert "Editorial hints" not in str(session.history)
    assert result["review"]["revisions"] == [["observation"]]
    assert result["observation"]["en"] == sample()["observation"]
    assert result["design"]["zh"] == "检验 $x^2$。"
    assert result["lesson"]["zh"] == translations()["zh"]["lesson"]
    assert result["usage"] == {"requests": 8, "tokens": 56}
    assert "Noise" not in session.history[2][1]
    assert "0.91" in session.history[5][1] and "3.645" not in session.history[5][1]
    assert "0.91" not in session.history[-1][1]


def test_do_not_publish_unresolved_measurement(records):
    packet, rows = records
    session = Session(
        [
            ("Inspection", choice().model_dump()),
            ("Manuscript", {**sample(), "observation": "Unmeasured 0.91."}),
            ("Outcome", {"title": "A question", "lesson": sample()["lesson"]}),
            ("Translations", translations()),
            ("Proofread", {"errors": []}),
            *[
                ("Revision", {"text": "Still 0.91", "equation": ""}),
                ("Translations", translations()),
                ("Proofread", {"errors": []}),
            ]
            * 2,
        ]
    )
    with pytest.raises(ValueError, match="Unresolved factual issues"):
        editor.compose(session, "model", packet, rows=rows)


def test_only_inspected_lines_may_support_a_reported_observation(records):
    packet, rows = records
    rows["O1"]["readings"] = ["before 0.18", "after 0.31", "other 0.91"]
    inspection = choice()
    inspection.lines = [0, 1]
    chosen = review.scope_probe(inspection, rows)
    assert chosen["O1"]["readings"] == ["before 0.18", "after 0.31"]
    story = chain(packet, rows)
    story["observation"]["en"] = "The rest of the results fall between them."
    assert "observation" in review.verify_readings(story, chosen)
    story["observation"]["en"] = "Another score is 0.91."
    assert "observation" in review.verify_readings(story, chosen)
    inspection.lines = [4]
    with pytest.raises(ValueError):
        review.scope_probe(inspection, rows)


def test_arithmetic_and_quoted_defect_both_reach_the_repair(records):
    packet, rows = records
    story = chain(packet, rows)
    story["lesson"]["en"] = "In training, a permutation test gave a 5.5% reduction."
    correction = {
        "section": "lesson",
        "quote": "permutation test",
        "refs": ["E1"],
        "correction": "No such test in the record.",
    }
    session = Session([("Proofread", {"errors": [correction]})])
    record = review.material(
        packet, rows, review.select(choice(), review.paths(packet, rows))
    )
    issues = editor.critique(
        session, {"usage": {"tokens": 0, "requests": 0}}, record, story, rows
    )
    assert len(issues["lesson"]) == 2
    assert "5.5%" in str(issues) and correction["correction"] in str(issues)


def test_guard_metric_delta_is_not_a_percentage(records):
    packet, rows = records
    story = chain(packet, rows)
    rows["E1"]["details"] = {"auxiliary": [3.80476, 3.79818]}
    story["lesson"]["zh"] = "下降 0.0066。"
    assert not review.verify_readings(story, rows)
    story["lesson"]["zh"] = "下降 0.0066%。"
    assert "lesson" in review.verify_readings(story, rows)


def test_outcome_cannot_mistake_the_hypothesis_or_diagnostic_for_the_measured_arm(
    records,
):
    packet, rows = records
    packet["nodes"]["J1"]["validity"] = "U"
    rows["E1"].update(
        metric="mae",
        details={"peak_mae": [3.2, 3.1]},
        segmentation={"diagnostic_only": 9.876},
    )
    refs = review.select(choice(), review.paths(packet, rows))
    record = review.material(packet, rows, refs)
    facts = review.outcome_sources(record)
    assert "Noise" not in str(facts) and "9.876" not in str(facts)
    assert facts["executed_steps"] == rows["D1"]["steps"]
    assert facts["outcomes"]["E1"]["peak_mae"] == [3.2, 3.1]
    assert facts["outcomes"]["E1"]["fold_signs"] == [1, 1]
    assert facts["outcomes"]["J1"]["validity"] == "U"


def test_sample_holdout_is_not_class_holdout(records):
    packet, rows = records
    story = chain(packet, rows)
    story["title"]["en"] = "Performance on held-out classes"
    assert "title" in review.check_status(story, packet)
    packet["protocol"]["input_layout"] = "Evaluation uses disjoint classes."
    assert "title" not in review.check_status(story, packet)


def test_a_failed_companion_metric_is_not_an_unqualified_gain(records):
    packet, rows = records
    rows["E1"]["guard_ok"] = False
    record = review.material(
        packet, rows, review.select(choice(), review.paths(packet, rows))
    )
    story = chain(packet, rows)
    story["title"]["en"] = "The intervention cuts loss"
    assert "title" in review.check_status(story, record)
    story["title"]["en"] = "Lower loss but worse recall"
    assert "title" not in review.check_status(story, record)


def test_sample_grouping_is_not_a_decimal_metric(records):
    packet, rows = records
    rows["E1"]["n"] = 2237
    story = chain(packet, rows)
    story["lesson"]["en"] = "In 2,237 samples the error fell."
    assert not review.verify_readings(story, rows)
    story["lesson"]["fr"] = "La perte atteint 2,237."
    assert "lesson" in review.verify_readings(story, rows)
    assert review.inline("X[i, j] = y") == "X_{i,j} = y"


def test_distinguish_regression_vector_from_interval(records):
    packet, rows = records
    rows["O1"].update(
        readings=["9 slope [-0.107  0.231 ]"], checks=[{"code": "residual_regression"}]
    )
    refs = review.select(choice(), review.paths(packet, rows))
    readings = review.material(packet, rows, refs)["nodes"]["O1"]["primary"]["readings"]
    assert "slope 0.231" in readings[0] and "[" not in readings[0]


def test_omitted_term_and_window_sources_are_found_even_when_peer_misses_them(records):
    packet, rows = records
    rows["D1"]["steps"] = [
        "L4: x ← H[:, -5:].mean(1)",
        "L5: y ← H[:, -12:].mean(1)",
        "L6: M ← 0.3·x + 0.7·y",
        "L7: V ← r[None, :]·F + (1 - r[None, :])·M[:, None] + b",
        "L8: V ← r[None, :]·F[tr] + (1 - r[None, :])·M[tr, None] + c",
    ]
    story = chain(packet, rows)
    story["design"]["en"] = "Blend $V = r F + (1 - r) M$."
    defect = review.verify_readings(story, rows)["design"]
    assert "term b" in defect and "last 5" in defect and "last 12" in defect
    story["design"]["en"] = "Blend $V = r F + (1 - r) M + b$."
    assert not review.verify_readings(story, rows)
    story["design"]["en"] = "Blend $V = r F + (1 - r) M + b_0$."
    assert not review.verify_readings(story, rows)


def test_recheck_uses_same_path_and_repairs_a_saved_draft_without_new_experiment(
    records,
):
    packet, rows = records
    original = chain(packet, rows)
    original["observation"]["en"] = "Increased to 0.91."
    original.update(review={"revisions": []}, usage={"requests": 6, "tokens": 35})
    session = Session(
        [
            ("Proofread", {"errors": []}),
            ("Revision", {"text": sample()["observation"], "equation": ""}),
            ("Translations", translations()),
            ("Proofread", {"errors": []}),
        ]
    )
    fresh = editor.recheck_story(session, "model", packet, rows, original)
    assert fresh["observation"]["en"] == sample()["observation"]
    assert "0.91" in original["observation"]["en"]
    assert fresh["review"]["revisions"] == [["observation"]]


def test_symbolic_mean_follows_measured_slice_and_reduction_axis():
    source = {
        "checks": [{"code": "tail_slice", "start": 18, "stop": 22}],
        "steps": ["a ← X[:, -4:].mean(axis=1)", "b ← Q[:, -4:].mean(axis=0)"],
    }
    assert review.row_means(source) == [r"\bar{X}_i=\frac{1}{4}\sum_{j=18}^{21}X_{i,j}"]
    source["steps"] = ["a ← X[:, -4:].mean()", "b ← Q[:, -3:].mean(axis=1)"]
    assert not review.row_means(source)


def test_reviewers_cannot_use_a_pilot_operand_against_a_later_program(records):
    packet, rows = records
    rows["O1"]["command"] = 4
    story = chain(packet, rows)
    record = review.material(
        packet, rows, review.select(choice(), review.paths(packet, rows))
    )
    objection = {
        "section": "design",
        "quote": story["design"]["en"],
        "refs": ["O1"],
        "correction": "Wrong stage.",
    }
    session = Session([("Proofread", {"errors": [objection]})] * 2)
    issues = editor.critique(
        session, {"usage": {"requests": 0, "tokens": 0}}, record, story, rows
    )
    assert not issues
    pilot, scored = [payload for _, payload in session.history]
    assert "0.18" in pilot and "3.645" not in pilot
    assert "0.18" not in scored and "3.645" in scored
