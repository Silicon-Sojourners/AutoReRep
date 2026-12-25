"""Tests use self-authored examples and never require the private corpus."""

import json

import pytest

from autorerep.knowledge import KnowledgeBase
from autorerep.knowledge.cards import CARDS, CKA, MEANS, MI, NORM, PCA


@pytest.fixture
def task():
    return dict(paired=True, labels=True, modifiable=True, linear_head=True,
                n_features=20, n_classes=3, splits={"train": 80}, fraction=.5,
                diagnostics=dict(nondegenerate=True, aligned=True, finite=True, sample_size_ok=True,
                                 classes_present=True, effective_rank=15, nonconstant_features=18))


def test_open_graph_and_search():
    kb = KnowledgeBase()
    graph = kb.graph()
    assert graph["stats"] == dict(papers=0, units=2, methods=5, relations=6, source="builtin")
    assert len(graph["edges"]) == 6
    assert kb.search("核对齐", "method")[0]["id"] == CKA
    assert kb.search("mutual information")[0]["id"] == MI
    assert kb.search("m-f03-006")[0]["id"] == PCA
    assert kb.search("PCA", "unit")[0]["id"] == "U-subspace"
    assert kb.search("", limit=1)[0]["kind"] == "method"
    assert not kb.search("unlistedterm")
    assert kb.detail("missing") is None
    assert kb.detail(PCA)["metadata"]["adapter"]["operation"] == CARDS[PCA].operation


@pytest.mark.parametrize("strategy,query,primary,check,control", [
    ("subspace", "高方差投影", PCA, MEANS, "random_projection"),
    ("subspace", "类均值空间", MEANS, PCA, "random_projection"),
    ("channel", "互信息", MI, CKA, "random_channels"),
    ("channel", "用CKA挑选通道", CKA, MI, "random_channels"),
])
def test_distinct_roles_and_controls(task, strategy, query, primary, check, control):
    r = KnowledgeBase().route(query, task, strategy)
    assert r["complete"]
    assert (r["specialist"], r["baseline"], r["confirmation"]) == (primary, NORM, check)
    assert r["controls"] == [control, "label_permutation"]
    for item in r["candidates"]:
        assert item["eligible"] and item["pareto"][item["role"]]["retained"]
        assert item["operation"] and item["assumption"] and item["limit"]
        assert item["source"]["unit_id"] in {u["id"] for u in r["units"]}
        assert item["source"]["paper_id"] is None
        assert all(c["value"] == 1 and c["source"] for c in item["conditions"])
    assert KnowledgeBase().route(query, task, strategy, preferred=check)["specialist"] == check


def test_unknown_is_distinct_from_violated_and_neither_qualifies(task):
    kb = KnowledgeBase()
    task.pop("diagnostics")
    r = kb.route("保留分类信息", task, "channel")
    assert not r["complete"] and r["specialist"] is None
    assert all(any(c["value"] is None for c in x["conditions"]) for x in r["candidates"])
    task["paired"] = False
    r = kb.route("筛选", task, "channel")
    assert all(any(c["key"] == "paired" and c["value"] == 0
                   for c in x["conditions"]) and not x["eligible"] for x in r["candidates"])


def test_no_imputed_confirmation_or_permutation_without_supervised_method(task):
    task["diagnostics"]["classes_present"] = False
    result = KnowledgeBase().route("类条件均值", task, "subspace")
    assert result["specialist"] == PCA and result["confirmation"] is None
    assert result["controls"] == ["random_projection"]
    assert not result["complete"]


@pytest.mark.parametrize("strategy,stat", [("subspace", "effective_rank"), ("channel", "nonconstant_features")])
def test_adapter_capacity_is_evaluated_against_the_requested_width(task, strategy, stat):
    kb = KnowledgeBase()
    task["diagnostics"][stat] = 9
    result = kb.route("压缩", task, strategy)
    assert not result["complete"] and result["specialist"] is None
    task["fraction"] = .45
    assert kb.route("压缩", task, strategy)["complete"]


def test_unknown_cost_preserves_both_and_independent_role_has_its_own_pareto_set(task):
    kb = KnowledgeBase()
    result = kb.route("主成分", task, "subspace")
    assert result["complete"]
    # PCA costs more than the centroids on these data. Neither dominates.
    assert all(x["pareto"]["specialist"]["retained"] for x in result["candidates"] if x["id"] != NORM)
    task["n_classes"] = 80
    result = kb.route("主成分", task, "subspace")
    means = next(x for x in result["candidates"] if x["id"] == MEANS)
    assert means["pareto"]["specialist"]["dominated_by"] == [PCA]
    assert means["role"] == "confirmation"
    task.pop("splits")
    result = kb.route("主成分", task, "subspace")
    assert all(x["pareto"]["specialist"]["retained"] for x in result["candidates"] if x["id"] != NORM)


@pytest.fixture
def catalog(tmp_path):
    folder = tmp_path / "catalog"
    folder.mkdir()

    def write(name, rows):
        (folder / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")

    paper = dict(id="P-1", title_zh="测试研究", title_original="Sample Study", domain="D01",
                 analysis_path="one.md", authors=["Sample Author"])
    (tmp_path / "one.md").write_text(
        "---\nmetadata: ignored\n---\n<!-- rag-chunk: test -->\n## 1. About\nOverview\n"
        "## 2. 问题\n固定分类头的投影\n## 9. 指标\n" + "text " * 70 + "exact phrase\n"
        "## 12. 局限\n结论范围有限。", encoding="utf8")
    write("papers", [paper])
    write("sources", [dict(id="S-1", paper_id="P-1", landing_url="https://example.org/example")])
    methods, edges = [], []
    for i, (key, card) in enumerate(CARDS.items()):
        filename = f"{key}.md"
        (tmp_path / filename).write_text("## 方法\n" + card.operation, encoding="utf8")
        methods.append(dict(id=key, name_zh=card.title, family="F01", card_path=filename))
        edges.append(dict(id=f"R-{i}", paper_id="P-1", method_id=key, evidence_location="Fig. 1",
                          relation_type="contrasts" if key == CKA else "applies"))
    write("methods", methods)
    write("relations", edges)
    return KnowledgeBase(tmp_path)


def test_catalog_graph_preserves_spans_and_fulltext(catalog):
    graph = catalog.graph()
    assert graph["stats"] == dict(papers=1, units=1, methods=5, relations=5, source="local")
    assert len(graph["edges"]) == 6
    assert {e["type"] for e in graph["edges"]} == {"applies", "contrasts", "provenance"}
    assert "Overview" in catalog.detail("P-1")["content"]
    unit = catalog.detail("U-1")
    assert "Overview" not in unit["content"] and "结论范围有限" in unit["content"]
    assert "rag-chunk" not in unit["content"]
    assert unit["metadata"]["source"]["landing_url"] == "https://example.org/example"
    assert catalog.search("Sample Author", "paper")[0]["id"] == "P-1"
    assert "exact phrase" in catalog.search("EXACT PHRASE", "unit")[0]["summary"]
    assert catalog.detail(CKA)["relations"][0]["evidence"] == "Fig. 1"
    json.dumps(graph, allow_nan=False)


def test_boundary_citation_is_searchable_but_not_a_route(catalog, task):
    result = catalog.route("CKA", task, "channel")
    assert result["specialist"] == MI and result["confirmation"] is None
    assert not result["complete"]
    result = catalog.route("PCA", task, "subspace")
    assert result["complete"]
    for item in result["candidates"]:
        assert item["source"]["paper_id"] == "P-1"
        assert item["source"]["evidence"] == "Fig. 1"
        assert item["source"]["type"] == "applies"

def test_facets_and_score_breakdown_keep_provenance(catalog):
    item = catalog.search("分类头 结论范围", kind="unit")[0]
    assert item["domain"] == "D01" and item["paper_id"] == "P-1"
    assert item["facets"]["problem"] == "固定分类头的投影"
    assert item["facets"]["limit"] == "结论范围有限。"
    assert not item["facets"]["prediction"]  # unrecorded fields remain empty
    scores = item["match"]["factors"]
    assert scores["object"] > 0 and scores["boundary"] > 0
    assert sum(scores.values()) == pytest.approx(item["score"], abs=.001)
    assert item["match"]["reason"]
    assert item["methods"] == catalog.detail("U-1")["methods"]
    assert not next(e for e in item["methods"] if e["id"] == CKA)["executable"]
    assert all(e["executable"] for e in item["methods"] if e["id"] != CKA)


def test_links_do_not_bleed_into_unrelated_records(catalog):
    assert catalog.search("M-F03-999", "unit") == []
    assert [h["id"] for h in catalog.search(CKA,"unit")] == ["U-1"]
    nodes = {n["id"]:n for n in catalog.graph()["nodes"]}
    assert nodes[CKA]["executable"]
    # An adapter can exist even when this unit only mentions its failure conditions.
    assert not next(e for e in catalog.graph()["edges"] if e["target"] == CKA)["executable"]


def test_recommendations_are_repeatable_and_do_not_mutate_search(catalog):
    assert catalog.recommend("unknownkeyword") == []
    assert catalog.recommend("固定分类头", 0) == []
    a = catalog.recommend("固定分类头")
    assert a == catalog.recommend("固定分类头")
    assert a[0]["match"]["selection"]
    assert "selection" not in catalog.search("固定分类头","unit")[0]["match"]


def test_selected_unit_is_cited_only_for_supported_edges(catalog, task):
    result = catalog.route("CKA", task, "channel", unit_ids=["U-1","U-fake"])
    assert not result["complete"]
    assert all(c["source"]["selected_by"] == "proposal" for c in result["candidates"])
    assert all(c["id"] != CKA for c in result["candidates"])
    assert result["retrieval"]["compatible"] == 1
    assert set(u["id"] for u in result["units"]) == {"U-1"}


def test_catalog_extension_and_explicit_interfaces(catalog, task, tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config/"taxonomy.yaml").write_text(
        "paper_domains:\n  - {id: D01, name: 旧方向}\n  - {id: D08, name: 增量}\n"
        "method_families:\n  - {id: F01, name: 方法族}\n", encoding="utf8")
    (tmp_path/"two.md").write_text(
        "## 2. 问题\n新对象\n## 4. 操作\n增量信号\n## 10. 实现\nheldoutidentifier\n"
        "## 14. 预测\n对照预测",encoding="utf8")
    paper = dict(id="P-2", title_zh="新条目", analysis_path="two.md", domain="D08", subtopic="扩展",
                 unit_profile={"snapshot_id":"release2","read":["hidden"],"write":["output"]})
    relation = dict(id="R-new", paper_id="P-2", method_id=PCA, evidence_location="Eq. 7", relation_type="defines")
    for name, row in (("papers",paper),("relations",relation)):
        with (tmp_path/"catalog"/f"{name}.jsonl").open("a",encoding="utf8") as stream:
            stream.write("\n"+json.dumps(row))
    kb = KnowledgeBase(tmp_path)
    assert kb.graph()["domains"][-1] == {"id":"D08","title":"增量"}
    assert kb.graph()["families"][0]["title"] == "方法族"
    assert kb.detail("U-2")["facets"]["prediction"] == "对照预测"
    assert kb.search("heldoutidentifier","unit") == []
    assert kb.search("heldoutidentifier","paper")[0]["id"] == "P-2"
    assert kb.stats()["units"] == 2
    for item in ("snapshot_id","read","write"):
        result = kb.route("增量信号",task,"subspace",unit_ids=["U-2"])
        assert result["retrieval"]["excluded"] == {item:1}
        assert result["candidates"][0]["source"]["unit_id"] == "U-1"
        task[item] = paper["unit_profile"][item]
    result = kb.route("固定分类头",task,"subspace",unit_ids=["U-2"])
    src = result["candidates"][0]["source"]
    assert src["unit_id"] == "U-2" and src["evidence"] == "Eq. 7"
    assert src["selected_by"] == "proposal"
    task["modifiable"] = False
    result = kb.route("增量信号",task,"subspace",unit_ids=["U-2"])
    assert result["retrieval"]["excluded"] == {"task_interface":2}
    assert not result["complete"] and not result["units"]


def test_statement_absent_evidence_cannot_activate_method(catalog,tmp_path,task):
    path = tmp_path/"catalog"/"relations.jsonl"
    links = [json.loads(row) for row in path.read_text(encoding="utf8").splitlines()]
    next(edge for edge in links if edge["method_id"] == PCA)["evidence_location"] = "  "
    path.write_text("\n".join(map(json.dumps,links)), encoding="utf8")
    kb = KnowledgeBase(tmp_path)
    record = kb.route("PCA",task,"subspace",unit_ids=["U-1"])
    assert not record["complete"] and all(c["id"] != PCA for c in record["candidates"])
    factors = kb.search("PCA", "unit")[0]["match"]["factors"]
    assert factors["boundary"] > 0 and not factors["relation"]


def test_merge_supplement_preserves_original_and_sources(catalog, tmp_path):
    from tools.merge_library import merge

    extra = tmp_path / "extra"
    folder = extra / "catalog"
    folder.mkdir(parents=True)
    (extra / "two.md").write_text("## 2. 问题\n哪些优化路径保留方差？", encoding="utf8")
    for name, item in {
        "papers": dict(id="P-2", title_zh="增量单元", domain="D08", analysis_path="two.md",
                       venue="ICML", collection="frontiers26", record_status="model_reviewed_draft"),
        "sources": dict(id="S-2", paper_id="P-2", landing_url="https://example.org/program", pdf_path="omit"),
        "relations": dict(id="R-9", paper_id="P-2", method_id=PCA, relation_type="applies", evidence_location="PCA"),
    }.items():
        (folder / f"{name}.jsonl").write_text(json.dumps(item), encoding="utf8")
    target = tmp_path / "merged"
    original = (tmp_path / "catalog/papers.jsonl").read_bytes()
    stats = merge(tmp_path, extra, target)
    assert stats["units"] == 2 and stats["relations"] == 6
    db = KnowledgeBase(target)
    assert db.detail("U-1")["content"] == catalog.detail("U-1")["content"]
    assert db.search("U-2", "unit")[0]["collection"] == "frontiers26"
    assert db.detail("U-2")["metadata"]["record_status"] == "model_reviewed_draft"
    assert "pdf_path" not in (target / "catalog/sources.jsonl").read_text("utf8")
    assert (tmp_path / "catalog/papers.jsonl").read_bytes() == original
    with pytest.raises(ValueError, match="输出目录"):
        merge(tmp_path, extra, target)
    with pytest.raises(ValueError, match="编号重复"):
        merge(tmp_path, tmp_path, tmp_path / "duplicate")
    assert not (tmp_path / "duplicate").exists()
