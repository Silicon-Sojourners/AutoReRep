"""Numerical checks and source filtering for optional diagnostic measurements."""
import json
from math import exp
from itertools import combinations

import numpy as np
import pytest

from autorerep import companions as checks, literature as lit
from autorerep.experiments import prepare, protocol, execute, audit
from autorerep.knowledge import KnowledgeBase
from autorerep.knowledge.cards import PCA, NORM, MEANS


ANGLE, PRINCIPAL, STABLE, GRAPH = "M-F01-005", "M-F03-003", "M-F03-005", "M-F04-001"
KL, JS, BRIER, MMD = "M-F10-001", "M-F10-005", "M-F12-008", "M-F02-007"


def divergence(name, p, q, y):
    return checks.paired_value(name, None, None, None, np.log(p), np.log(q), y)


def test_paired_probability_diagnostics_retain_direction_and_units():
    p = np.array([[.8, .1, .1], [.05, .15, .8]])
    q = np.array([[.3, .3, .4], [.2, .1, .7]])
    y = np.array([0, 2])
    truth = np.eye(3)[y]
    kl = np.mean(np.sum(p*np.log(p/q), axis=1))
    js = .5*np.mean(np.sum(p*np.log(2*p/(p+q)) + q*np.log(2*q/(p+q)), axis=1))
    brier = (np.linalg.norm(q-truth)**2 - np.linalg.norm(p-truth)**2)/len(y)
    assert divergence(KL,p,q,y) == pytest.approx(kl)
    assert divergence(KL,q,p,y) != pytest.approx(kl)
    assert divergence(JS,p,q,y) == pytest.approx(js)
    assert divergence(JS,q,p,y) == pytest.approx(js)
    assert divergence(BRIER,p,q,y) == pytest.approx(brier)
    assert divergence(BRIER,q,p,y) == pytest.approx(-brier)
    assert brier > 0


def test_underflow_is_not_zero_or_infinite_divergence():
    logits = np.array([[1000., -1000.]])
    assert checks.paired_value(KL,None,None,None,logits,-logits,None) == pytest.approx(2000.)
    assert checks.paired_value(JS,None,None,None,logits,-logits,None) == pytest.approx(np.log(2))


def spatial(name, x, readout=None):
    x = np.asarray(x,float)
    return checks.paired_value(name,x,np.eye(2)[:,:1],readout,None,None,None)


def test_projection_angles_and_rank_change():
    x = [[1,1],[1,0],[0,0],[0,1]]
    # The two vectors with zero projected length carry no defined angle.
    assert spatial(ANGLE,x) == pytest.approx(22.5)
    assert spatial(PRINCIPAL,x,np.array([[1],[1]])) == pytest.approx(45.)
    assert spatial(PRINCIPAL,x,np.eye(2)) == pytest.approx(90.)
    assert spatial(PRINCIPAL,x,np.zeros((2,3))) is None
    assert spatial(STABLE,[[2,0],[0,1]]) == pytest.approx(1 - 5/4)


@pytest.mark.parametrize("n",[2,6,12])
def test_neighborhood_uses_original_edges_excluding_self(n):
    x = [(i, (i*i+3)%7) for i in range(n)]
    original = projected = 0
    for i, (a,b) in enumerate(x):
        neighbors = sorted(((a-c)**2+(b-d)**2,j) for j,(c,d) in enumerate(x) if i != j)
        for dist,j in neighbors[:8]:
            original += dist
            projected += (a-x[j][0])**2
    assert spatial(GRAPH,x) == pytest.approx(100*projected/original)


def test_kernel_mean_discrepancy_against_pairwise_sum():
    x = np.array([[0.,2.], [2.,1.], [1.,3.]])
    z = np.column_stack([x[:,0],np.zeros(len(x))])
    width = np.median([np.linalg.norm(a-b) for a,b in combinations(x,2)])
    def kernel(a,b):
        return exp(-np.linalg.norm(a-b)**2/(2*width**2))
    direct = sum(kernel(a,b)+kernel(c,d)-2*kernel(a,d)
                 for a,c in zip(x,z) for b,d in zip(x,z))/len(x)**2
    assert spatial(MMD,x) == pytest.approx(direct)


@pytest.mark.parametrize("method",[ANGLE,STABLE,MMD,GRAPH])
def test_constant_vectors_have_no_geometric_score(method):
    assert spatial(method,np.zeros((10,2))) is None
    assert spatial(method,np.zeros((1,2))) is None


def requests(*methods):
    return [dict(method_id=mid,unit_id="U-source") for mid in methods]


def test_unverified_or_heldout_trials_do_not_open_any_files(tmp_path):
    for outer,inner,split,validity in [
        ("intervention","intervention","target","V"),
        ("hypothesis","hypothesis","target","V"),
        ("hypothesis","intervention","diagnostic","V"),
        ("hypothesis","hypothesis","diagnostic","X"),
        ("hypothesis","hypothesis","diagnostic",None),
    ]:
        trial = dict(kind=outer,protocol=dict(kind=inner,split=split,round_id=1),
                     audit=dict(validity=validity) if validity else None)
        assert checks.observations(tmp_path, trial, requests(JS)) == []


def test_real_trial_uses_only_paired_diagnostics_and_leaves_audit_intact(tmp_path):
    card = prepare(tmp_path,"digits",seed=17)
    plan = protocol(card,"hypothesis",dict(specialist=PCA,baseline=NORM,confirmation=MEANS))
    (tmp_path/"target.npz").rename(tmp_path/"not_available.npz")
    execute(tmp_path,plan)
    review = audit(tmp_path,plan)
    trial = dict(kind="hypothesis",protocol=plan,audit=review)
    all_rows = checks.observations(tmp_path, trial, requests(*checks.MEASURES,JS,PCA))
    assert len(all_rows) == len(checks.MEASURES)
    assert all(row["unit_id"] == "U-source" and np.isfinite(row["value"]) for row in all_rows)
    assert all(row["n"] == card["splits"]["diagnostic"] and not row["sampled"] for row in all_rows)
    assert review == audit(tmp_path,plan)
    path = tmp_path/"hypothesis-1.npz"
    with np.load(path) as raw:
        raw = dict(raw)
    def probs(x):
        e = np.exp(x)
        return e / e.sum(1,keepdims=True)
    p, q = probs(raw["original"]), probs(raw["specialist"])
    measured = {r["method_id"]:r["value"] for r in all_rows}
    assert measured[BRIER] == pytest.approx(divergence(BRIER,p,q,raw["truth"]))
    raw["ids"] = raw["ids"][::-1]
    np.savez(path,**raw)
    assert checks.observations(tmp_path, trial, requests(KL)) == []


def test_bounded_preview_labels_degenerate_output(tmp_path):
    n = 545
    ids = np.arange(n)
    x = np.zeros((n,2))
    np.savez(tmp_path/"model.npz", diag_ids=ids,z=x,z_diag=x,W=np.eye(2))
    np.savez(tmp_path/"hypothesis-1.npz",ids=ids,specialist_axes=np.eye(2),
             original=x,specialist=x,truth=ids%2)
    trial = dict(kind="hypothesis",protocol=dict(kind="hypothesis",split="diagnostic",round_id=1),
                 audit=dict(validity="U"))
    geometry, probability = checks.observations(tmp_path, trial, requests(STABLE,JS))
    assert geometry["n"] == 512 and geometry["sampled"]
    assert "issue" in geometry and "value" not in geometry
    assert probability["n"] == n and not probability["sampled"]
    assert probability["value"] == pytest.approx(0.)


@pytest.fixture
def corpus(tmp_path):
    catalog = tmp_path/"catalog"
    catalog.mkdir()
    def write(name, rows):
        (catalog/(name+".jsonl")).write_text("\n".join(json.dumps(r) for r in rows),encoding="utf8")
    write("sources",[])
    write("papers",[dict(id="P-"+k,title_zh="例"+k,domain="D01",analysis_path=k+".md") for k in "12"])
    (tmp_path/"1.md").write_text("## 2. 问题\nrareword\n## 12. 局限\n不可外推",encoding="utf8")
    (tmp_path/"2.md").write_text("## 2. 问题\n另一任务",encoding="utf8")
    (tmp_path/"method.md").write_text("## 说明\n例",encoding="utf8")
    write("methods",[dict(id=k,name_zh=k,family="F01",card_path="method.md") for k in (JS,PCA,MMD,KL)])
    links = [("1",JS,"diagnoses","Fig. 2 " + "annotation "*30),
             ("1",JS,"contrasts","Appendix X"), ("1",PCA,"applies","Eq. 1"),
             ("1",MMD,"contrasts","Fig. 4"),("1",KL,"defines"," "),
             ("2",MMD,"defines","Fig. 6")]
    write("relations",[dict(id=f"R-{i}", paper_id="P-"+k,method_id=m,relation_type=t,
                            evidence_location=ev) for i,(k,m,t,ev) in enumerate(links)])
    return KnowledgeBase(tmp_path)


def test_read_and_match_exact_relation_prior_to_use(corpus):
    units = lit.inspect(corpus,["P-1","U-1","U-1","missing"])
    assert len(units) == 1
    refs = [{"unit_id":u,"method_id":m,"adaptation":"示例用途","limitation":"示例限制"}
            for u,m in [("U-1",JS),("U-1",JS),("U-1",PCA),("U-1",KL),("U-1",MMD),
                        ("U-2",MMD),("missing",KL)]]
    journal = dict(tools=[dict(name="read_units",result=units),
                          dict(name="search_units",result=lit.options(corpus,"rareword"))])
    transfers = lit.attach(dict(references=refs),journal)["transfers"]
    assert [(r["method_id"],r["role"]) for r in transfers] == [(JS,"diagnostic"),(PCA,"operation")]
    assert transfers[0]["evidence"] == "Fig. 2 " + "annotation "*30
    assert transfers[0]["relation"] == "diagnoses"
    assert transfers[0]["source_limit"] == "不可外推"
    assert not lit.attach(dict(references=refs),dict(tools=[]))["transfers"]


def test_options_identify_supplements_and_disallow_boundary_links(corpus):
    options = lit.options(corpus,"rareword",limit=6)
    assert [u["id"] for u in options] == ["U-1","U-2"]
    main, supplement = options
    assert supplement["matched"] != main["matched"] and "补查" in supplement["matched"]
    assert set(main["diagnostics"]) == {JS} and set(main["operations"]) == {PCA}
    assert set(supplement["diagnostics"]) == {MMD}
    nodes = {n["id"]:n for n in checks.catalog(corpus)["nodes"]}
    assert "companion" not in nodes[PCA] and nodes[JS]["companion"] == checks.MEASURES[JS][0]


def test_compact_model_reply_does_not_shorten_journal(corpus):
    units = lit.inspect(corpus,["U-1"])
    full = json.dumps(units,ensure_ascii=False)
    seen = set()
    reply = lit.digest("read_units",units,seen)
    assert len(reply[0]["methods"][0][2]) <= 90
    assert isinstance(lit.digest("read_units",units,seen),str)
    assert full == json.dumps(units,ensure_ascii=False)
