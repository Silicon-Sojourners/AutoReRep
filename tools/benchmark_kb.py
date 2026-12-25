"""Paired, offline source-recovery benchmark. Does not write to the paper database.

Run after installing the package: python tools/benchmark_kb.py path/to/corpus -o results.json
Use --method-transfer for the fixed bilingual unit/method retrieval queries.
The query is built from the implementation section (#10), held out of all units.
Discard copied passages and exact titles. A second evaluation also masks all
Latin identifiers and Chinese title or linked-method bigrams from each query.
"""
import argparse
import json
import math
from pathlib import Path
import re
from collections import Counter
from statistics import mean, median
from time import perf_counter

from autorerep.knowledge import KnowledgeBase
from autorerep.knowledge.cards import CARDS
from autorerep.companions import MEASURES
from autorerep.literature import usable

# The precise 5.1 scoring path, on the same card text, titles and typed graph.
def _terms(text: str) -> set[str]:
    tokens = set()
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower()):
        if word.isascii() or len(word) == 1:
            tokens.add(word)
        else:
            tokens.update(word[i : i + 2] for i in range(len(word) - 1))
    return tokens



class Baseline:
    def __init__(self, kb):
        self._records, self._links = kb._records, kb._links
        self._node = kb._node
        self._index = {}
        frequencies = Counter()
        for key, r in self._records.items():
            meta = r["metadata"]
            heading = " ".join([r["title"], meta.get("title_original", ""),
                                meta.get("name_en", ""), meta.get("subtopic", ""),
                                meta.get("adapter", {}).get("title", ""),
                                *meta.get("authors", [])])
            related = [e["title"] + " " + self._records[e["id"]]["metadata"].get("name_en", "")
                       for e in self._links[key] if e["kind"] == "method"]
            title_terms = _terms(heading)
            terms = title_terms | _terms(" ".join([r["summary"], *related]))
            frequencies.update(terms)
            self._index[key] = (heading.lower(), title_terms, terms, r["content"].lower())
        self._idf = {t: 1 + math.log((1 + len(self._index)) / (1 + n))
                     for t, n in frequencies.items()}

    def search(self, query: str, kind: str | None = None, limit: int = 30):
        query = query.lower().strip()
        words = _terms(query)
        # "MI" is a method abbreviation, not every occurrence of "mi" in "similar".
        pattern = re.escape(query)
        if query.isascii() and query.isalnum():
            pattern = rf"(?<![a-z0-9]){pattern}(?![a-z0-9])"
        phrase = re.compile(pattern)
        hits = []
        for key, r in self._records.items():
            if kind and kind != "all" and r["kind"] != kind:
                continue
            heading, titles, terms, body = self._index[key]
            summary = r["summary"]
            score = sum(self._idf[t] * (3 if t in titles else 1) for t in sorted(words & terms))
            if query:
                if query in key.lower():
                    score += 500 if query == key.lower() else 90
                if phrase.search(heading) or query == r["group"].lower():
                    score += 70
                title = r["title"].lower()
                if phrase.search(title):
                    score += 50
                if f"（{query}）" in heading or query == title:
                    score += 60
                pos = body.find(query)
                if pos != -1 and (match := phrase.search(body, pos)):
                    pos = match.start()
                    score += 20
                    if query not in summary.lower() and query not in heading:
                        summary = r["content"][max(0, pos - 54):pos + 140]
                if not score:
                    continue
            hits.append({**self._node(r), "summary": summary, "score": round(score, 4)})
        return sorted(hits, key=lambda x: (-x["score"], x["id"]))[:max(0, limit)]


# Extra hand-written broad topic checks separate from the automatically held-out cases.
# Domain agreement is a proxy; more than one domain can be relevant to any question.
TOPICS = [
    ("D01","高维点云在弯曲空间中测地距离能否替代欧氏距离？"),
    ("D01","隐藏状态邻域维度与图拉普拉斯嵌入的失真"),
    ("D02","两个点云没有逐样本对应时如何估计保留距离结构的耦合？"),
    ("D02","Can transport recover a map between two distributions with unequal masses?"),
    ("D03","同一批图像在两个编码器的输出中分别保留多少可解码信息？"),
    ("D03","How can we compare internal representations across layers in different networks?"),
    ("D04","预测概率与正确率不符，如何在分箱后评估过度自信？"),
    ("D04","训练后期的类别中心是否接近等角排列？"),
    ("D05","训练时没有见过的类别能否通过异常分数识别？"),
    ("D05","如何区分源分布和目标分布之间的协变量偏移与标签偏移？"),
    ("D06","仅有无标签测试流时，在线更新归一化参数是否导致遗忘？"),
    ("D06","How can an auxiliary self-supervised loss improve test-time adaptation?"),
    ("D07","去噪网络在不同时间步提取的特征如何对齐图像区域？"),
    ("D07","How does noise scheduling change the reverse diffusion trajectory?")
]


class HeldOut(KnowledgeBase):
    """Cut the query section out of paper nodes before either index is constructed."""
    def __init__(self, path):
        self.held = {}
        super().__init__(path)

    def _add(self, key, kind, title, group, content, metadata):
        if kind == "paper":
            section = re.search(r"^## 10\..*?\n(.*?)(?=^## |\Z)", content, re.M|re.S)
            if section:
                self.held[key] = section[1]
                content = content[:section.start()] + content[section.end():]
        super()._add(key, kind, title, group, content, metadata)


def hidden_query(paper, unit, text):
    if not text:
        return
    text = re.sub(r"https?://\S+|[PUM]-[FD]\d+-\d+|(?:arXiv:)?\d{4}\.\d{4,5}", " ", text, flags=re.I)
    meta = paper["metadata"]
    for term in [paper["title"], meta.get("title_original"), meta.get("bibtex_key"), *meta.get("authors", [])]:
        if term:
            text = re.sub(re.escape(term), "", text, flags=re.I)
    query = " ".join(text.split())[:120]
    # A copied passage elsewhere in the same card is not an independent prompt.
    body = " ".join(unit["content"].split())
    if len(query) >= 48 and not any(query[i:i+42] in body for i in range(len(query)-41)):
        return query


def masked(query, unit):
    # Mask matching Chinese bigrams rather than deleting words; deletion would create
    # artificial cross-boundary bigrams and leave fragments of longer method names.
    titles = [unit["title"], *(m["title"] for m in unit["methods"])]
    titles.extend(CARDS[m["id"]].title for m in unit["methods"] if m["id"] in CARDS)
    taboo = {s for s in _terms(" ".join(titles)) if len(s) == 2 and not s.isascii()}
    query = re.sub(r"[^\u3400-\u9fff]", " ", query)
    chars = list(query)
    for i in range(len(chars)-1):
        if query[i:i+2] in taboo:
            chars[i] = chars[i+1] = " "
    text = " ".join("".join(chars).split())
    assert not (taboo & _terms(text))
    if len({w for w in _terms(text) if len(w) == 2}) >= 8:
        return text


def score(results, name):
    ranks = [r[name]["rank"] for r in results]
    return dict(hit1=sum(i == 1 for i in ranks), hit5=sum(0 < i <= 5 for i in ranks),
                recall5=round(mean(0 < i <= 5 for i in ranks),4),
                mrr=round(mean(1/i if i else 0 for i in ranks),4),
                median_ms=round(median(r[name]["ms"] for r in results),2))


def evaluate(kb, old, cases, metric):
    results = []
    for target, question in cases:
        item = {"target":target}
        if metric == "group":
            item["query"] = question
        for name, index in (("v51",old), ("v52",kb)):
            start = perf_counter()
            hits = index.search(question,"unit",kb.stats()["units"])
            item[name] = dict(rank=next((i for i,h in enumerate(hits,1) if h[metric] == target),0),
                              top=[h["id"] for h in hits[:5]], ms=round((perf_counter()-start)*1000,3))
        results.append(item)
    if not results:
        return None
    def changed(which):
        other = "v52" if which=="v51" else "v51"
        return [r["target"] for r in results if 0<r[which]["rank"]<=5 and not 0<r[other]["rank"]<=5]
    return dict(n=len(results),v51=score(results,"v51"),v52=score(results,"v52"),
                regressions5=changed("v51"),gains5=changed("v52"),cases=results)


def coverage(kb):
    """Count units with traceable positive edges, independently checking details."""
    primary, diagnostics = set(), set()
    routes = {}
    for u in kb.search("", kind="unit", limit=kb.stats()["units"]):
        records = {e["relation_id"]:e for e in kb.detail(u["id"])["relations"]}
        for edge in u["methods"]:
            mid = edge["id"]
            raw = records[edge["relation_id"]]
            assert raw["source"] == u["id"] and raw["target"] == raw["id"] == mid
            assert raw["type"] == edge["type"] and bool((raw["evidence"] or "").strip()) == bool(edge["evidence"])
            valid = raw["type"] in {"defines","applies","diagnoses"} and bool((raw["evidence"] or "").strip())
            assert usable(edge) == valid
            assert edge["executable"] == (valid and mid in CARDS)
            if valid and (mid in CARDS or mid in MEASURES):
                (primary if mid in CARDS else diagnostics).add(u["id"])
                routes.setdefault(mid,[]).append(dict(unit=u["id"], relation=edge["relation_id"], type=edge["type"]))
    return dict(primary=len(primary), diagnostics=len(diagnostics), both=len(primary & diagnostics),
                union=len(primary | diagnostics), links=routes)


def run(kb):
    old = Baseline(kb)
    cases, anonymous = [], []
    for key in sorted(kb._records):
        unit = kb.detail(key)
        if unit["kind"] == "unit" and unit["paper_id"]:
            paper_id = unit["paper_id"]
            q = hidden_query(kb.detail(paper_id), unit, kb.held.get(paper_id))
            if q:
                assert q not in kb.detail(paper_id)["content"]
                assert q.lower() not in kb.detail(paper_id)["summary"].lower()
                assert q.lower() not in unit["title"].lower() and q.lower() not in unit["summary"].lower()
                cases.append((key,q))
                if hard := masked(q,unit):
                    anonymous.append((key,hard))
    heldout = evaluate(kb,old,cases,"id")
    if heldout:
        heldout["by_domain"] = {}
        for domain in sorted({kb.detail(key)["group"] for key,_ in cases}):
            part = [c for c in heldout["cases"] if kb.detail(c["target"])["group"]==domain]
            heldout["by_domain"][domain] = dict(n=len(part),v51=score(part,"v51"),v52=score(part,"v52"))
    return dict(corpus=kb.stats(), coverage=coverage(kb), section10=heldout, masked=evaluate(kb,old,anonymous,"id"),
                topic=evaluate(kb,old,TOPICS,"group"))


def method_transfer(kb):
    """Compare six display slots per arm on the same corpus and question.

    These are development examples, not a blind test of scientific ability.
    An unanswerable question counts as a miss. Repeated methods consume slots.
    """
    from autorerep.knowledge import transfer
    from autorerep.knowledge.retrieval import POSITIVE
    from autorerep.openlab import inspiration

    source = Path(__file__).resolve().parents[1] / "tests/inspiration_cases.json"
    questions = json.loads(source.read_text(encoding="utf-8"))
    graph = inspiration._index(kb)
    valid = {
        (uid, edge["id"]) for _, _, uid, edge in graph.rows if edge["type"] in POSITIVE
    }
    answerable = {method for _, method in valid}
    names = ("v1_general", "v1_executable_math", "v2_router")
    cases = []
    for topic, query, expected in questions:
        case = dict(
            topic=topic,
            query=query,
            expected=expected,
            answerable=bool(answerable.intersection(expected)),
        )
        for name in names:
            state = dict(
                active_hypothesis="H1",
                routes=[],
                cards={},
                grounding={},
                hub={},
                hypotheses=[dict(id="H1", claim=query, estimand="")],
            )
            if name == "v2_router":
                state["kernel_version"] = 2
                inspiration.refresh(kb, state, [])
                pairs = [
                    tuple(state["lookup"][row["index"]])
                    for row in state["hub"]["retrieval"]["candidates"]
                ]
            else:
                engine = transfer if name == "v1_general" else inspiration
                pairs = [
                    (r[1], r[3]) for r in engine.search(kb, state, [query], limit=6)
                ]
            assert len(pairs) <= 6 and set(pairs) <= valid and not state["cards"]
            rank = next(
                (i for i, (_, mid) in enumerate(pairs, 1) if mid in expected), None
            )
            case[name] = dict(rank=rank, pairs=pairs)
        cases.append(case)
    hits = {
        name: {
            f"top{k}": sum(0 < (r[name]["rank"] or 0) <= k for r in cases)
            for k in (1, 3, 5, 6)
        }
        for name in names
    }
    return dict(
        corpus=kb.stats(),
        coverage=graph.coverage,
        n=len(cases),
        answerable=sum(r["answerable"] for r in cases),
        hits=hits,
        cases=cases,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--method-transfer", action="store_true")
    args = ap.parse_args()
    metrics = (
        method_transfer(KnowledgeBase(args.corpus))
        if args.method_transfer
        else run(HeldOut(args.corpus))
    )
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.method_transfer:
        print(json.dumps({k: v for k, v in metrics.items() if k != "cases"}, indent=2))
        raise SystemExit(0)
    print(
        "Unit coverage", {k: v for k, v in metrics["coverage"].items() if k != "links"}
    )
    for label in ("section10", "masked", "topic"):
        if group := metrics[label]:
            print(label, group["n"], group["v51"], group["v52"])
            print(
                "Top-5 gains",
                len(group["gains5"]),
                "regressions",
                group["regressions5"],
            )
