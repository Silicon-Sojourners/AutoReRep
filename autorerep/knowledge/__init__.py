"""Read-only paper → unit → method graph with a small, portable example corpus."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from .cards import CARDS, NAMES_EN, NORM, STRATEGIES, UNITS
from .retrieval import Index, fields, summarize, diverse, POSITIVE
from .routing import route_methods


def _card(root: Path, name: str) -> str:
    path = (root / name).resolve()
    if path.suffix != ".md" or not path.is_relative_to(root):
        raise ValueError(f"知识条目路径超出目录或格式有误 {name}")
    content = path.read_text(encoding="utf-8-sig")
    content = re.sub(r"\A---\n.*?\n---\n", "", content, count=1, flags=re.S)
    return re.sub(r"<!-- rag-chunk: .*? -->\s*", "", content).strip()


def _summary(text: str) -> str:
    text = re.sub(r"^#+ .*$", "", text[:1200], flags=re.M)
    return " ".join(text.split())[:190]


class KnowledgeBase:
    def __init__(self, path: str | Path | None = None):
        self._records = {}
        self._links = defaultdict(list)
        self._edges = []
        self._taxonomy = {}
        self._source = "local" if path else "builtin"
        if path:
            self._read_local(Path(path).resolve())
        else:
            self._read_examples()

        documents = {key:fields(r, self._records, self._links[key], self._taxonomy)
                     for key, r in self._records.items()}
        for key, r in self._records.items():
            if r["kind"] == "unit":
                r.update(summarize(r, documents[key], self._links[key]))
        self._index = Index(documents, self._records)

    def _add(self, key, kind, title, group, content, metadata):
        if key in self._records:
            raise ValueError(f"知识条目 ID 重复 {key}")
        if kind == "method" and key in CARDS:
            metadata = {**metadata, "adapter": asdict(CARDS[key])}
        self._records[key] = dict(id=key, title=title, group=group, kind=kind,
                                  content=content, summary=_summary(content), metadata=metadata)

    def _link(self, edge_id, source, target, kind, evidence):
        edge = dict(id=edge_id, source=source, target=target, type=kind,
                    executable=target in CARDS and kind in POSITIVE and bool(str(evidence or "").strip()))
        self._edges.append(edge)
        for key, other in ((source, target), (target, source)):
            if other not in self._records:
                raise ValueError(f"关系 {edge_id} 缺少条目 {other}")
            node = self._records[other]
            self._links[key].append(dict(self._node(node), relation_id=edge_id,
                                         source=source, target=target, type=kind, evidence=evidence,
                                         executable=edge["executable"]))

    def _read_local(self, root):
        path = root / "config" / "taxonomy.yaml"
        if path.is_file() and path.resolve().is_relative_to(root):
            import yaml
            try:
                taxonomy = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                for group in ("paper_domains", "method_families"):
                    for item in taxonomy.get(group, []):
                        self._taxonomy[item["id"]] = item["name"]
            except (yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError("分类目录需要包含 id 与 name 的记录。") from exc

        def rows(name):
            with (root / "catalog" / f"{name}.jsonl").open(encoding="utf-8-sig") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)

        # Keep bibliographic evidence, not archival checksums or local PDF paths.
        fields = ("id", "version", "landing_url", "source_url", "oa_status", "page_count")
        sources = {r["paper_id"]: {k: r[k] for k in fields if k in r} for r in rows("sources")}
        for p in rows("papers"):
            key = p["id"]
            unit = "U-" + key.removeprefix("P-")
            content = _card(root, p["analysis_path"])
            p["source"] = sources.get(key)
            self._add(key, "paper", p["title_zh"], p["domain"], content, p)
            # A unit follows the analysis card's problem, operation, audit,
            # evidence, failure conditions and proposed new tests.
            blocks = re.split(r"(?m)(?=^## )", content)
            selected = [b.strip() for b in blocks if re.match(r"## (2|4|6|7|8|9|11|12|13|14)\.", b)]
            self._add(unit, "unit", p["title_zh"], p["domain"], "\n\n".join(selected) or content,
                      {**p, "id": unit, "paper_id": key})
            self._link(f"PU-{key}", key, unit, "provenance", p["analysis_path"])
        for m in rows("methods"):
            self._add(m["id"], "method", m["name_zh"], m["family"], _card(root, m["card_path"]), m)
        for r in rows("relations"):
            self._link(r["id"], "U-" + r["paper_id"].removeprefix("P-"), r["method_id"],
                       r["relation_type"], r["evidence_location"])

    def _read_examples(self):
        for key, card in CARDS.items():
            content = (f"## 计算方法\n\n{card.operation}\n\n## 待检验的假设\n\n{card.assumption}"
                       f"\n\n## 结论范围\n\n{card.limit}")
            self._add(key, "method", card.title, key.split("-")[1], content,
                      {"origin": "builtin", "name_en": NAMES_EN[key]})
        for strategy, (title, text) in UNITS.items():
            unit = f"U-{strategy}"
            self._add(unit, "unit", title, "示例", text, {"origin": "builtin"})
            for method in (*STRATEGIES[strategy][:2], NORM):
                self._link(f"{unit}-{method}", unit, method, "applies", CARDS[method].operation)

    @staticmethod
    def _node(r):
        node = {k:r[k] for k in ("id","title","kind","group")}
        if r["kind"] == "method":
            node["executable"] = r["id"] in CARDS
        else:
            if r["metadata"].get("collection"):
                node.update(collection=r["metadata"]["collection"], venue=r["metadata"].get("venue"))
            node["subtopic"] = r["metadata"].get("subtopic","")
            node["evidence_role"] = r["metadata"].get("evidence_role")
        return node

    def stats(self):
        counts = Counter(r["kind"] for r in self._records.values())
        return dict(papers=counts["paper"], units=counts["unit"], methods=counts["method"],
                    relations=sum(e["type"] != "provenance" for e in self._edges), source=self._source)

    def graph(self):
        def labels(kind):
            keys = {r["group"] for r in self._records.values() if r["kind"] == kind}
            return [dict(id=k, title=self._taxonomy.get(k,k)) for k in sorted(keys)]
        return dict(nodes=[self._node(r) for r in self._records.values()], edges=self._edges,
                    domains=labels("unit"), families=labels("method"), stats=self.stats())

    def detail(self, id: str):
        r = self._records.get(id)
        if r:
            return {**r, "relations": self._links[id]}

    def _search(self, query, kind, limit, **options):
        hits = []
        for key, snippet, match in self._index.rank(query,kind,**options)[:max(0,limit)]:
            r = self._records[key]
            item = self._node(r)
            if r["kind"] == "unit":
                item.update({k:r[k] for k in ("domain","paper_id","facets","methods")})
            hits.append(dict(**item, score=match["score"], match=match, summary=snippet))
        return hits

    def search(self, query: str, kind: str | None = None, limit: int = 30):
        return self._search(query, kind, limit)

    def recommend(self, query: str, limit: int = 6):
        return diverse(self.search(query, "unit", self.stats()["units"]), limit)

    def route(self, query: str, task: dict, strategy: str, preferred: str | None = None, unit_ids=()):
        """Preserve exactly which unit supplied a method, even for supplementary sources."""
        wanted = {NORM,*STRATEGIES[strategy][:2]}
        units = [u for u in self._records.values() if u["kind"] == "unit"]
        allowed, rejected = set(), Counter()
        for u in units:
            mismatch = self._incompatible(u, wanted, task)
            if mismatch:
                rejected[mismatch] += 1
            else:
                allowed.add(u["id"])
        hits = self._search(query,"unit",len(allowed),allowed=allowed,include_unmatched=True)
        lookup = {r["id"]:r for r in hits}
        for hit in hits:
            if not hit["match"]["score"]:
                hit["match"]["reason"] = "方法来源补查，未匹配问题词项"
        order = dict.fromkeys([*unit_ids,*lookup])
        ranked = [lookup[uid] for uid in order if uid in lookup]
        result = route_methods(self, ranked, query, task, strategy, preferred, unit_ids)
        result["retrieval"] = dict(total=len(units), compatible=len(allowed), excluded=dict(rejected),
                                   profile="BM25F/6 · 5.3", requested=list(unit_ids),
                                   unit_fields="旧卡以问题、方法、实验、结果和局限段落近似对象与机制，未声明的单元接口和快照身份无从认定。")
        return result

    @staticmethod
    def _incompatible(unit, wanted, task):
        """Only declared interface restrictions exclude a legacy unit at this stage."""
        if not any(m["id"] in wanted and m["executable"] for m in unit["methods"]):
            return "no_supported_link"
        # The fixed-readout adapters all require the same four interfaces.
        if any(task.get(name) is False for name in ("paired","labels","linear_head","modifiable")):
            return "task_interface"
        profile = unit["metadata"].get("unit_profile") or {}
        for field in ("object_type","relation_type","snapshot_id","action"):
            if field in profile and profile[field] != task.get(field):
                return field
        for io in ("read","write"):
            if not set(profile.get(io,())).issubset(task.get(io,())):
                return io
        return None
