"""Field-aware local retrieval. Scores order references, never scientific evidence."""
from collections import Counter
import math
import re
import unicodedata

from .cards import CARDS, NAMES_EN


FIELDS = {
    "title": "题名", "author": "作者", "topic": "方向", "method": "方法关联", "boundary": "边界引用",
    "problem": "问题", "operation": "操作", "experiment": "实验", "evidence": "证据",
    "limit": "局限", "transfer": "迁移条件", "prediction": "预测", "body": "正文",
}
SECTIONS = {2:"problem", 4:"operation", 7:"experiment", 11:"evidence",
            12:"limit", 13:"transfer", 14:"prediction"}
WEIGHT = dict(title=4.8, author=.4, topic=3.4, method=2.2, boundary=.45, problem=2.3,
              operation=2., experiment=1.4, evidence=1.5, limit=1.3, transfer=1.4,
              prediction=1.25, body=.75)
CHANNEL = {
    "semantic": ("title","topic","author","body","id"),
    "mechanism": ("operation","prediction"), "object": ("problem",),
    "relation": ("method",), "process": ("experiment","evidence"),
    "boundary": ("limit","transfer","boundary"),
}
CHANNELS = {name:channel for channel,names in CHANNEL.items() for name in names}
POSITIVE = {"applies", "defines", "diagnoses"}


def fields(r, records, links, taxonomy):
    meta = r["metadata"]
    out = {
        "title": " ".join([r["title"], meta.get("title_original", ""), meta.get("name_en", ""),
                           meta.get("adapter", {}).get("title", "")]),
        "topic": " ".join([r["group"], taxonomy.get(r["group"], ""), meta.get("subtopic", "")]),
    }
    if meta.get("authors"):
        out["author"] = " ".join(meta["authors"])
    if r["kind"] != "unit":
        return {**out, "body":r["content"]}
    for edge in links:
        if edge["kind"] != "method":
            continue
        key = edge["id"]
        located = (edge["evidence"] or "").strip()
        label = "method" if edge["type"] in POSITIVE and located else "boundary"
        alias = [CARDS[key].title, NAMES_EN[key]] if key in CARDS else []
        heading = [key, edge["title"], records[key]["metadata"].get("name_en",""), *alias]
        out[label] = out.get(label,"") + " " + " ".join(heading)
    for block in re.split(r"(?m)(?=^## )", r["content"]):
        head, _, text = block.partition("\n")
        m = re.match(r"## (\d+)\.", head)
        name = SECTIONS.get(int(m[1])) if m else None
        if name:
            out[name] = text.strip()
        else:
            out["body"] = out.get("body","") + " " + block
    if "problem" not in out:
        out["problem"] = r["summary"]
    return out


def quote(text, limit=154):
    """A short source excerpt, retaining an explicit truncation marker."""
    clean = " ".join(text.replace("**","").replace(chr(96),"").split())
    return clean if len(clean) <= limit else clean[:limit - 1] + "…"


def summarize(r, sections, links):
    methods = []
    for edge in links:
        if edge["kind"] == "method":
            methods.append(dict(id=edge["id"], title=edge["title"], type=edge["type"],
                                relation_id=edge["relation_id"], evidence=quote(edge["evidence"] or ""),
                                executable=edge["executable"]))
    return dict(domain=r["group"], subtopic=r["metadata"].get("subtopic",""),
                paper_id=r["metadata"].get("paper_id"), evidence_role=r["metadata"].get("evidence_role"),
                facets={k:quote(sections.get(k,"")) for k in SECTIONS.values()}, methods=methods)


TOKEN = re.compile(r"[a-z][a-z0-9]+|[\u3400-\u9fff]+")
STOP = set("the for on of in a at is it as an to by with from this each that or if does and when how can are "
           "是否 如何 一个 哪些 进行 可以 通过 需要 研究 方法 模型 表征 其中 的是 以及 下的 分别 使用".split())


def terms(text):
    for word in TOKEN.findall(unicodedata.normalize("NFKC",text).lower()):
        if word.isascii():
            if word not in STOP:
                yield word
        else:
            for i in range(len(word)-1):
                if word[i:i+2] not in STOP:
                    yield word[i:i+2]


class Index:
    """Fielded BM25 with length normalization within each field and node type."""
    def __init__(self, documents, records):
        self.docs = documents
        self.lower = {}
        self.records = records
        counts, lengths, df = Counter(), Counter(), Counter()
        tf = {}
        for key, parts in documents.items():
            kind = records[key]["kind"]
            counts[kind] += 1
            self.lower[key] = {field:text.lower() for field,text in parts.items()}
            tf[key] = {}
            seen = set()
            for field, text in parts.items():
                words = Counter(terms(text))
                lengths[kind,field] += words.total()
                tf[key][field] = words
                seen.update(words)
            df.update((kind,w) for w in seen)
        self.weights = {}
        for key, kinds in tf.items():
            kind = records[key]["kind"]
            tf[key] = None
            n = counts[kind]
            merged, strongest = {}, {}
            for field, words in kinds.items():
                norm = .4 + .6 * words.total() * n / max(1,lengths[kind,field])
                for term, f in words.items():
                    contribution = WEIGHT[field] * f / norm
                    merged[term] = merged.get(term,0) + contribution
                    if term not in strongest or strongest[term][0] < contribution:
                        strongest[term] = (contribution,field)
            self.weights[key] = {w:(math.log((n+1)/(df[kind,w]+.5))*2.4*x/(1.4+x), strongest[w][1])
                                 for w,x in merged.items()}

    def rank(self, text, kind=None, allowed=None, include_unmatched=False):
        q = text.strip().lower()
        query = set(terms(q))
        exact_id = bool(re.fullmatch(r"[pum]-[df]\d+-\d+", q))
        pattern = re.escape(q)
        if q.isascii() and q.isalnum():
            pattern = rf"(?<![a-z0-9]){pattern}(?![a-z0-9])"
        phrase = re.compile(pattern)
        hits = []
        for key, weights in self.weights.items():
            if allowed is not None and key not in allowed:
                continue
            r = self.records[key]
            if kind and kind != "all" and kind != r["kind"]:
                continue
            if exact_id and q != key.lower() and not any(
                    m["id"].lower() == q for m in r.get("methods",())):
                continue
            sections = self.docs[key]
            matched = sorted(((weights[t][0], t, weights[t][1]) for t in query & weights.keys()), reverse=True)
            factors = {name:0.0 for name in CHANNEL}
            for val,_,field in matched:
                factors[CHANNELS[field]] += val
            fields_hit = list(dict.fromkeys(field for _,_,field in matched))
            snippet = r["summary"]
            if q:
                if q in key.lower():
                    factors["semantic"] += 500 if q == key.lower() else 65
                    fields_hit.insert(0,"id")
                for name, lower in self.lower[key].items():
                    if q not in lower or (name=="author" and len(q)<=3):
                        continue
                    found = phrase.search(lower)
                    if not found:
                        continue
                    factors[CHANNELS[name]] += 6 * WEIGHT[name]
                    if name not in fields_hit:
                        fields_hit.append(name)
                    if name in ("body",*SECTIONS.values()) and q not in snippet.lower():
                        snippet = quote(sections[name][max(0,found.start()-40):found.end()+98])
                    break
            score = sum(factors.values())
            if q and not score and not include_unmatched:
                continue
            fields_hit = fields_hit[:4]
            significant = [term for _,term,_ in matched[:5]]
            reason = "、".join(FIELDS.get(name,"编号") for name in fields_hit)
            if significant:
                reason += " · " + " / ".join(significant)
            match = dict(fields=fields_hit, terms=significant, reason=reason, score=round(score,4),
                         factors={k:round(v,4) for k,v in factors.items()})
            hits.append((key, snippet, match))
        return sorted(hits,key=lambda x:(-x[2]["score"],x[0]))


def diverse(hits, limit):
    """Keep the leading answer. Cover missing roles among comparably relevant results."""
    # An irrelevant application must never push out a relevant boundary citation.
    if not hits or limit < 1:
        return []
    pool = [h for h in hits if h["score"] >= .25 * hits[0]["score"]]
    chosen = []

    def take(why, match):
        if len(chosen) >= limit:
            return
        for i, item in enumerate(pool):
            if match(item):
                chosen.append(pool.pop(i))
                item["match"]["selection"] = why
                return

    take("问题匹配", lambda h: True)
    def linked(h):
        return any(m["executable"] for m in h["methods"])

    def boundary(h):
        return h["evidence_role"] == "benchmark_failure" or any(
            m["type"] == "contrasts" for m in h["methods"])

    if not any(map(linked,chosen)):
        take("已有数值操作", linked)
    if not any(map(boundary,chosen)):
        take("边界与失败条件", boundary)
    while pool and len(chosen) < limit:
        used = {e["id"] for h in chosen for e in h["methods"] if e["executable"]}
        roles = {h["evidence_role"] for h in chosen}
        relations = {e["type"] for h in chosen for e in h["methods"]}
        topics = {h["subtopic"] for h in chosen}

        def preference(h):
            methods = {e["id"] for e in h["methods"] if e["executable"]}
            value = h["score"] / max(hits[0]["score"],1)
            if methods - used:
                value += .2
            if h["evidence_role"] not in roles:
                value += .11
            if {e["type"] for e in h["methods"]} - relations:
                value += .08
            if h["subtopic"] not in topics:
                value += .06
            return -value, h["id"]

        item = min(pool,key=preference)
        take("补充方法与证据视角", lambda h:h is item)
    return chosen
