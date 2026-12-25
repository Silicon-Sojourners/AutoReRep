"""From an indexed problem to inspectable, cited methodological choices."""
from .companions import MEASURES, POSITIVE
from .knowledge.cards import CARDS


def usable(edge):
    return edge["type"] in POSITIVE and bool(edge["evidence"].strip())


def options(kb, query, limit=5):
    """Diversify thematic hits, then fill missing operations from positive, located edges."""
    items = {u["id"]: u for u in kb.recommend(query, limit)}
    initial_count = len(items)
    remaining = set(MEASURES) | set(CARDS)
    def cover(unit):
        for m in unit["methods"]:
            if usable(m):
                remaining.discard(m["id"])
    for u in items.values():
        cover(u)
    ranked = kb.search(query, "unit", kb.stats()["units"])
    known = {u["id"] for u in ranked}
    if len(known) < kb.stats()["units"]:
        ranked += [u for u in kb.search("", "unit",kb.stats()["units"]) if u["id"] not in known]
    for u in ranked:
        if not remaining:
            break
        if any(m["id"] in remaining and usable(m) for m in u["methods"]):
            cover(u)
            items[u["id"]] = u
    return [dict(id=u["id"], title=u["title"], domain=u["domain"], problem=u["facets"].get("problem","")[:100],
                 matched=u.get("match",{}).get("reason","")[:90] if i<initial_count else "补查具体方法的来源",
                 operations={m["id"]: CARDS[m["id"]].title for m in u["methods"] if usable(m) and m["id"] in CARDS},
                 diagnostics={m["id"]: MEASURES[m["id"]][0] for m in u["methods"] if usable(m) and m["id"] in MEASURES})
            for i,u in enumerate(items.values())]


def inspect(kb, ids):
    units = []
    for uid in dict.fromkeys(ids):
        u = kb.detail(uid)
        if not u or u["kind"] != "unit":
            continue
        positions = {e["relation_id"]:e["evidence"] for e in u["relations"] if e["kind"]=="method"}
        edges = [dict(id=m["id"],title=m["title"],type=m["type"],evidence=positions.get(m["relation_id"],m["evidence"]),
                      role="boundary" if not usable(m) else "diagnostic" if m["id"] in MEASURES
                      else "operation" if m["id"] in CARDS else "reading")
                 for m in u["methods"]]
        units.append(dict(id=uid,title=u["title"], domain=u["group"],paper_id=u.get("paper_id"),
                          facets={k:v[:190] for k,v in u.get("facets",{}).items() if v},methods=edges))
    return units


def attach(proposal, record):
    """Only preserve declared transfers whose unit and exact edge were actually read."""
    reads = {u["id"]:u for call in record.get("tools", []) if call["name"] == "read_units"
             for u in call["result"] or []}
    seen = set()
    accepted = []
    for ref in proposal.pop("references",[]):
        uid, mid = ref["unit_id"], ref["method_id"]
        unit = reads.get(uid)
        if not unit or (uid, mid) in seen:
            continue
        edge = next((e for e in unit["methods"] if e["id"]==mid and e["role"]!="boundary"), None)
        if not edge:
            continue
        seen.add((uid,mid))
        accepted.append(dict(**ref,title=unit["title"],paper_id=unit["paper_id"],domain=unit["domain"],
                             method=edge["title"],role=edge["role"],evidence=edge["evidence"],
                             source_limit=unit["facets"].get("limit",""),relation=edge["type"]))
    proposal["transfers"] = accepted
    return proposal

def digest(name, result, sent):
    """Use a compact, deduplicated tool reply. Full location strings stay in the local journal."""
    if not result:
        return result
    if name == "read_method":
        return dict(id=result.get("id"), title=result.get("title"), excerpt=result.get("excerpt","")[:380],
                    adapter=result.get("adapter")) if "id" in result else result
    if name not in ("search_units","read_units"):
        return result
    out = []
    for u in result:
        tag = name, u["id"]
        if tag in sent:
            continue
        sent.add(tag)
        if name == "search_units":
            out.append(dict(unit=u["id"],title=u["title"][:42],problem=u["problem"][:48],operations=u["operations"],diagnostics=u["diagnostics"]))
        else:
            out.append(dict(id=u["id"],title=u["title"],
                            facets={k:v[:102] for k,v in u["facets"].items()
                                    if k in ("problem","operation","limit","transfer")},
                            methods=[[e["id"],e["role"],MEASURES[e["id"]][0] if e["role"]=="diagnostic" else e["title"][:16],e["evidence"][:90]] for e in u["methods"]]))
    return out or "同一批结果已经提供。"

def routes_read(record):
    """A compact list of choices helps prevent mixing up units and methods across papers."""
    return sorted({f"{u['id']} → {m['id']} {m['role']} " +
                   (MEASURES[m["id"]][0] if m["role"]=="diagnostic" else CARDS[m["id"]].title)
                   for call in record.get("tools",[]) if call["name"]=="read_units"
                   for u in call["result"] or [] for m in u["methods"] if m["role"] in ("diagnostic","operation")})
