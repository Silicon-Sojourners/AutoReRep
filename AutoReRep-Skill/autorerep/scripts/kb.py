"""Read AutoReRep cards and their evidence links offline. Python 3.11+, stdlib only."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "knowledge" / "AutoReRep-252"
RELATIONS = ("applies", "defines", "diagnoses", "contrasts")
HEADING = re.compile(r"^## (\d+)\.", re.MULTILINE)


def rows(root, table):
    with (root / "catalog" / f"{table}.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def unit(paper):
    return "U-" + paper.removeprefix("P-")


def identifier(value):
    value = value.strip().upper()
    return unit(value) if value.startswith("P-") else value


class Library:
    def __init__(self, base, extra=None):
        self.cards, self.paths, self.sources, self.edges, self.groups = {}, {}, {}, {}, {}
        self.by_card = defaultdict(list)
        for root in (base, extra):
            if root is None:
                continue
            root = root.resolve()
            # These catalogs ship with a two-line id/name taxonomy.
            taxonomy = (root / "config/taxonomy.yaml").read_text(encoding="utf-8-sig")
            self.groups.update(re.findall(r"- id: ([FD]\d+)\s+name: (.+)", taxonomy))
            for source in rows(root, "sources"):
                self.sources[source["paper_id"]] = source
            for row in rows(root, "papers"):
                self.add(
                    root,
                    unit(row["id"]),
                    row["analysis_path"],
                    {
                        "kind": "unit",
                        "paper_id": row["id"],
                        "group": row["domain"],
                        "title": row["title_original"],
                        "zh": row["title_zh"],
                        "topic": row["subtopic"],
                        "role": row["evidence_role"],
                        "status": row["record_status"],
                    },
                )
            if (root / "catalog/methods.jsonl").exists() or root == base.resolve():
                for row in rows(root, "methods"):
                    self.add(
                        root,
                        row["id"],
                        row["card_path"],
                        {
                            "kind": "method",
                            "group": row["family"],
                            "title": row["name_en"],
                            "zh": row["name_zh"],
                        },
                    )
            for edge in rows(root, "relations"):
                if edge["id"] in self.edges:
                    raise ValueError(f"Duplicate relation {edge['id']}")
                self.edges[edge["id"]] = edge
                for key in (unit(edge["paper_id"]), edge["method_id"]):
                    self.require(key)
                    self.by_card[key].append(edge)

    def add(self, root, key, relative, meta):
        path = (root / relative).resolve()
        if key in self.cards:
            raise ValueError(f"Duplicate ID {key}. Supply the unmerged extension only.")
        if not path.is_relative_to(root) or path.suffix != ".md" or not path.is_file():
            raise ValueError(f"Missing or invalid card {relative}")
        self.cards[key] = dict(id=key, path=relative, **meta)
        self.paths[key] = path

    def require(self, key):
        if key not in self.cards:
            raise ValueError(f"Unknown card {key} in the selected library")
        return self.cards[key]

    def stats(self):
        counts = Counter(card["group"] for card in self.cards.values())
        return {
            "units": sum(c["kind"] == "unit" for c in self.cards.values()),
            "methods": sum(c["kind"] == "method" for c in self.cards.values()),
            "relations": len(self.edges),
            "relation_types": Counter(e["relation_type"] for e in self.edges.values()),
            "groups": {k: {"name": self.groups.get(k), "count": n} for k, n in sorted(counts.items())},
        }

    def links(self, key, relation):
        self.require(key)
        for edge in self.by_card[key]:
            if relation and edge["relation_type"] != relation:
                continue
            other = unit(edge["paper_id"]) if key == edge["method_id"] else edge["method_id"]
            yield {"id": edge["id"], "relation": edge["relation_type"], "to": self.cards[other]}

    def read(self, key, section, start, lines):
        if key in self.edges:
            edge = self.edges[key]
            return {
                **edge,
                "unit": self.cards[unit(edge["paper_id"])],
                "source": self.sources[edge["paper_id"]],
            }
        meta = self.require(key).copy()
        if "paper_id" in meta:
            meta["source"] = self.sources[meta["paper_id"]]
        body = self.paths[key].read_text(encoding="utf-8-sig").splitlines()
        headings = {int(m[1]): i for i, line in enumerate(body, 1) if (m := HEADING.match(line))}
        if section is not None and section not in headings:
            raise ValueError(f"Unknown section. Available: {list(headings)}")
        first = headings.get(section, 1)
        last = len(body)
        if section:
            last = next((i for i in range(first, last) if body[i].startswith("## ")), last)
        start = start or first
        if not first <= start <= last:
            raise ValueError(f"--start must be an absolute card line in {first}..{last}")
        stop = min(start + lines - 1, last)
        meta.update(sections=headings, next_line=stop + 1 if stop < last else None)
        print(json.dumps(meta, ensure_ascii=False))
        for i in range(start, stop + 1):
            print(f"{i:4} | {body[i - 1]}")


def terms(query):
    stop = {"the", "on", "of", "for", "and", "in", "is", "to", "with", "如何", "研究", "方法"}
    for word in re.findall(r"[a-z][a-z0-9]+|[\u3400-\u9fff]+", query.lower()):
        if word.isascii():
            if word not in stop:
                yield rf"(?<![a-z0-9]){word}(?![a-z0-9])"
        else:
            for i in range(max(1, len(word) - 1)):
                if word[i : i + 2] not in stop:
                    yield word[i : i + 2]


def search(kb, query, kind, group):
    """Query-local, field-weighted lexical ranking. Scores are for retrieval only."""
    if group and group not in kb.groups:
        raise ValueError("Unknown group. Run stats to list available IDs.")
    query = query.strip().lower()
    if not query:
        raise ValueError("Supply a nonempty search query")
    if re.fullmatch(r"[pum]-[df]\d+-\d+", query):
        card = kb.require(identifier(query))
        if kind in ("all", card["kind"]) and group in (None, card["group"]):
            return [card]
        return []
    patterns = [re.compile(t) for t in sorted(set(terms(query)))]
    phrase_pattern = re.compile(
        rf"(?<![a-z0-9]){re.escape(query)}(?![a-z0-9])" if query.isascii() else re.escape(query)
    )
    if not patterns:
        raise ValueError("Supply a descriptive keyword or card ID")
    hits, frequency = [], Counter()
    total = 0
    for key, card in kb.cards.items():
        if kind not in ("all", card["kind"]) or group not in (None, card["group"]):
            continue
        total += 1
        title = f"{card['title']} {card['zh']} {card.get('topic', '')}".lower()
        text = kb.paths[key].read_text(encoding="utf-8-sig")
        first = HEADING.search(text)
        start = first.start() if first else 0
        body = text[start:].partition("\n## 参考文献")[0].lower()
        weights = {}
        best = None
        title_terms = 0
        for pattern in patterns:
            count = len(pattern.findall(body))
            in_title = bool(pattern.search(title))
            title_terms += in_title
            tf = 5 * in_title + count / (0.5 + len(body) / 20000)
            if tf:
                weights[pattern] = 2.4 * tf / (1.4 + tf)
                frequency[pattern] += 1
            if count and (best is None or tf > best[0]):
                best = (tf, pattern.search(body).start())
        if not weights:
            continue
        phrase = phrase_pattern.search(body)
        bonus = 6 if phrase_pattern.search(title) else 2 if phrase else 0
        bonus += 3 * title_terms / len(patterns)
        result = card.copy()
        if best:
            at = start + (phrase.start() if phrase else best[1])
            result["line"] = text.count("\n", 0, at) + 1
            left = max(text.rfind("\n", 0, at) + 1, at - 45)
            result["excerpt"] = text[left : at + 100].split("\n", 1)[0]
        hits.append((result, weights, bonus))

    for result, weights, bonus in hits:
        relevance = sum(w * math.log((total + 1) / (frequency[p] + 0.5)) for p, w in weights.items())
        result["score"] = round(relevance + bonus, 3)
    return sorted((h[0] for h in hits), key=lambda h: (-h["score"], h["id"]))


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DEFAULT, help="Root of the base card library")
    parser.add_argument("--extra", type=Path, help="Optional unmerged extension directory")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("stats", help="Count cards and list domain/family IDs")
    find = subs.add_parser("search", help="Search Chinese or English keywords")
    find.add_argument("query")
    find.add_argument("--kind", choices=("all", "unit", "method"), default="all")
    find.add_argument("--group", type=str.upper, help="Domain Dxx or method family Fxx")
    links = subs.add_parser("links", help="Follow typed edges from a unit, paper or method")
    links.add_argument("id", type=identifier)
    links.add_argument("--relation", choices=RELATIONS)
    for sub, limit in ((find, 6), (links, 10)):
        sub.add_argument("--limit", type=positive, default=limit)
    read = subs.add_parser("read", help="Show original numbered card lines or one relation's evidence")
    read.add_argument("id", type=identifier)
    read.add_argument("--section", type=positive)
    read.add_argument("--start", type=positive, help="Absolute line, including within a section")
    read.add_argument("--lines", type=positive, default=80)
    args = parser.parse_args()
    try:
        kb = Library(args.library, args.extra)
        if args.action == "stats":
            result = kb.stats()
        elif args.action == "read":
            result = kb.read(args.id, args.section, args.start, args.lines)
        else:
            if args.action == "search":
                records = search(kb, args.query, args.kind, args.group)
            else:
                records = list(kb.links(args.id, args.relation))
            result = {"matches": len(records), "results": records[: args.limit]}
        if result is not None:
            print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
