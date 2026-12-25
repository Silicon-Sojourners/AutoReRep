"""Offline contract of the portable skill. Run directly with standard Python."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "AutoReRep-Skill" / "autorerep"


def cli(*args, check=True):
    # Isolation and -S ensure no hidden imports from AutoReRep or site packages.
    return subprocess.run(
        [sys.executable, "-I", "-S", SKILL / "scripts/kb.py", *args],
        cwd=SKILL.parent,
        encoding="utf-8",
        capture_output=True,
        check=check,
    )


class PortableLibrary(unittest.TestCase):
    def test_paper_scope(self):
        stats = json.loads(cli("stats").stdout)
        self.assertEqual((stats["units"], stats["methods"], stats["relations"]), (252, 150, 1044))
        self.assertEqual(stats["relation_types"]["contrasts"], 374)
        self.assertEqual(stats["groups"]["D07"]["count"], 36)
        self.assertNotIn("D08", stats["groups"])

    def test_search_and_source_line(self):
        for query in ("谱定理", "spectral theorem"):
            result = json.loads(
                cli("search", query, "--kind", "method", "--group", "f03", "--limit", "1").stdout
            )
            self.assertEqual(len(result["results"]), 1)
            hit = result["results"][0]
            self.assertEqual(hit["id"], "M-F03-001")
            body = (SKILL / "knowledge/AutoReRep-252" / hit["path"]).read_text(encoding="utf-8")
            self.assertIn(hit["excerpt"], body.splitlines()[hit["line"] - 1])

    def test_contrast_is_bidirectional_and_traceable(self):
        for key, neighbor in (("P-D01-012", "M-F06-003"), ("M-F06-003", "U-D01-012")):
            links = json.loads(cli("links", key, "--relation", "contrasts", "--limit", "100").stdout)
            self.assertTrue(all(link["relation"] == "contrasts" for link in links["results"]))
            self.assertIn(
                ("R-000231", neighbor), [(link["id"], link["to"]["id"]) for link in links["results"]]
            )
        edge = json.loads(cli("read", "R-000231").stdout)
        self.assertEqual(edge["relation_type"], "contrasts")
        self.assertIn("Eqs.", edge["evidence_location"])
        self.assertEqual(edge["source"]["paper_id"], edge["paper_id"])

    def test_section_and_paging(self):
        page = cli("read", "u-d01-001", "--section", "12", "--lines", "2").stdout.splitlines()
        meta = json.loads(page[0])
        self.assertEqual(meta["source"]["paper_id"], "P-D01-001")
        self.assertIn("## 12.", page[1])
        self.assertEqual(meta["next_line"], meta["sections"]["12"] + 2)
        remaining = cli(
            "read", "P-D01-001", "--section", "12", "--start", str(meta["next_line"]), "--lines", "999"
        ).stdout
        self.assertNotIn(" | ## 13.", remaining)
        self.assertIsNone(json.loads(remaining.splitlines()[0])["next_line"])

    def test_unknown_card_and_out_of_scope_section(self):
        for args in (("read", "U-D08-001"), ("read", "M-F03-001", "--section", "99")):
            run = cli(*args, check=False)
            self.assertEqual(run.returncode, 2)
            self.assertNotIn("Traceback", run.stderr)


if __name__ == "__main__":
    unittest.main()
