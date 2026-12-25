"""Install into a disposable project and run the copied skill from another directory."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SOURCE = Path(__file__).resolve().parents[1] / "AutoReRep-Skill"


def invoke(script, *args, cwd):
    return subprocess.run(
        [sys.executable, "-I", "-S", script, *args],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
    )


@pytest.mark.parametrize("host,folder", [("codex", ".agents"), ("claude", ".claude")])
def test_standalone_copy(tmp_path, host, folder):
    project = tmp_path / "study with spaces"
    project.mkdir()
    cmd = [SOURCE / "install.py", host, "--project", project]
    result = invoke(*cmd, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    root = project / folder / "skills" / "autorerep"
    entry = root / "SKILL.md"
    header, body = entry.read_text("utf-8").split("---\n")[1:3]
    meta = yaml.safe_load(header)
    assert meta["name"] == root.name and meta["description"].strip()
    for name in ("research-cycle", "evidence-hub", "field-notes"):
        link = f"references/{name}.md"
        assert link in body and (root / link).is_file()
    ui = yaml.safe_load((root / "agents/openai.yaml").read_text("utf-8"))["interface"]
    assert (root / ui["icon_large"]).is_file()
    script = root / "scripts/kb.py"
    stats = invoke(script, "stats", cwd=tmp_path)
    assert stats.returncode == 0 and json.loads(stats.stdout)["units"] == 252
    card = invoke(script, "read", "R-000231", cwd=tmp_path)
    assert json.loads(card.stdout)["method_id"] == "M-F06-003"
    entry.write_text("local changes", encoding="utf-8")
    assert invoke(*cmd, cwd=tmp_path).returncode != 0
    assert entry.read_text("utf-8") == "local changes"


def test_catalog_is_shared_with_workbench(tmp_path, monkeypatch):
    from autorerep.knowledge import KnowledgeBase
    from autorerep.local import Workspace

    monkeypatch.delenv("AUTOREREP_KB", raising=False)
    ws = Workspace(tmp_path)
    path = SOURCE / "autorerep/knowledge/AutoReRep-252"
    assert Path(ws.config["kb_path"]).samefile(path)
    stats = KnowledgeBase(path).stats()
    assert (stats["papers"], stats["units"], stats["methods"], stats["relations"]) == (
        252, 252, 150, 1044,
    )
