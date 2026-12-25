"""Source startup must not need npm or network when a usable UI is available."""

import os
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

from tools import start_local


def test_dependencies_checked_even_at_fixed_product_version(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nversion = "1.0.0"\ndependencies = ["packageA>=3,<4", "packageB>=1"]',
        encoding="utf8",
    )
    installed = {"autorerep": "1.0.0", "packageA": "3.5"}

    def version(name):
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(metadata, "version", version)
    assert not start_local.dependencies_ready(tmp_path)
    installed["packageB"] = "1.2"
    assert start_local.dependencies_ready(tmp_path)
    installed["packageA"] = "4.0"
    assert not start_local.dependencies_ready(tmp_path)


def fixture_ui(web):
    (web / "src").mkdir()
    (web / "dist").mkdir()
    source = web / "src" / "main.ts"
    source.write_text("edited", encoding="utf8")
    index = web / "dist" / "index.html"
    index.write_text("previous", encoding="utf8")
    os.utime(index, (100, 100))
    os.utime(source, (200, 200))
    return index


def test_current_checkout_launches_without_install_or_build(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    index = fixture_ui(web)
    os.utime(index, (300, 300))
    monkeypatch.setattr(start_local, "ROOT", tmp_path)
    monkeypatch.setattr(start_local, "dependencies_ready", lambda *_: True)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected subprocess"))
    start_local.main()


def test_missing_npm_keeps_working_build_and_explains_fallback(tmp_path, monkeypatch, capsys):
    index = fixture_ui(tmp_path)
    monkeypatch.setattr(start_local.shutil, "which", lambda *_: None)
    start_local.ensure_ui(tmp_path)
    assert index.read_text(encoding="utf8") == "previous"
    assert "previous build" in capsys.readouterr().err
    index.unlink()
    with pytest.raises(FileNotFoundError):
        start_local.ensure_ui(tmp_path)


@pytest.mark.parametrize("build_succeeds", [True, False])
def test_stale_build_swaps_only_when_complete(tmp_path, monkeypatch, build_succeeds):
    index = fixture_ui(tmp_path)
    calls = []

    def run(command, cwd, check):
        calls.append(command[1])
        assert check and cwd == tmp_path
        assert index.read_text(encoding="utf8") == "previous"
        if command[1] == "run":
            staged = Path(cwd) / command[-1]
            staged.mkdir()
            (staged / "index.html").write_text("ready", encoding="utf8")
            if not build_succeeds:
                raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(start_local.shutil, "which", lambda *_: "npm")
    monkeypatch.setattr(subprocess, "run", run)
    start_local.ensure_ui(tmp_path)
    assert index.read_text(encoding="utf8") == ("ready" if build_succeeds else "previous")
    assert calls == ["ci", "run"]
    assert not list(tmp_path.glob(".autorerep-build-*"))
