"""The standalone launcher must not write past the workbench's study queue."""

import sys

import pytest

from tools import run_repository as cli


def test_registered_project_never_enters_the_legacy_launcher(monkeypatch):
    monkeypatch.setattr(cli, "Workspace", object)
    monkeypatch.setattr(cli, "source_info", lambda *_: {"registered": True})
    monkeypatch.setattr(
        sys, "argv", ["run_repository", "example", "--goal", "Improve accuracy"]
    )
    with pytest.raises(SystemExit, match="/api/projects/example/start"):
        cli.main()


@pytest.mark.parametrize(
    "option", ["--readout", "--resume", "--continue-goal", "--fresh-panels"]
)
def test_registered_study_cannot_be_mutated_outside_workbench(
    tmp_path, monkeypatch, option
):
    monkeypatch.setattr(cli, "Workspace", object)
    directory = tmp_path / "abc"
    directory.mkdir()
    monkeypatch.setattr(cli, "run_dir", lambda *_: directory)
    monkeypatch.setattr(sys, "argv", ["run_repository", "abc", "--resume", option])
    journal = directory / "run.json"
    journal.write_text(
        '{"id":"abc","lab":{"kind":"autonomous"},"status":"completed","study_results":{"review":"saved"}}',
        encoding="utf8",
    )
    pause = directory / "pause"
    pause.touch()
    original = journal.read_bytes()
    with pytest.raises(SystemExit, match="#run/abc/overview"):
        cli.main()
    assert pause.exists()
    assert journal.read_bytes() == original


def test_mismatched_legacy_journal_cannot_be_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "Workspace", object)
    monkeypatch.setattr(cli, "run_dir", lambda *_: tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_repository", "abc", "--resume"])
    journal = tmp_path / "study.json"
    journal.write_text('{"id":"other","status":"paused"}', encoding="utf8")
    pause = tmp_path / "pause"
    pause.touch()
    with pytest.raises(SystemExit, match="left unchanged"):
        cli.main()
    assert pause.exists()
