"""Small local workspace. The resident filesystem is the run journal."""

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
DEFAULT_MODEL = "deepseek-flash"
# Windows disallows renaming a file while a concurrent dashboard read holds it.
_journal_lock = Lock()


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_json(path):
    with _journal_lock:
        content = path.read_text(encoding="utf-8")
    return json.loads(content)


def read_record(path):
    """Some archived measurements have a valid identity but no scheduler state."""
    record = read_json(path)
    if not isinstance(record, dict) or record.get("id") != path.parent.name:
        raise ValueError("Invalid journal identity")
    return record


def require_status(record):
    if not isinstance(record.get("status"), str) or not record["status"]:
        raise ValueError("Missing journal status")
    return record


def read_project_journal(path):
    record = require_status(read_record(path))
    if (
        path.name == "run.json"
        and (record.get("lab") or {}).get("kind") != "autonomous"
    ):
        raise FileNotFoundError(path)
    return record


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                indent=None if path.name == "run.json" else 2,
            ),
            encoding="utf-8",
        )
        # A viewer or a second local process can briefly hold a Windows read handle.
        for retry in range(6):
            try:
                with _journal_lock:
                    tmp.replace(path)
                break
            except PermissionError:
                if retry == 5:
                    raise
                sleep(0.012 * (retry + 1))
    finally:
        tmp.unlink(missing_ok=True)


def openai_model(model):
    return model.startswith(("gpt-", "o1", "o3", "o4"))


def configured_key(home=None, model=DEFAULT_MODEL):
    names = (
        ("OPENAI_API_KEY",)
        if openai_model(model)
        else ("DEEPSEEK_API_KEY", "DS_APIKEY")
    )
    key = next((os.getenv(name) for name in names if os.getenv(name)), None)
    if key:
        return key.strip()
    env = (home or Path.home() / ".autorerep-studio") / ".env"
    file = Path(os.getenv("AUTOREREP_KEY_FILE", env)).expanduser()
    if file.is_file():
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            name, _, token = line.partition("=")
            if name.strip() in names:
                return token.strip().strip("'\"")
    return ""


def library_paths():
    """Installed catalogs selectable by the workspace. Never auto-enable additions."""
    directory = ROOT / "AutoReRep-Skill" / "autorerep" / "knowledge"
    installed = Path(__file__).with_name("_knowledge")
    candidates = {
        "paper": [directory / "AutoReRep-252", installed / "AutoReRep-252"],
        "extended": [directory / "AutoReRep-752"],
    }
    paths = {}
    for profile, choices in candidates.items():
        for folder in choices:
            if all(
                (folder / "catalog" / f"{name}.jsonl").is_file()
                for name in ("papers", "methods", "relations", "sources")
            ):
                paths[profile] = str(folder)
                break
    return paths


class Workspace:
    def __init__(self, home=None):
        self.home = (
            Path(
                home or os.getenv("AUTOREREP_HOME") or Path.home() / ".autorerep-studio"
            )
            .expanduser()
            .resolve()
        )
        self.home.mkdir(parents=True, exist_ok=True)
        self.runs = self.home / "runs"
        self.uploads = self.home / "uploads"
        self.uploads.mkdir(exist_ok=True)
        self.runs.mkdir(exist_ok=True)
        self.preferences = self.home / "settings.json"
        self.libraries = library_paths()
        kb = os.getenv("AUTOREREP_KB", self.libraries.get("paper", ""))
        self.config = {
            "kb_path": kb,
            "model": os.getenv("AUTOREREP_MODEL", DEFAULT_MODEL),
            "mode": "model",
        }
        if self.preferences.exists():
            self.config.update(read_json(self.preferences))
        self._overrides = {}

    @property
    def key(self):
        return self.key_for(self.config["model"])

    def key_for(self, model):
        provider = openai_model(model)
        if provider in self._overrides:
            return self._overrides[provider]
        return configured_key(self.home, model)

    def describe(self):
        return {
            **self.config,
            "libraries": self.libraries,
            "connected": bool(self.key),
            "data_dir": str(self.home),
        }

    def library_profile(self):
        current = Path(self.config["kb_path"])
        return next(
            (tag for tag, path in self.libraries.items() if Path(path) == current), None
        )

    def update(self, changes):
        # Publish model and credentials together only after preferences are durable.
        config = {**self.config, **changes}
        token = config.pop("api_key", None)
        save_json(self.preferences, config)
        if token is not None:
            self._overrides[openai_model(config["model"])] = token.strip()
        self.config = config

    def folder(self, run_id):
        if not re.fullmatch("[0-9a-f]{32}", run_id):
            raise FileNotFoundError(run_id)
        return self.runs / run_id

    def load(self, run_id):
        return read_record(self.folder(run_id) / "run.json")

    def load_journal(self, run_id):
        return require_status(self.load(run_id))

    def journals(self, *, recover=False):
        """Only startup recovery may skip damaged records. Ownership checks must see them."""
        for path in self.runs.glob("*/run.json"):
            try:
                record = self.load_journal(path.parent.name)
            except FileNotFoundError:
                continue
            except (ValueError, OSError):
                if not recover:
                    raise
                logger.warning(
                    "Ignoring unreadable journal %s during recovery", path.parent.name
                )
                continue
            yield record

    def save(self, run):
        run["updated_at"] = timestamp()
        save_json(self.folder(run["id"]) / "run.json", run)
