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


from .llm import (
    NO_AUTH_SENTINEL,
    PRESETS,
    PROTOCOL_DEFAULTS,
    PROTOCOLS,
    PROVIDERS,
    endpoint_scope,
    env_key_names,
    is_openai_model,
    key_slot,
    resolve_endpoint,
)


def openai_model(model):
    return is_openai_model(model)


def configured_key(
    home=None, model=DEFAULT_MODEL, provider=None, protocol=None, base_url=None
):
    endpoint = resolve_endpoint(
        model, provider=provider, protocol=protocol, base_url=base_url
    )
    names = env_key_names(endpoint)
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
        initial_model = os.getenv("AUTOREREP_MODEL", DEFAULT_MODEL)
        env_no_auth = os.getenv("AUTOREREP_NO_AUTH", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        initial_ep = resolve_endpoint(
            initial_model,
            provider=os.getenv("AUTOREREP_PROVIDER") or None,
            protocol=os.getenv("AUTOREREP_PROTOCOL") or None,
            base_url=os.getenv("AUTOREREP_BASE_URL") or None,
            no_auth=env_no_auth,
        )
        self.config = {
            "kb_path": kb,
            "provider": initial_ep.provider,
            "protocol": initial_ep.protocol,
            "base_url": initial_ep.base_url,
            "no_auth": initial_ep.no_auth,
            "model": initial_ep.model,
            "saved_models": [],
            "mode": "model",
        }
        if self.preferences.exists():
            saved = read_json(self.preferences)
            self.config.update(saved)
            # Migrate legacy settings.json that only stored `model`.
            ep = resolve_endpoint(
                self.config["model"],
                provider=saved.get("provider"),
                protocol=saved.get("protocol"),
                base_url=saved.get("base_url"),
                no_auth=saved.get("no_auth"),
            )
            self.config["provider"] = ep.provider
            self.config["protocol"] = ep.protocol
            self.config["base_url"] = ep.base_url
            self.config["no_auth"] = ep.no_auth
            self.config["model"] = ep.model
        self._overrides = {}

    def endpoint(
        self,
        model=None,
        *,
        provider=None,
        protocol=None,
        base_url=None,
        no_auth=None,
    ):
        chosen_model = self.config["model"] if model is None else model
        saved_provider = self.config.get("provider")
        saved_protocol = self.config.get("protocol")
        saved_url = self.config.get("base_url") or ""
        same_model = chosen_model == self.config["model"]
        clean_url = (base_url or "").strip() if base_url is not None else None
        same_url = clean_url is None or (
            bool(clean_url) and endpoint_scope(clean_url) == endpoint_scope(saved_url)
        )
        same_protocol = protocol is None or protocol == saved_protocol
        if provider is None and same_model and same_url:
            if saved_provider == "custom" or same_protocol:
                provider = saved_provider
        same_provider = provider is None or provider == saved_provider
        if protocol is None and same_model and same_provider and same_url:
            protocol = saved_protocol
        if base_url is None and same_model and same_provider and same_protocol:
            base_url = saved_url or None
        if (
            no_auth is None
            and same_model
            and same_provider
            and same_url
            and (same_protocol or (saved_provider == "custom" and clean_url is not None))
        ):
            no_auth = self.config.get("no_auth")
        return resolve_endpoint(
            chosen_model,
            provider=provider,
            protocol=protocol,
            base_url=base_url,
            no_auth=no_auth,
        )

    def endpoint_for_run(self, run):
        """Resolve a run's persisted endpoint, independent of later settings changes."""
        saved = run.get("model_endpoint") if isinstance(run, dict) else None
        model = run["model"] if isinstance(run, dict) else self.config["model"]
        if isinstance(saved, dict):
            return resolve_endpoint(
                model,
                provider=saved.get("provider"),
                protocol=saved.get("protocol"),
                base_url=saved.get("base_url"),
                no_auth=saved.get("no_auth"),
            )
        return self.endpoint(model)

    @property
    def key(self):
        return self.key_for_endpoint(self.endpoint())

    def key_for_endpoint(self, ep):
        if ep.no_auth:
            return NO_AUTH_SENTINEL
        slot = key_slot(ep)
        if slot in self._overrides:
            return self._overrides[slot]
        return configured_key(
            self.home,
            ep.model,
            provider=ep.provider,
            protocol=ep.protocol,
            base_url=ep.base_url,
        )

    def key_for(
        self,
        model,
        *,
        provider=None,
        protocol=None,
        base_url=None,
        no_auth=None,
    ):
        ep = self.endpoint(
            model,
            provider=provider,
            protocol=protocol,
            base_url=base_url,
            no_auth=no_auth,
        )
        return self.key_for_endpoint(ep)

    def describe(self):
        return {
            **self.config,
            "presets": PRESETS,
            "protocol_defaults": PROTOCOL_DEFAULTS,
            "providers": list(PROVIDERS),
            "protocols": list(PROTOCOLS),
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
        if "provider" in changes:
            provider = changes["provider"]
            protocol = changes.get("protocol")
            base_url = changes.get("base_url")
            no_auth = changes.get("no_auth")
        elif (
            "model" in changes
            and "protocol" not in changes
            and "base_url" not in changes
            and "no_auth" not in changes
        ):
            # Legacy update changing only model infers preset if current config wasn't custom.
            if self.config.get("provider") == "custom":
                provider = "custom"
                protocol = self.config.get("protocol")
                base_url = self.config.get("base_url")
                no_auth = self.config.get("no_auth")
            else:
                provider = None
                protocol = None
                base_url = None
                no_auth = False
        else:
            saved_provider = self.config.get("provider")
            protocol = config.get("protocol")
            base_url = config.get("base_url")
            no_auth = config.get("no_auth")
            if saved_provider in PRESETS:
                preset = PRESETS[saved_provider]
                clean_url = (changes.get("base_url") or "").strip().rstrip("/")
                custom_url = bool(
                    "base_url" in changes
                    and clean_url
                    and endpoint_scope(clean_url)
                    != endpoint_scope(str(preset["base_url"]))
                )
                custom_protocol = bool(
                    "protocol" in changes
                    and changes["protocol"] in PROTOCOLS
                    and changes["protocol"] != preset["protocol"]
                )
                if custom_url or custom_protocol or bool(changes.get("no_auth")):
                    provider = "custom"
                    if "protocol" not in changes:
                        protocol = None
                    if "base_url" not in changes:
                        base_url = None
                else:
                    provider = saved_provider
            else:
                provider = saved_provider
        ep = resolve_endpoint(
            config["model"],
            provider=provider,
            protocol=protocol,
            base_url=base_url,
            no_auth=no_auth,
        )
        config["provider"] = ep.provider
        config["protocol"] = ep.protocol
        config["base_url"] = ep.base_url
        config["no_auth"] = ep.no_auth
        config["model"] = ep.model
        save_json(self.preferences, config)
        if token is not None and not ep.no_auth:
            self._overrides[key_slot(ep)] = token.strip()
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
