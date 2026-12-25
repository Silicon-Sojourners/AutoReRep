"""Shared scheduling and restart recovery for workbench and repository journals."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, RLock

from fastapi import HTTPException

from .graph import Research
from .knowledge import KnowledgeBase
from .local import read_project_journal, save_json, timestamp
from .run_views import autonomous

logger = logging.getLogger(__name__)


def alive(pid):
    if not pid:
        return False
    try:
        if os.name == "nt":
            import _winapi as win

            handle = win.OpenProcess(win.SYNCHRONIZE, False, pid)
            try:
                return win.WaitForSingleObject(handle, 0) == win.WAIT_TIMEOUT
            finally:
                win.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def library(path):
    if path and (path.startswith(("\\\\", "//")) or not Path(path).is_dir()):
        raise ValueError("请指定本机目录。")
    return KnowledgeBase(path or None)


def _engine(run):
    if run.get("engine") != "openlab":
        return Research
    if run["lab"].get("kind") == "taskbench":
        from .openlab.taskstudy import TaskResearch

        return TaskResearch
    from .openlab.workflow import OpenResearch

    return OpenResearch


class Supervisor:
    def __init__(self, workspace):
        self.ws = workspace
        self.lock = RLock()
        try:
            workers = min(3, max(1, int(os.environ.get("AUTOREREP_WORKERS", "1"))))
        except ValueError:
            workers = 1
            logger.warning("Invalid AUTOREREP_WORKERS. Using one worker.")
        self.pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="research"
        )
        self.active = {}
        self._closing = False
        self.notice = None
        self._alternate = None
        try:
            self.kb = library(workspace.config["kb_path"])
        except (OSError, ValueError, KeyError, TypeError):
            self.notice = "本地知识库读取失败，已启用内置示例。"
            self.kb = KnowledgeBase()
        for r in self.ws.journals(recover=True):
            if r["status"] in ("queued", "running"):
                if autonomous(r) and alive(r.get("pid")):
                    continue
                r.update(
                    status="paused",
                    summary="Previous process stopped. Resume from the last saved action.",
                )
                self.ws.save(r)

    def reference_index(self, profile):
        """The other installed edition is loaded only for an existing reference."""
        with self.lock:
            if self.ws.library_profile() == profile and not self.notice:
                return self.kb
            path = self.ws.libraries.get(profile)
            if not path:
                raise ValueError("Missing reference library")
            if not self._alternate or self._alternate[0] != path:
                self._alternate = path, library(path)
            return self._alternate[1]

    def _study_index(self, pending):
        profile = pending.get("reference_library")
        current = self.ws.library_profile()
        if not profile and current and not self.notice:
            # Older workbench journals contain a unit count or the IDs the agent read.
            known = {252: "paper", 752: "extended"}
            profile = known.get(pending.get("knowledge_count"), current)
            if current == "paper" and "knowledge_count" not in pending:
                referenced = [row[0] for row in pending.get("lookup", []) if row]
                referenced.extend(
                    card.get("unit_id") for card in pending.get("cards", {}).values()
                    if isinstance(card, dict)
                )
                if any(uid and self.kb.detail(uid) is None for uid in referenced):
                    profile = "extended"
            pending["reference_library"] = profile
        if profile in ("paper", "extended"):
            try:
                return self.reference_index(profile)
            except (OSError, ValueError, KeyError, TypeError):
                raise HTTPException(409, "请先恢复本研究使用的资料库，再继续研究。") from None
        return self.kb

    def submit(self, r, *, legacy_path=None):
        """Publish a queued state only when the pool accepted its worker.

        All engines share one active registry. Old project-runs keep their original
        study.json journal, so pausing or resuming them never creates a second run.
        """
        rid = r["id"]
        with self.lock:
            if self._closing:
                raise HTTPException(503, "工作台正在关闭。")
            if rid in self.active:
                raise HTTPException(409, "研究仍在运行。")
            pending = dict(r, status="queued", error=None)
            kb = self._study_index(pending)
            pause = Event()
            if legacy_path or autonomous(r):
                # ProjectAgent owns its client and reads the durable state at dispatch.
                # Do not initialize a second OpenResearch/Scientist for this route.
                job = None
                pending["pid"] = os.getpid()
            else:
                job = _engine(pending)(self.ws, kb, pending, pause)
            self.pool.submit(self._worker, rid, job, pause, kb, legacy_path)
            if legacy_path:
                pending["updated_at"] = timestamp()
                save_json(legacy_path, pending)
            else:
                self.ws.save(pending)
            self.active[rid] = pause
            r.update(pending)
            return r

    def _worker(self, rid, job, pause, kb, legacy_path):
        with self.lock:
            if self.active.get(rid) is not pause:
                return

        def load():
            if legacy_path:
                return read_project_journal(legacy_path)
            return self.ws.load_journal(rid)

        try:
            state = load()
            if job is None:
                from .openlab.repoagent import ProjectAgent

                ProjectAgent(self.ws, kb, state, pause).run()
            else:
                job.run(state)
        except Exception as exc:  # noqa: BLE001 - report failures at the pool boundary
            logger.error("Research %s interrupted (%s).", rid, type(exc).__name__)
            record = load()
            if record["status"] not in ("running", "queued"):
                return
            record.update(
                status="failed",
                updated_at=timestamp(),
                error=str(exc)
                if job is not None and isinstance(exc, ValueError)
                else f"当前步骤遇到 {type(exc).__name__}，请检查本机日志。",
                summary="已保留此前的实验和进度。",
            )
            if legacy_path:
                save_json(legacy_path, record)
            else:
                self.ws.save(record)
        finally:
            with self.lock:
                self.active.pop(rid, None)

    def shutdown(self):
        with self.lock:
            self._closing = True
            for pause in self.active.values():
                pause.set()
        self.pool.shutdown(wait=True)
