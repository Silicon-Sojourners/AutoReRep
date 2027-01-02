"""Run an ordinary prepared project. Registered studies use the workbench queue."""

import argparse
from threading import Event

from autorerep.knowledge import KnowledgeBase
from autorerep.local import Workspace, read_project_journal
from autorerep.supervisor import alive
from autorerep.openlab.repoagent import (
    ProjectAgent,
    Start,
    create_study,
    run_dir,
    source_info,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--goal")
    p.add_argument(
        "--fresh-panels",
        action="store_true",
        help="Attach a prepared disjoint P tranche on continuation",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--continue-goal",
        action="store_true",
        help="Continue a completed workbench session with its unchanged goal",
    )
    p.add_argument("--minutes", type=int, default=35)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    p.add_argument(
        "--workbench",
        action="store_true",
        help="Start in the original research workbench",
    )
    p.add_argument(
        "--readout",
        action="store_true",
        help="Update only the executive summary on an inactive study",
    )
    args = p.parse_args()
    w = Workspace()
    if args.resume or args.readout:
        directory = run_dir(w, args.source)
        current = directory / "run.json"
        try:
            s = read_project_journal(
                current if current.exists() else directory / "study.json"
            )
        except (OSError, ValueError):
            raise SystemExit(
                "No matching project journal. The study was left unchanged."
            ) from None
        if s.get("retired"):
            raise SystemExit("该研究分区已撤回，仅可查阅。")
        if s.get("study_results") is not None or s.get("project", {}).get("registered"):
            raise SystemExit(
                f"Open #run/{args.source}/overview in the workbench. "
                "Use the workbench queue to resume an unfinished registered study. "
                "Completed studies and their original reports are read-only."
            )
        if s["status"] in ("running", "queued") and alive(s.get("pid")):
            raise SystemExit("研究已在运行。")
        if args.readout:
            if (
                s["status"] not in ("completed", "paused")
                or s.get("lab", {}).get("kind") != "autonomous"
            ):
                raise SystemExit("Select a paused or completed workbench study.")
            from autorerep.advisor import model_client, open_model_client
            from autorerep.openlab.cycle import present

            ep = w.endpoint_for_run(s)
            agent = ProjectAgent(
                w,
                None,
                s,
                Event(),
                client=open_model_client(model_client, w.key_for_endpoint(ep), ep),
            )
            present(agent)
            w.save(s)
            print(s["executive_summary"]["en"])
            return
        if args.fresh_panels:
            from autorerep.openlab.extension import attach

            if not args.continue_goal or s["status"] != "completed":
                raise SystemExit(
                    "Attach only on an explicit completed-study continuation."
                )
            attach(directory, s, w.home / "supplemental-panels" / s["project"]["id"])
            w.save(s)
        if s["status"] == "completed":
            if not args.continue_goal or s.get("lab", {}).get("kind") != "autonomous":
                raise SystemExit(
                    "Completed. Continue in the workbench or use --continue-goal."
                )
            from autorerep.openlab.cycle import continue_study

            continue_study(s, s["goal"])
            s["minutes"] += args.minutes
        elif s["elapsed"] >= s["minutes"] * 60:
            s["minutes"] += args.minutes
        (directory / "pause").unlink(missing_ok=True)
    else:
        project = source_info(w, args.source)
        if project.get("registered"):
            raise SystemExit(
                "Select the registered project in #new/open or use "
                f"POST /api/projects/{args.source}/start on the workbench service. "
                "It handles active-study checks, prior evaluations and queueing."
            )
        req = Start(
            goal=args.goal or project["goal"],
            minutes=args.minutes,
            rounds=args.rounds,
            gpu=not args.cpu,
        )
        s = create_study(
            w,
            args.source,
            req,
            workbench={"intent": "intervene", "locale": "en"}
            if args.workbench
            else None,
        )
    print(s["project"]["id"], s["model"], s["id"], flush=True)
    kb = KnowledgeBase(w.config["kb_path"] or None)
    pause = Event()
    import signal

    signal.signal(signal.SIGINT, lambda *_: pause.set())
    if s.get("lab", {}).get("kind") == "autonomous":
        from autorerep.openlab.workflow import OpenResearch

        OpenResearch(w, kb, s, pause).run(s)
    else:
        ProjectAgent(w, kb, s, pause).run()
    print(s["status"], s["summary"], s["usage"], flush=True)


if __name__ == "__main__":
    main()
