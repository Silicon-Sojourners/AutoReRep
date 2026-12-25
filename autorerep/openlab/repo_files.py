"""LangChain actions scoped to one project worktree and its approved mounts."""

import ast
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain.tools import tool

from ..local import timestamp
from . import notebook
from . import repoexec as fs
from .repo_views import scrub, tip


def retained_state(root, command):
    """Describe the actual worktree after a failed atomic shell command."""
    mentioned = re.findall(
        r"(?<![\w./])(?:/work/)?([\w.-]+(?:/[\w.-]+)*\.py)\b", command
    )
    state = {}
    for name in list(dict.fromkeys([*mentioned, "candidate.py"]))[:6]:
        try:
            tree = ast.parse(fs.read(root, name))
        except FileNotFoundError:
            state[name] = "absent"
            continue
        except (SyntaxError, ValueError, OSError):
            state[name] = "inspect retained file"
            continue
        constants = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            key = getattr(node.targets[0], "id", "")
            v = getattr(node.value, "value", None)
            if (
                key.isupper()
                and type(v) in (int, float)
                and not re.search("KEY|TOKEN|SECRET|PASS|PIN", key)
                and len(constants) < 12
                and abs(v) < 1e10
            ):
                constants[key] = v
        state[name] = {"retained_numeric_constants": constants}
    return state


def file_tools(agent):
    def local_name(path):
        return path.removeprefix("/work/")

    @tool
    def list_files(pattern: str = "*"):
        """List workspace files using an optional glob pattern."""
        return [p for p in fs.tree(agent.root) if Path(p).match(pattern)][:800]

    @tool
    def read_file(path: str, start: int = 1, count: int = 160):
        """Read a text file using one-based lines. Choose a narrow range."""
        return "\n".join(
            fs.read(agent.root, local_name(path)).splitlines()[
                max(0, start - 1) : max(0, start - 1) + count
            ]
        )

    @tool
    def search_code(text: str, pattern: str = "*.py"):
        """Find literal occurrences in project text files; pattern is a file glob."""
        found = []
        for p in fs.tree(agent.root):
            if not Path(p).match(pattern):
                continue
            try:
                for i, line in enumerate(fs.read(agent.root, p).splitlines(), 1):
                    if text.casefold() in line.casefold():
                        found.append(f"{p}:{i}: {line[:240]}")
                        if len(found) >= 80:
                            return found
            except (UnicodeError, ValueError):
                continue
        return found

    @tool
    def changes(path: str = ""):
        """Inspect changed filenames or the exact unified diff for one relative path."""
        patch = fs.diff(agent.base / "original", agent.root)
        sections = re.split(r"(?m)(?=^--- (?:a/|/dev/null))", patch)
        if not path:
            return [
                line for line in patch.splitlines() if line.startswith(("+++ ", "--- "))
            ]
        return next(
            (
                c
                for c in sections
                if ("+++ b/" + path + "\n") in c or c.startswith("--- a/" + path + "\n")
            ),
            "No text changes.",
        )

    @tool
    def write_file(path: str, text: str):
        """Write complete UTF-8 text under /work. Creates directories, replaces an existing file."""
        fs.write(agent.root, local_name(path), text)
        return f"Wrote {path} · {len(text)} characters"

    @tool
    def edit_file(path: str, old: str, new: str):
        """Replace a single exact text occurrence. Read the original first."""
        content = fs.read(agent.root, local_name(path))
        if not old or content.count(old) != 1:
            raise ValueError("Read the source and replace exactly one match.")
        return write_file.invoke({"path": path, "text": content.replace(old, new)})

    @tool
    def remove_file(path: str):
        """Remove one file from the private working copy."""
        fs.remove(agent.root, local_name(path))
        return "Removed from the sandbox."

    @tool
    def shell(command: str):
        """Execute any Bash command in offline /work. Success persists files; failure rolls back command edits. Output includes command_id, device, executed files and returncode. Fit data is in /data/fit.npz. Never print secrets."""
        from .fit_inquiry import development_observation, exploratory_profile

        mounts = {"data": agent.base / "explore"}
        if name := exploratory_profile(agent.s):
            profile = agent.base / "fit_inquiry" / name
            if profile.is_file():
                mounts["profile.npz"] = profile
                if panel := development_observation(agent):
                    mounts["development.npz"] = panel[0]
        result = fs.run(
            agent.root,
            command,
            agent.resources(),
            readonly=mounts,
        )
        fs.pause_for_engine(agent.s, result)
        if result["returncode"]:
            result["rolled_back"] = retained_state(agent.root, command)
            result["output"] = (
                "Command failed. All edits in this command were discarded. Reopen the retained files before using any score or submitting. Save changes separately from probes.\n"
                + result["output"]
            )
        result["output"] = tip(result["output"], 8500)
        agent.s.setdefault("commands", []).append(
            dict(
                at=timestamp(),
                node=agent.s["current"],
                command=scrub(command),
                **result,
            )
        )
        return {"command_id": len(agent.s["commands"]), **result}

    @tool
    def checkpoint(label: str):
        """Capture a complete restorable working tree without changing evidence."""
        key = "S" + str(1 + len(agent.s["checkpoints"]))
        fs.prepare(agent.root, agent.base / "checkpoints" / key)
        agent.s["checkpoints"].append(
            {"id": key, "label": label, "node": agent.s["current"]}
        )
        return key

    @tool
    def restore(key: str):
        """Restore one working-tree checkpoint S number or original; retains all scored records."""
        if key != "original" and not any(
            c["id"] == key for c in agent.s["checkpoints"]
        ):
            raise ValueError("Unknown checkpoint.")
        source = (
            agent.base / "original"
            if key == "original"
            else agent.base / "checkpoints" / key
        )
        with TemporaryDirectory(dir=agent.base) as d:
            fs.prepare(source, Path(d) / "next")
            fs.rename(agent.root, Path(d) / "before")
            try:
                fs.rename(Path(d) / "next", agent.root)
            except OSError:
                fs.rename(Path(d) / "before", agent.root)
                raise
        return f"Restored {key}"

    @tool
    def search_units(queries: list[str]):
        """Retrieve research units and methods via several scientific queries. Rows: index, unit ID, unit title, linked method title. Read indices before citing."""
        choices = notebook.references(agent.kb, queries, **agent.index)
        if not choices:
            choices = [
                [
                    i,
                    u,
                    agent.index["units"][u]["title"],
                    agent.index["methods"][m]["title"],
                ]
                for i, (u, m) in enumerate(agent.index["options"])
            ]
        # A resume or a delegated task may rebuild its search index. Never renumber
        # previously returned references: other agents may still cite them.
        lookup = agent.s.setdefault("lookup", [])
        results = []
        for position, uid, mid_title, method in choices[:35]:
            pair = list(agent.index["options"][position])
            if pair not in lookup:
                lookup.append(pair)
            results.append([lookup.index(pair), uid, mid_title, method])
        return results

    @tool
    def read_units(indices: list[int]):
        """Inspect retrieved zero-based indices for method IDs, principles, relation evidence and source excerpts. Read plausible competing sources."""
        cards = []
        for i in indices:
            u, m = agent.s.get("lookup", [])[i]
            info = notebook._unit(agent.kb, u)
            method = agent.kb.detail(m)
            x = notebook.readings(
                {
                    "options": [[u, m]],
                    "units": {u: info},
                    "methods": {
                        m: {
                            "title": method["title"],
                            "definition": method["content"],
                        }
                    },
                },
                [0],
            )[0]
            agent.s["cards"][u + "/" + m] = x
            cards.append(x)
        return cards

    return [
        list_files,
        changes,
        read_file,
        search_code,
        edit_file,
        write_file,
        remove_file,
        shell,
        checkpoint,
        restore,
        search_units,
        read_units,
    ]
