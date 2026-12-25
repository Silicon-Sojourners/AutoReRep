"""Copy the standalone skill into an explicitly chosen project or user directory."""

import argparse
import shutil
import tempfile
from pathlib import Path

SKILL = Path(__file__).resolve().with_name("autorerep")
HOSTS = {"codex": ".agents", "claude": ".claude"}


def install(root, host):
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir() or root.is_relative_to(SKILL):
        raise ValueError("Select an existing project outside the skill.")
    folder = root / HOSTS[host] / "skills"
    target = folder / SKILL.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Already exists, left unchanged: {target}")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        staged = Path(scratch) / "autorerep"
        shutil.copytree(
            SKILL, staged,
            ignore=shutil.ignore_patterns(".*", "__pycache__", "*.pyc", "AutoReRep-752"),
        )
        staged.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--project", type=Path, help="Existing research project")
    scope.add_argument("--user", action="store_true", help="Install for this user")
    args = parser.parse_args()
    try:
        print(install(Path.home() if args.user else args.project, args.host))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
