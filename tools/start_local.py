"""Prepare an editable checkout, retaining the last working UI on offline launches."""

import os
import shutil
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def dependencies_ready(root):
    """Validate runtime dependencies independently of the application version."""
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return False

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    try:
        for item in project["dependencies"]:
            req = Requirement(item)
            if req.marker and not req.marker.evaluate():
                continue
            if metadata.version(req.name) not in req.specifier:
                return False
    except metadata.PackageNotFoundError:
        return False
    return True


def is_outdated(output, inputs):
    if not output.is_file():
        return True
    built = output.stat().st_mtime_ns
    return any(path.is_file() and path.stat().st_mtime_ns > built for path in inputs)


def build_ui(web):
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise FileNotFoundError("Install Node.js and npm to rebuild web.")
    lock = web / "node_modules" / ".package-lock.json"
    if is_outdated(lock, [web / "package.json", web / "package-lock.json"]):
        subprocess.run([npm, "ci", "--prefer-offline", "--no-audit", "--no-fund"], cwd=web, check=True)

    # Type checking or a network failure must never empty the last good dist.
    dist = web / "dist"
    with TemporaryDirectory(dir=web, prefix=".autorerep-build-") as tmp:
        staged = Path(tmp) / "new"
        subprocess.run(
            [npm, "run", "build", "--", "--outDir", str(staged.relative_to(web))], cwd=web, check=True
        )
        if not (staged / "index.html").is_file():
            raise FileNotFoundError("Frontend build did not produce index.html.")
        previous = Path(tmp) / "previous"
        if dist.exists():
            dist.rename(previous)
        try:
            staged.rename(dist)
        except OSError:
            if previous.exists():
                previous.rename(dist)
            raise


def ensure_ui(web):
    index = web / "dist" / "index.html"
    inputs = [
        web / name
        for name in ("package.json", "package-lock.json", "vite.config.ts", "tsconfig.json", "index.html")
    ]
    for folder in ("public", "src"):
        inputs.extend((web / folder).rglob("*"))
    if is_outdated(index, inputs):
        try:
            build_ui(web)
        except (OSError, subprocess.CalledProcessError) as exc:
            if not index.is_file():
                raise
            print(f"Could not refresh web ({exc}). Using the previous build.", file=sys.stderr)


def main():
    if not dependencies_ready(ROOT):
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], cwd=ROOT, check=True)
    ensure_ui(ROOT / "web")


if __name__ == "__main__":
    main()
