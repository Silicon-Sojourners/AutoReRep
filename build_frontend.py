"""Bundle the paper library and a prebuilt UI when building a wheel."""

import shutil
from pathlib import Path

from setuptools.command.build_py import build_py


class WorkbenchBuild(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return

        root = Path(__file__).resolve().parent
        library = root / "AutoReRep-Skill" / "autorerep" / "knowledge" / "AutoReRep-252"
        if not (library / "catalog" / "papers.jsonl").is_file():
            raise FileNotFoundError("The source distribution must include AutoReRep-252.")
        self._stage(library, "_knowledge/AutoReRep-252")
        web = root / "web" / "dist"
        if not (web / "index.html").is_file():
            self.warn("API-only wheel. Build web before packaging the UI.")
            web = None
        self._stage(web, "_web")

    def _stage(self, source, name):
        # Clear only our own build outputs, including old chunks on API-only builds.
        build = Path(self.build_lib).resolve()
        target = build / "autorerep" / name
        if target.resolve() != target or build == Path(__file__).resolve().parent:
            raise ValueError("Assets must be staged outside the source package.")
        if target.exists():
            shutil.rmtree(target)
        if source is not None:
            shutil.copytree(source, target)
