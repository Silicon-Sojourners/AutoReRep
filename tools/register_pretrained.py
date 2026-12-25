"""Register local author sources, weights and split data. No inference on the host."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import repoexec, repojudge
from autorerep.openlab.repoagent import source_dir


def stage(ws, slug):
    dest = source_dir(ws, slug)
    src = ws.home / "pretrained-assets" / slug
    meta = read_json(src / "metadata.json")
    if dest.exists():
        raise ValueError("Project already exists. Continue its original study.")
    files = repoexec.tree(src / "weights")
    if (
        not files
        or not (src / "source" / "pretrained.py").exists()
        or not meta.get("weight_url")
    ):
        raise ValueError(
            "A published model, its inference entry and its original URL are required."
        )
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        draft = Path(tmp) / "project"
        repoexec.prepare(src / "source", draft / "source")
        repoexec.prepare(src / "weights", draft / "weights")
        for name in ("data.npz", "provenance.json"):
            copyfile(src / name, draft / name)
        repojudge.validate(draft / "data.npz", meta["metric"])
        meta["reference_predictor"] = True
        save_json(draft / "meta.json", meta)
        repoexec.rename(draft, dest)


if __name__ == "__main__":
    if __package__:
        from .historical_protocol import confirm_replay
    else:
        from historical_protocol import confirm_replay

    confirm_replay(__doc__)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug")
    stage(Workspace(), parser.parse_args().slug)
