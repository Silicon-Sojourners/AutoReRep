"""python -m autorerep [--port 4396] [--open]"""

import argparse
import os
import webbrowser
from http.client import HTTPConnection
from json import loads
from pathlib import Path
from threading import Timer

import uvicorn

from . import __version__
from .server import create_app


def running(port):
    # Check before constructing Supervisor so opening a second window cannot pause a live study.
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/api/status")
        response = conn.getresponse()
        status = loads(response.read(65536))
        return (
            response.status == 200
            and status.get("version") == __version__
            and "kb" in status
        )
    except (OSError, ValueError, AttributeError):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="AutoReRep local research studio")
    parser.add_argument("--port", type=int, default=4396)
    parser.add_argument(
        "--workspace",
        type=Path,
        help="Local directory for this collection of projects and study journals",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        help="Read the local provider configuration from this file",
    )
    parser.add_argument(
        "--open", action="store_true", help="Open the local page in your browser"
    )
    args = parser.parse_args()
    if running(args.port):
        if args.open:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        else:
            print(f"AutoReRep already running at http://127.0.0.1:{args.port}/")
        return
    if args.workspace:
        os.environ["AUTOREREP_HOME"] = str(args.workspace.expanduser().resolve())
    if args.key_file:
        os.environ["AUTOREREP_KEY_FILE"] = str(args.key_file.expanduser().resolve())
    app = create_app()
    if args.open:
        Timer(1.2, webbrowser.open, args=(f"http://127.0.0.1:{args.port}/",)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
