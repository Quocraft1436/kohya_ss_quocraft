"""Launch the dedicated Anima job editor and its local training server."""

import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "anima_st_gui"


def add_arguments(parser):
    group = parser.add_argument_group("Anima Standalone Trainer")
    group.add_argument("--mode", choices=["Kohya", "AnimaSTGUI"], default="Kohya")
    group.add_argument(
        "--anima-root",
        type=Path,
        default=ROOT.parent / "Anima-Standalone-Trainer",
        help="Trainer containing anima_train_network.py and venv",
    )
    group.add_argument(
        "--anima-data",
        type=Path,
        default=UI / ".state",
        help="Private Anima settings, jobs and uploads",
    )
    group.add_argument(
        "--jobs-dir",
        "--app-path",
        metavar="app|PATH",
        help="Override the Anima jobs folder for this session. Use app for the built-in jobs directory.",
    )
    group.add_argument("--selection", help="Open this Anima job on startup")
    group.add_argument(
        "--prefix",
        action="append",
        default=[],
        help="Job, output and caption prefix suggestion (repeatable)",
    )


def launch(args, parser):
    if (
        args.listen not in ("localhost", "127.0.0.1")
        or args.share
        or args.username
        or args.password
        or args.root_path
    ):
        parser.error(
            "AnimaSTGUI supports local use only (127.0.0.1, no Gradio auth, share or root_path)."
        )
    if not 0 <= args.server_port <= 65535:
        parser.error("Invalid server port")
    root = args.anima_root.expanduser().resolve()
    for name in ("anima_train_network.py", "anima_train.py", "anima_gen.py"):
        if not (root / name).is_file():
            parser.error(f"Missing {root / name}. Check --anima-root.")
    node = shutil.which("node")
    if not node:
        parser.error("AnimaSTGUI requires Node.js 18+.")
    env = os.environ.copy()
    if args.jobs_dir is not None:
        if not args.jobs_dir.strip():
            parser.error("Use --jobs-dir app or provide a folder path.")
        env["ANIMA_JOBS_DIR"] = (
            ""
            if args.jobs_dir == "app"
            else str(Path(args.jobs_dir).expanduser().resolve())
        )
    env.update(
        ANIMA_ROOT=str(root),
        ANIMA_DATA=str(args.anima_data.expanduser().resolve()),
        ANIMA_OPTIONS=json.dumps(
            {
                "selection": args.selection,
                "prefixes": args.prefix,
                "open": args.inbrowser and not args.headless,
            }
        ),
        NODE_PATH=str(root / "training-ui" / "node_modules"),
    )
    os.execve(
        node, [node, str(UI / "server.js"), f"--port={args.server_port or 7860}"], env
    )
