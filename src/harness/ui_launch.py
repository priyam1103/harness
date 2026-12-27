"""`harness-ui`: start the Streamlit app."""

import sys
from pathlib import Path


def main() -> None:
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("ui.py")), "--server.headless=true",
                # no file watcher: reloading modules under a running engine would split its state in two
                "--server.fileWatcherType=none", *sys.argv[1:]]
    sys.exit(cli.main())
