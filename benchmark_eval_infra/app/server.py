"""Run Streamlit as the only Web UI, without putting workers in its lifecycle."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def streamlit_command(port: int) -> list[str]:
    if not 1 <= port <= 65535:
        raise ValueError("端口必须在 1–65535 之间")
    return [sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("streamlit_app.py")),
            "--server.address=127.0.0.1", f"--server.port={port}",
            "--server.headless=true", "--server.fileWatcherType=none", "--server.runOnSave=false",
            "--server.enableCORS=true", "--server.enableXsrfProtection=true", "--server.enableStaticServing=false",
            "--server.maxUploadSize=48", "--browser.gatherUsageStats=false",
            "--client.showErrorDetails=none", "--theme.base=light", "--theme.primaryColor=#405add"]


def serve(workspace: str, port: int = 8765):
    env = {**os.environ, "EVALINFRA_WORKSPACE": str(Path(workspace).expanduser().resolve())}
    # exec preserves the service PID. Closing/restarting the UI never owns the workers.
    os.execve(sys.executable, streamlit_command(port), env)
