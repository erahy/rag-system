"""``python -m rag_system serve`` as a real process, for the tests that talk to it over HTTP."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import httpx


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


def environment_without_rag_settings(**settings: str) -> dict[str, str]:
    """The current environment without RAG_* variables, plus ``settings``."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("RAG_")}
    env.update(settings)
    return env


@contextmanager
def serving(
    *args: str, cwd: Path, log_path: Path, env: Mapping[str, str] | None = None
) -> Iterator[httpx.Client]:
    """Run ``python -m rag_system serve ARGS`` on a free port until the block ends.

    Yields a client once ``/health`` answers; stderr goes to ``log_path``. The process is
    terminated on exit.
    """
    port = free_port()
    argv = [sys.executable, "-m", "rag_system", "serve", *args, "--port", str(port)]
    process_env = dict(env) if env is not None else environment_without_rag_settings()
    with (
        log_path.open("w", encoding="utf-8") as log,
        subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=log, cwd=cwd, env=process_env
        ) as app,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client,
    ):
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    client.get("/health")
                    break
                except httpx.ConnectError:
                    assert app.poll() is None, log_path.read_text(encoding="utf-8")
                    assert time.monotonic() < deadline, "server did not start within 30 s"
                    time.sleep(0.1)
            yield client
        finally:
            app.terminate()
