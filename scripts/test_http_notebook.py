#!/usr/bin/env python3
"""Execute an Xopt HTTP notebook with an isolated local backend."""

import argparse
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


NOTEBOOKS = {
    "http_generator_ucb.ipynb": "xopt.generators.remote.server:app",
}


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_server(url, process, timeout=30):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"HTTP server exited with status {process.returncode}")

        try:
            with urllib.request.urlopen(f"{url}/openapi.json", timeout=1):
                return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.2)

    raise TimeoutError(f"HTTP server did not start: {url}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    parser.add_argument(
        "--runner",
        choices=("python", "uv"),
        default="python",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="write the executed notebook back to its own path",
    )
    args = parser.parse_args()

    notebook = Path(args.notebook)
    backend = NOTEBOOKS.get(notebook.name)

    if backend is None:
        parser.error(f"Not an HTTP notebook: {notebook}")

    port = free_port()
    url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["XOPT_HTTP_URL"] = url
    # the server refuses to start without a token
    env["XOPT_HTTP_GENERATOR_TOKEN"] = secrets.token_urlsafe(32)

    with tempfile.TemporaryDirectory(prefix="xopt-notebook-") as tmp:
        if args.runner == "uv":
            server_command = [
                "uv",
                "run",
                "--no-sync",
                "uvicorn",
                backend,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
        else:
            server_command = [
                sys.executable,
                "-m",
                "uvicorn",
                backend,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]

        print(f"Starting {backend} at {url}", flush=True)

        with open(Path(tmp) / "server.log", "w") as server_log:
            server = subprocess.Popen(
                server_command,
                env=env,
                stdout=server_log,
                stderr=subprocess.STDOUT,
            )

            try:
                wait_for_server(url, server)

                notebook_command = (
                    ["uv", "run", "--no-sync", "jupyter"]
                    if args.runner == "uv"
                    else [sys.executable, "-m", "jupyter"]
                )

                notebook_command += [
                    "nbconvert",
                    "--to",
                    "notebook",
                    "--execute",
                    str(notebook),
                    "--ExecutePreprocessor.timeout=600",
                ]
                notebook_command += (
                    ["--inplace"]
                    if args.inplace
                    else ["--output", notebook.name, "--output-dir", tmp]
                )

                print(f"Executing {notebook}", flush=True)
                result = subprocess.run(notebook_command, env=env)

                if result.returncode != 0:
                    print(
                        (Path(tmp) / "server.log").read_text(),
                        file=sys.stderr,
                    )

                return result.returncode

            except Exception:
                print(
                    "\n--- HTTP server log ---",
                    file=sys.stderr,
                )
                print(
                    (Path(tmp) / "server.log").read_text(),
                    file=sys.stderr,
                )
                raise

            finally:
                if server.poll() is None:
                    server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    sys.exit(main())
