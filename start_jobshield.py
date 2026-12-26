"""Start the verified JobShield release, strictly on the local computer."""
from __future__ import annotations

import argparse
import contextlib
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import check_jobshield

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORTS = range(8501, 8511)
STARTUP_TIMEOUT = 45.0
OPENER = build_opener(ProxyHandler({}))


def free_port(port: int) -> bool:
    """Do not take over an occupied port or contact the service using it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
    return True


def relay_output(child: subprocess.Popen, url: str, started: threading.Event) -> None:
    """Print child output and distinguish this app from a competing local listener."""
    assert child.stdout is not None
    with child.stdout:
        for line in child.stdout:
            try:
                print(line.rstrip("\n"), flush=True)
            except UnicodeEncodeError:
                encoding = sys.stdout.encoding or "ascii"
                print(line.rstrip("\n").encode(encoding, "replace").decode(encoding), flush=True)
            if url in line and ("URL:" in line or "server started on " in line):
                started.set()


def wait_for_app(child: subprocess.Popen, url: str, started: threading.Event, timeout: float = STARTUP_TIMEOUT) -> bool:
    """Wait for a Streamlit health response while the launched process is alive."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and child.poll() is None:
        if not started.wait(timeout=0.25):
            continue
        try:
            with OPENER.open(f"{url}/_stcore/health", timeout=0.5) as response:
                healthy = response.status == 200 and response.read(32).strip().lower() == b"ok"
        except (URLError, OSError):
            healthy = False
        if healthy and child.poll() is None:
            return True
        time.sleep(0.25)
    return False


def stop_child(child: subprocess.Popen) -> None:
    if child.poll() is None:
        # A process might receive the same Ctrl+C and exit between poll and terminate.
        with contextlib.suppress(ProcessLookupError):
            child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                child.kill()
            child.wait()


def launch(*, open_browser: bool = True) -> int:
    for port in PORTS:
        if not free_port(port):
            print(f"[JobShield] Port {port} is already in use; checking the next port.", flush=True)
            continue
        url = f"http://{HOST}:{port}"
        print(f"[JobShield] Starting on {url}", flush=True)
        print("[JobShield] Keep this window open. Press Ctrl+C here to stop JobShield.", flush=True)
        cmd = [
            sys.executable, "-u", "-m", "streamlit", "run", "app.py",
            "--server.address", HOST, "--server.port", str(port),
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
        ]
        try:
            child = subprocess.Popen(
                cmd, cwd=ROOT, start_new_session=(sys.platform != "win32"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
        except OSError:
            print("[JobShield] Could not start the local Python process.", file=sys.stderr)
            return 1
        started = threading.Event()
        pump = threading.Thread(target=relay_output, args=(child, url, started), daemon=True)
        pump.start()
        try:
            if not wait_for_app(child, url, started):
                # Only try the next port if a competing process occupied this one
                # between our bind probe and Streamlit's bind.
                if child.poll() is not None and not free_port(port):
                    print(f"[JobShield] Port {port} became busy during startup; trying the next port.", flush=True)
                    continue
                print("[JobShield] The local server did not become ready. See the output above; use Check_JobShield.bat to diagnose.", file=sys.stderr)
                return 1
            print(f"[JobShield] Ready: {url}", flush=True)
            if open_browser:
                try:
                    if not webbrowser.open(url, new=2):
                        print("[JobShield] Open the Ready address above in your browser.", flush=True)
                except (OSError, webbrowser.Error):
                    print("[JobShield] Open the Ready address above in your browser.", flush=True)
            return 0 if child.wait() == 0 else 1
        except KeyboardInterrupt:
            print("\n[JobShield] Stopping the local server.", flush=True)
            return 0
        finally:
            stop_child(child)
            pump.join(timeout=1)
    print("[JobShield] All local ports 8501-8510 are busy. Stop a previous instance or other local service and retry.", file=sys.stderr)
    return 1


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Print the ready URL without opening a browser.")
    options = parser.parse_args(argv)
    status = check_jobshield.main([])
    if status:
        return status
    # When a POSIX process runner requests shutdown, also release the local port.
    if sys.platform != "win32":
        signal.signal(signal.SIGTERM, _interrupt)
    try:
        return launch(open_browser=not options.no_browser)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
