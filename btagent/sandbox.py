"""Run untrusted Python with no network, no credentials and one writable directory.

Uses macOS sandbox-exec. This contains mistakes and casual misuse by model-written
code; it is not a VM boundary, so do not point it at deliberately hostile code.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_OUTPUT = 20_000


class SandboxUnavailable(RuntimeError):
    pass


@dataclass
class Result:
    code: int
    output: str
    timed_out: bool = False


def _quote(path: Path | str) -> str:
    text = str(path)
    if '"' in text or "\\" in text:
        raise ValueError(f"unsupported character in path: {text}")
    return f'"{text}"'


def _profile(workdir: Path) -> str:
    venv = Path(sys.prefix).resolve()
    base = Path(sys.base_prefix).resolve()
    links = {venv, base, Path(sys.prefix), Path(sys.base_prefix)}
    runtime = " ".join(f"(subpath {_quote(p)})" for p in sorted(links))
    work = f"(subpath {_quote(workdir)})"
    # Later rules win.
    return f"""(version 1)
(allow default)
(deny network*)
(deny mach-lookup)
(deny process-fork)
(deny signal)
(allow signal (target self))
(deny process-exec*)
(allow process-exec* {runtime})
(deny file-write*)
(allow file-write* {work} (literal "/dev/null"))
(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var/folders"))
(allow file-read-data {runtime} {work})
"""


def run_python(script: Path, workdir: Path, timeout: float = 60) -> Result:
    """Run `script` (which must live in `workdir`) with `workdir` as its directory."""
    if sys.platform != "darwin" or not shutil.which("sandbox-exec"):
        raise SandboxUnavailable("the sandbox needs macOS sandbox-exec; refusing to run code unsandboxed")
    workdir = workdir.resolve()
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "LANG": "en_US.UTF-8",
    }
    # Output goes to a file so that a flood of prints cannot fill our memory.
    with tempfile.TemporaryFile() as sink:
        process = subprocess.Popen(
            ["/usr/bin/sandbox-exec", "-p", _profile(workdir), sys.executable, str(script.resolve())],
            cwd=workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        size = sink.seek(0, os.SEEK_END)
        if size <= MAX_OUTPUT:
            sink.seek(0)
            output = sink.read().decode(errors="replace")
        else:
            sink.seek(0)
            head = sink.read(MAX_OUTPUT // 2).decode(errors="replace")
            sink.seek(-MAX_OUTPUT // 2, os.SEEK_END)
            tail = sink.read().decode(errors="replace")
            output = f"{head}\n... [{size - MAX_OUTPUT} bytes cut] ...\n{tail}"
    return Result(process.returncode, output, timed_out)
