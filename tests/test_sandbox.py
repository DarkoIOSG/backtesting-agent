from pathlib import Path

import pytest

from btagent import sandbox


def run(tmp_path, code, timeout=20):
    script = tmp_path / "s.py"
    script.write_text(code)
    return sandbox.run_python(script, tmp_path, timeout)


def test_runs_numpy_and_writes_inside(tmp_path):
    result = run(tmp_path, "import pandas, pathlib; pathlib.Path('out').write_text('x'); print('done')")
    assert result.code == 0 and "done" in result.output
    assert (tmp_path / "out").read_text() == "x"


@pytest.mark.parametrize(
    "code",
    [
        "import socket; socket.create_connection(('1.1.1.1', 443), 3)",
        f"open({str(Path(__file__).resolve())!r}).read()",
        f"import os; os.listdir({str(Path.home())!r})",
        "open('/tmp/btagent_escape', 'w')",
        "import subprocess; subprocess.run(['/bin/ls'], check=True)",
        "import os; os.fork()",
        "import os; os.kill(os.getppid(), 0)",
    ],
    ids=["network", "read-repo", "list-home", "write-outside", "exec", "fork", "signal"],
)
def test_blocks(tmp_path, code):
    result = run(tmp_path, code)
    assert result.code != 0
    assert "Error" in result.output


def test_hides_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-value")
    assert "secret-value" not in run(tmp_path, "import os; print(dict(os.environ))").output


def test_timeout_and_output_cap(tmp_path):
    assert run(tmp_path, "while True: pass", timeout=1).timed_out
    assert len(run(tmp_path, "print('x' * 1_000_000)").output) < 2 * sandbox.MAX_OUTPUT
