#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_director_hook.py — verify the Director-script spawn primitive.

Standalone (no TTY / no superhermes): director_hook only uses os.fork/pipe/
execvp/waitpid, so this test exercises it directly. Mirrors the convention of
test_tool_worker.py (repo-root + frontend on sys.path).

Covers:
  1. happy path   — stub script writes stdout and stderr; they arrive on
                      SEPARATE pipes (stdout = auto-reply channel, stderr =
                      diagnostics channel) and the expected exit code is reaped.
  2. exec failure — missing script yields the error marker on the DIAGNOSTICS
                      channel + exit 127, stdout stays empty so no fake user
                      input can emerge (fail-open, TUI never stalls).

Run:  .venv/bin/python frontend/tests/test_director_hook.py
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import director_hook  # noqa: E402


def _read_all(fd: int) -> bytes:
    """Drain a pipe to EOF (child has exited by the time this runs)."""
    chunks = []
    while True:
        data = os.read(fd, 65536)
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


def _write_stub(dirpath: str, body: str) -> str:
    path = os.path.join(dirpath, "stub_director.sh")
    with open(path, "w", encoding="utf-8") as f:
        f.write("#!/bin/sh\n" + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_happy_path():
    with tempfile.TemporaryDirectory() as td:
        stub = _write_stub(td, 'echo "hello from director"\necho "warn line" >&2\nexit 3\n')
        pid, out_fd, err_fd = director_hook.spawn_director_script(stub, [stub])
        try:
            out = _read_all(out_fd).decode("utf-8", "replace")
            err = _read_all(err_fd).decode("utf-8", "replace")
            status = director_hook.reap(pid)
        finally:
            os.close(out_fd)
            os.close(err_fd)
        assert "hello from director" in out, f"stdout missing: {out!r}"
        assert "warn line" not in out, f"stderr leaked into stdout: {out!r}"
        assert "warn line" in err, f"stderr missing on diagnostics pipe: {err!r}"
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 3, \
            f"expected exit 3, got status {status}"
    print("PASS: happy path (channels separate, exit code reaped)")


def test_exec_failure_fail_open():
    with tempfile.TemporaryDirectory() as td:
        missing = os.path.join(td, "does_not_exist")
        pid, out_fd, err_fd = director_hook.spawn_director_script(missing, [missing])
        try:
            out = _read_all(out_fd).decode("utf-8", "replace")
            err = _read_all(err_fd).decode("utf-8", "replace")
            status = director_hook.reap(pid)
        finally:
            os.close(out_fd)
            os.close(err_fd)
        # The marker lands on the DIAGNOSTICS channel; stdout stays EMPTY so
        # the caller's exit-0-gate can never turn a spawn error into input.
        assert "exec failed" in err, f"no error marker on exec failure: {err!r}"
        assert out == "", f"stdout must stay empty on exec failure: {out!r}"
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 127, \
            f"expected exit 127, got status {status}"
    print("PASS: exec failure fail-open (diagnostics marker + empty stdout + exit 127)")


def test_default_argv():
    """spawn with argv=None passes just the script path (execvp semantics)."""
    with tempfile.TemporaryDirectory() as td:
        stub = _write_stub(td, 'echo "argv-default-ok"\nexit 0\n')
        pid, out_fd, err_fd = director_hook.spawn_director_script(stub)   # argv defaults
        try:
            out = _read_all(out_fd).decode("utf-8", "replace")
            status = director_hook.reap(pid)
        finally:
            os.close(out_fd)
            os.close(err_fd)
        assert "argv-default-ok" in out, f"default argv failed: {out!r}"
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    print("PASS: default argv (script-only execvp)")


if __name__ == "__main__":
    test_happy_path()
    test_exec_failure_fail_open()
    test_default_argv()
    print("\nAll director_hook primitive tests passed.")
