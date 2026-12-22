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


def test_presence_command_shape_and_exit_codes():
    """run_presence_command: five-slot argv shape + exit-code passthrough.

    The stub echoes its argv back so the WATERPROOFING rule is verifiable:
    exactly [script, mode, "", "", ""] — command word in argv[1], unused hook
    slots 2-4 empty strings (a payload in those slots must be rejected by the
    real Director with exit 2; here we prove the SHAPE superhermes sends).
    """
    with tempfile.TemporaryDirectory() as td:
        # Stub echoes argv[1] and whether slots 2-4 are all empty.
        stub = _write_stub(
            td,
            'echo "mode=$1"\n'
            '[ -z "$2" ] && [ -z "$3" ] && [ -z "$4" ] && echo "slots-empty"\n'
            'exit 0\n')
        code, out = director_hook.run_presence_command(stub, "afk")
        assert code == 0, f"expected exit 0, got {code}: {out!r}"
        assert "mode=afk" in out, f"argv[1] not the mode: {out!r}"
        assert "slots-empty" in out, f"slots 2-4 not empty strings: {out!r}"

        # Exit-code passthrough (usage error / write failure shapes).
        usage = _write_stub(td, 'echo "director: usage"\nexit 2\n')
        code, out = director_hook.run_presence_command(usage, "bogus")
        assert code == 2, f"expected exit 2 passthrough, got {code}"
        failed = _write_stub(td, 'echo "write failed" >&2\nexit 3\n')
        code, out = director_hook.run_presence_command(failed, "present")
        assert code == 3, f"expected exit 3 passthrough, got {code}"
        # stderr surfaced alongside stdout for the caller's one-shot diagnostic.
        assert "write failed" in out, f"stderr not surfaced: {out!r}"

        # No script configured -> (-1, reason), never raises.
        code, out = director_hook.run_presence_command("", "afk")
        assert code == -1 and "no script path" in out, f"empty path: {code} {out!r}"
    print("PASS: presence command (five-slot shape, exit codes, stderr surfacing)")


if __name__ == "__main__":
    test_happy_path()
    test_exec_failure_fail_open()
    test_default_argv()
    test_presence_command_shape_and_exit_codes()
    print("\nAll director_hook primitive tests passed.")
