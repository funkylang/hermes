#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_tool_worker.py — end-to-end P0 test: one real tool call via fork+pipe.

Exercises the actual frontend/tool_worker.py deliverable (not a mock) by making
superhermes' exact runtime move: import model_tools once, spawn a worker for a
real read_file call, drain its pipe non-blockingly with select(), reap it, and
check the NDJSON envelope. No TTY or io_object needed — this isolates the IPC.

Run from anywhere:  .venv/bin/python frontend/tests/test_tool_worker.py
"""

from __future__ import annotations

import json
import os
import select
import sys

# REPO = the hermes checkout (model_tools lives here); FRONTEND = tool_worker.py.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import model_tools  # noqa: E402,F401  conventional startup import; child inherits it
import tool_worker  # noqa: E402


def drain_result_pipe(read_fd, timeout_s: float = 5.0):
    """Read the worker's result pipe non-blockingly until EOF. Returns raw bytes."""
    buffer = b""
    while True:
        ready, _, _ = select.select([read_fd], [], [], timeout_s)
        if not ready:
            raise TimeoutError("worker produced no data within timeout")
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break  # EOF — worker exited and closed the write end
        buffer += chunk
    return buffer


def main() -> int:
    tool_name = "read_file"
    tool_args = {"path": "/etc/hostname"}
    session_id = "tool-worker-p0-test"

    pid, read_fd = tool_worker.spawn_tool_worker(tool_name, tool_args, session_id)

    raw = drain_result_pipe(read_fd)
    _, status = os.waitpid(pid, 0)  # reap the exited child
    os.close(read_fd)

    exit_code = os.waitstatus_to_exitcode(status)
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]

    ok = True
    print(f"child exit code : {exit_code}")
    print(f"ndjson lines    : {len(lines)}")

    if exit_code != 0:
        print("FAIL: child did not exit 0")
        return 1
    if len(lines) != 1:
        print(f"FAIL: expected exactly 1 NDJSON line, got {len(lines)}")
        return 1

    envelope = json.loads(lines[0])
    print(f"envelope type   : {envelope.get('type')}")
    print(f"envelope tool   : {envelope.get('tool')}")
    print(f"envelope ok     : {envelope.get('ok')}")

    if envelope.get("type") != "result" or envelope.get("tool") != tool_name:
        print("FAIL: malformed envelope header")
        return 1
    if not envelope.get("ok"):
        print(f"FAIL: tool reported an error: {envelope.get('error')}")
        return 1

    result = json.loads(envelope["result"])
    content = result.get("content", "")
    print(f"tool content    : {content!r}")
    if result.get("not_found"):
        print("FAIL: read_file reported not_found")
        return 1

    # /etc/hostname on this host is "agency"; assert the real value came through.
    ok = content.strip().splitlines()[-1] == "agency" or "agency" in content
    if not ok:
        print("FAIL: unexpected hostname content")
        return 1

    print("\nPASS: tool_worker fork/pipe harness works end-to-end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
