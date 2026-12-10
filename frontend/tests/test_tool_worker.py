#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_tool_worker.py — end-to-end P0/P2 tests: real tool calls via fork+pipe.

Exercises the actual frontend/tool_worker.py deliverable (not a mock) by making
superhermes' exact runtime move: import model_tools once, spawn workers for real
tool calls, drain their pipes non-blockingly with select(), reap them, and check
the NDJSON protocol. No TTY or io_object needed — this isolates the IPC.

  Test 1 (P0): one-shot worker runs read_file; single "result" line; exit 0.
  Test 2 (P2): terminal(background=true) promotes the worker to an owner; a
               process_manage(poll) routed over the command pipe is answered by
               the same child; on background exit a "sideband" completion event
               arrives and the owner then exits cleanly.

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


def read_lines_until(read_fd, timeout_s: float, max_lines: int = 100):
    """Non-blocking read of NDJSON lines until timeout. Returns (lines, raw_eof).

    The owner worker stays alive after its result line, so EOF is not expected
    mid-test — a plain drain like the P0 one would hang; hence the timeout form.
    """
    buffer = b""
    lines = []
    while len(lines) < max_lines:
        ready, _, _ = select.select([read_fd], [], [], timeout_s)
        if not ready:
            return lines, False
        chunk = os.read(read_fd, 65536)
        if not chunk:
            buffer += b""  # EOF
            if buffer.strip():
                lines.extend(ln for ln in buffer.decode("utf-8").splitlines() if ln.strip())
            return lines, True
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if line.strip():
                lines.append(line.decode("utf-8"))
    return lines, False


def main() -> int:
    rc = test_one_shot()
    if rc != 0:
        return rc
    return test_owner_pattern()


# ── Test 1 (P0): one-shot worker ─────────────────────────────────────────────


def test_one_shot() -> int:
    print("── P0: one-shot worker (read_file) " + "─" * 30)
    tool_name = "read_file"
    tool_args = {"path": "/etc/hostname"}
    session_id = "tool-worker-p0-test"

    pid, read_fd, cmd_fd = tool_worker.spawn_tool_worker(tool_name, tool_args, session_id)
    raw_lines, eof = read_lines_until(read_fd, timeout_s=10.0, max_lines=5)
    status = os.waitpid(pid, 0)[1]
    for fd in (read_fd, cmd_fd):
        try:
            os.close(fd)
        except OSError:
            pass

    exit_code = os.waitstatus_to_exitcode(status)
    print(f"child exit code : {exit_code}")
    print(f"eof             : {eof}")
    print(f"ndjson lines    : {len(raw_lines)}")

    if not eof or len(raw_lines) != 1:
        print(f"FAIL: expected EOF with exactly 1 NDJSON line, got {len(raw_lines)}")
        return 1
    if exit_code != 0:
        print("FAIL: child did not exit 0")
        return 1

    envelope = json.loads(raw_lines[0])
    print(f"envelope type   : {envelope.get('type')}")
    print(f"owned_sessions  : {envelope.get('owned_sessions')}")

    if envelope.get("type") != "result" or envelope.get("tool") != tool_name:
        print("FAIL: malformed envelope header")
        return 1
    if envelope.get("owned_sessions"):
        print("FAIL: read_file must not register background sessions")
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
    if not ("agency" in content):
        print("FAIL: unexpected hostname content")
        return 1

    print("PASS: P0 one-shot worker\n")
    return 0


# ── Test 2 (P2): owner-worker pattern (background terminal + routing) ────────


def test_owner_pattern() -> int:
    print("── P2: owner worker (terminal background=true) " + "─" * 17)

    # Step 1: spawn a background process through the real terminal tool.
    # sleep 8 keeps the owner alive long enough for step 2's routed poll.
    # notify_on_complete: true -> hermes queues a completion event on exit,
    # which our owner must relay as a side-band line (P2's core promise).
    pid, read_fd, cmd_fd = tool_worker.spawn_tool_worker(
        "terminal",
        {"command": "sleep 8; echo bg-test-done", "background": True,
         "notify_on_complete": True},
        session_id="tool-worker-p2-test",
    )
    # Only the result line is expected right now: return on the first.
    lines, _ = read_lines_until(read_fd, timeout_s=30.0, max_lines=1)
    if not lines:
        print("FAIL: no result line from background-spawn worker")
        os._exit(1)

    envelope = json.loads(lines[0])
    owned = envelope.get("owned_sessions") or []
    print(f"result ok       : {envelope.get('ok')}")
    print(f"owned_sessions  : {owned}")
    if not envelope.get("ok") or len(owned) != 1:
        print(f"FAIL: expected exactly one owned background session, got {owned!r}")
        if not envelope.get("ok"):
            print(f"       error: {envelope.get('error')}")
        return 1
    sid = owned[0]

    # Step 2: the worker must still be alive (owner) — verify it is routable.
    seq = 42
    tc_args = {"action": "poll", "session_id": sid}
    tool_worker.send_owner_command(cmd_fd, seq, "process_manage", tc_args)
    # Only ONE response line is expected here: return on the first, don't wait.
    resp_lines, _ = read_lines_until(read_fd, timeout_s=30.0, max_lines=1)
    if not resp_lines:
        print("FAIL: no response to routed process_manage(poll)")
        return 1
    resp = json.loads(resp_lines[0])
    print(f"response type   : {resp.get('type')}")
    print(f"response id     : {resp.get('id')}")
    if resp.get("type") != "response" or resp.get("id") != seq:
        print(f"FAIL: malformed response envelope: {resp_lines[0][:200]}")
        return 1
    poll = json.loads(resp.get("result", "{}"))
    print(f"poll status     : {poll.get('status')}")
    if not resp.get("ok"):
        print(f"FAIL: poll error: {resp.get('error')}")
        return 1

    # Step 3: the background process exits after ~2s; the owner must relay its
    # completion as a side-band event, then exit itself.
    sideband = None
    for _ in range(20):  # up to ~20s total
        more_lines, eof = read_lines_until(read_fd, timeout_s=1.0, max_lines=10)
        for ln in more_lines:
            msg = json.loads(ln)
            if msg.get("type") == "sideband" and msg.get("session_id") == sid:
                sideband = msg
        if sideband or eof:
            break
    print(f"sideband relayed: {bool(sideband)}")
    if sideband:
        print(f"sideband text   : {sideband.get('text', '')[:120]!r}")
    if not sideband:
        print("FAIL: no completion side-band event from the owner")
        return 1

    # Step 4: after its last child exits, the owner must close itself (EOF).
    _lines, eof = read_lines_until(read_fd, timeout_s=30.0)
    status = os.waitpid(pid, 0)[1]
    exit_code = os.waitstatus_to_exitcode(status)
    print(f"owner exit code : {exit_code}")
    print(f"owner eof       : {eof}")
    for fd in (read_fd, cmd_fd):
        try:
            os.close(fd)
        except OSError:
            pass

    if not eof or exit_code != 0:
        print("FAIL: owner did not exit 0 cleanly after its children left")
        return 1

    print("PASS: P2 owner-worker pattern (spawn + route + side-band + exit)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
