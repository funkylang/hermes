"""tool_worker.py — run hermes tools as forked child processes over pipes.

superhermes is one process / one thread and never performs blocking I/O in-
process. Every tool call runs in a forked child that:
  - inherits superhermes' already-imported model_tools (no ~1s re-import per call),
  - does its (potentially blocking) work there,
  - writes exactly ONE NDJSON line with the result back over a pipe,
  - hard-exits so atexit/inherited-stdio side effects never leak to us.

The parent never blocks: it reads the pipe's read-end non-blockingly inside the
io_object select() loop and reaps the child with waitpid(WNOHANG).

Pattern reference: funky_beta runtime_templates/exec.template (pipe + fork + dup2,
FD hygiene, one-way result channel per call).

This is a library (import-only): no shebang, no __main__ side effects. The only
functions superhermes calls are the parent-side ones below; the child-side
helpers run in the forked image and never return.

Parent API:
    pid, rfd = spawn_tool_worker(tool_name, tool_args, session_id)
    # register rfd with io_object (io.fds[worker_id] = rfd; start_reading(...));
    # on its READ event parse the NDJSON line; on CLOSED waitpid(pid, WNOHANG).

Precondition: model_tools must be imported in superhermes BEFORE any spawn, so
the child inherits it. Importing it inside a fresh fork costs ~1s and defeats the
whole point — superhermes does that once at startup (conventional init).
"""

import json
import os


# ── Parent side ─────────────────────────────────────────────────────────────


def spawn_tool_worker(tool_name, tool_args, session_id, task_id=None):
    """Fork a tool worker for one call. Returns (pid, result_read_fd).

    Non-blocking in the parent: os.pipe() and os.fork() do not wait on I/O. The
    result arrives later as bytes on result_read_fd; superhermes drains it via
    its select() loop. The caller must reap pid once the pipe hits EOF.

    The request (tool_name / tool_args / ids) crosses via ordinary Python args to
    run_child_tool_call — no second pipe needed because the child runs in-image.
    """
    result_read_fd, result_write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        # CHILD image: route stdout onto the pipe and run the tool. Never touches
        # any other inherited fd (TUI, io_object, sockets). Cleanup on /stop / exit
        # kills this whole process subtree by walking /proc (see superhermes), so
        # no per-worker process-group juggling is needed here.
        wire_result_pipe(result_write_fd, result_read_fd)
        run_child_tool_call(tool_name, tool_args, session_id, task_id)
        # unreachable — run_child_tool_call ends with os._exit(0)

    # PARENT: drop the write end; keep the read end for the event loop.
    os.close(result_write_fd)
    return pid, result_read_fd


# ── Child side (runs in the forked image; never returns) ────────────────────


def wire_result_pipe(write_fd, read_fd):
    """Exec.template fd hygiene, child-only: stdout -> result pipe, stderr off.

    The child's entire output channel becomes the result pipe (via dup2 onto
    stdout), so even an incidental print() lands where superhermes expects it —
    and nothing can escape to our TUI or clobber inherited descriptors.
    """
    os.close(read_fd)                 # child never reads the pipe back
    os.dup2(write_fd, 1)              # fd 1 (stdout) -> result pipe
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)               # stderr -> /dev/null (clean; configurable later)
    os.close(write_fd)                # spare copy unneeded once dup2'd onto fd 1
    os.close(devnull)


def run_child_tool_call(tool_name, tool_args, session_id, task_id=None):
    """Execute one tool call in the child and emit its NDJSON result.

    model_tools is a sys.modules hit (inherited from superhermes), not a reload.
    Ends with os._exit(0) so Python atexit hooks and inherited stdio buffers are
    skipped — the only thing we trust across this boundary is the pipe write.
    """
    try:
        import model_tools

        result = model_tools.handle_function_call(
            tool_name, tool_args, task_id=task_id, session_id=session_id,
        )
        envelope = {"type": "result", "ok": True, "tool": tool_name, "result": result}
    except BaseException as exc:
        # Defensive: even an import error or a raise that slipped past hermes'
        # own handler becomes a well-formed error message, never a lost pipe.
        envelope = {
            "type": "result", "ok": False, "tool": tool_name,
            "error": f"{type(exc).__name__}: {exc}",
        }

    payload = json.dumps(envelope) + "\n"
    os.write(1, payload.encode("utf-8"))
    os._exit(0)


# ── Shared result envelope contract (documented for future frontends) ───────
#
# One NDJSON object per line on the worker's stdout. Fields:
#   type    : "result"            (more types will appear in P2: notifications)
#   tool    : tool name invoked
#   ok      : bool                True -> read `result`; False -> read `error`
#   result  : str                 the raw JSON string from handle_function_call
#   error   : str (optional)      present only when ok is False
