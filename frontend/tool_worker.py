"""tool_worker.py — run hermes tools as forked child processes over pipes.

superhermes is one process / one thread and never performs blocking I/O in-
process. Every tool call runs in a forked child that:
  - inherits superhermes' already-imported model_tools (no ~1s re-import per call),
  - does its (potentially blocking) work there,
  - writes NDJSON lines back over the result pipe,
  - hard-exits so atexit/inherited-stdio side effects never leak to us.

The parent never blocks: it reads the pipes non-blockingly inside the
io_object select() loop and reaps the child with waitpid(WNOHANG).

Pattern reference: funky_beta runtime_templates/exec.template (pipe + fork +
dup2, FD hygiene, one-way result channel per call) — extended here with a
second pipe so one worker can act as an "owner" of background processes.

Parent API:
    pid, rfd, cmd_fd = spawn_tool_worker(tool_name, tool_args, session_id)
    # register rfd with io_object (io.fds[worker_id] = rfd; start_reading(...));
    # on its READ event parse the NDJSON line(s); on CLOSED waitpid(pid).
    # cmd_fd is only used by superhermes for process_manage calls that must be
    # routed to an owner worker (the child's stdin): one NDJSON command per call.

Precondition: model_tools must be imported in superhermes BEFORE any spawn, so
the child inherits it. Importing it inside a fresh fork costs ~1s and defeats
the whole point — superhermes does that once at startup (conventional init).
"""

import json
import os


# ── Parent side ─────────────────────────────────────────────────────────────


def spawn_tool_worker(tool_name, tool_args, session_id, task_id=None):
    """Fork a tool worker for one call. Returns (pid, result_read_fd, cmd_write_fd).

    Non-blocking in the parent: os.pipe() and os.fork() do not wait on I/O. The
    result arrives later as bytes on result_read_fd; superhermes drains it via
    its select() loop. The caller must reap pid once the pipe hits EOF.

    The request (tool_name / tool_args / ids) crosses via ordinary Python args to
    run_child_tool_call — no second pipe needed because the child runs in-image.

    cmd_write_fd is the parent's end of the command pipe (the child's stdin).
    One-shot workers never read it; superhermes keeps it open only for workers
    that promoted themselves to owners (see envelope `owned_sessions`) and closes
    it when it routes process_manage calls to them, or when they exit.
    """
    result_read_fd, result_write_fd = os.pipe()
    cmd_read_fd, cmd_write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        # CHILD image: stdout -> result pipe, stdin -> command pipe, run the tool.
        # Never touches any other inherited fd (TUI, io_object, sockets). Pointing
        # stdin at our own pipe also means a misbehaving tool can never consume
        # the user's TUI keystrokes from the inherited terminal. Cleanup on /stop
        # / exit kills this whole process subtree by walking /proc (see
        # superhermes), so no per-worker process-group juggling is needed here.
        wire_worker_pipes(result_write_fd, result_read_fd, cmd_read_fd, cmd_write_fd)
        run_child_tool_call(tool_name, tool_args, session_id, task_id)
        # unreachable — run_child_tool_call ends with os._exit(0)

    # PARENT: drop the child-side ends; keep both working ends for the loop.
    os.close(result_write_fd)
    os.close(cmd_read_fd)
    return pid, result_read_fd, cmd_write_fd


def send_owner_command(cmd_fd, seq_id, tool_name, tool_args):
    """Route one tool call to an existing owner worker over its command pipe.

    Used by superhermes for process_manage calls whose session lives in that
    owner's registry copy (the forked children that spawn background processes
    never return them to us). Blocks only on write to a pipe buffer — the
    commands are small, so this is non-blocking in practice.
    """
    payload = json.dumps({"id": seq_id, "tool": tool_name, "args": tool_args}) + "\n"
    data = payload.encode("utf-8")
    while data:
        n = os.write(cmd_fd, data)
        data = data[n:]


# ── Child side (runs in the forked image; never returns) ────────────────────


def wire_worker_pipes(result_write_fd, result_read_fd, cmd_read_fd, cmd_write_fd):
    """Exec.template fd hygiene, child-only.

    - stdout  -> result pipe   (every output byte lands where superhermes reads)
    - stdin   -> command pipe  (owner loop's input channel; /dev/null-like EOF
                                for one-shot workers once the parent closes it)
    - stderr  -> /dev/null     (clean; configurable later)

    The child's stdio becomes our pipes, so even an incidental print() or a tool
    that reads stdin stays inside this worker — nothing can escape to our TUI.
    """
    os.close(result_read_fd)              # child never reads the result pipe back
    os.dup2(result_write_fd, 1)           # fd 1 (stdout) -> result pipe
    os.close(result_write_fd)             # spare copy unneeded once dup2'd

    os.close(cmd_write_fd)                # child never writes the command pipe back
    os.dup2(cmd_read_fd, 0)               # fd 0 (stdin)  -> command pipe
    os.close(cmd_read_fd)                 # spare copy unneeded once dup2'd

    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)                   # stderr -> /dev/null
    os.close(devnull)


def run_child_tool_call(tool_name, tool_args, session_id, task_id=None):
    """Execute one tool call in the child and emit its NDJSON result.

    model_tools is a sys.modules hit (inherited from superhermes), not a reload.

    After the call, if the tool registered background processes with hermes'
    process registry (terminal(background=true) and friends), this worker becomes
    their "owner" instead of exiting: it enters _owner_loop() and stays alive to
    service process_manage commands routed at it over the command pipe and to
    relay completion/heartbeat/watch side-band events back to superhermes.

    One-shot workers (no background processes) end with os._exit(0) so Python
    atexit hooks and inherited stdio buffers are skipped — the only thing we
    trust across this boundary is the pipe writes.
    """
    owned = _running_session_ids()  # sessions already running in this copy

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

    # New background sessions registered by THIS call: the diff of the in-memory
    # registry before/after. The parent's own copy never sees them — only this
    # child's forked image and its (inherited) Popen handles do.
    envelope["owned_sessions"] = sorted(_running_session_ids() - owned)

    _write_line(envelope)

    if not envelope["owned_sessions"]:
        os._exit(0)

    _owner_loop(session_id, task_id, set(envelope["owned_sessions"]))


def _running_session_ids():
    """IDs of sessions hermes' process registry currently tracks in THIS process.

    Read via the registry singleton's internal dict (the only way to get ids, not
    just a count). Coupling note: if hermes renames `_running`, this returns an
    empty set and workers never promote to owners — the system degrades to
    one-shot semantics instead of crashing.
    """
    try:
        from tools.process_registry import process_registry as reg
        return set(reg._running.keys())
    except Exception:
        return set()


def _drain_sideband(reg):
    """Collect (event, text) notification pairs from this copy's completion queue.

    drain_notifications() with no filter is hermes' "legacy single-session" mode:
    it consumes everything queued in this process — exactly what an owner wants,
    since every event here belongs to its own background children.
    """
    try:
        return list(reg.drain_notifications(session_key="", owns_event=None))
    except Exception:
        return []  # side-band must never kill the owner


def _owner_loop(session_id, task_id, owned_sessions):
    """Serve process_manage commands + relay registry events until children exit.

    This child now holds the only live copy of the background sessions (its
    Popen handles, its reader threads, its in-memory registry). The loop:
      - waits up to 1s on the command pipe for routed tool calls,
      - every tick drains completion/heartbeat/watch events -> side-band lines,
      - exits when none of its processes are running anymore (hermes persists
        finished results to disk anyway, so late polls still work via fresh forks).
    Never returns; ends with os._exit(0).
    """
    import select as _select

    from tools.process_registry import process_registry as reg
    stdin_buf = b""
    stdin_eof = False

    while True:
        # 1. Commands from superhermes (its stdin pipe), non-blocking 1s tick.
        try:
            ready, _, _ = _select.select([0], [], [], 1.0)
        except (OSError, ValueError):
            break
        if not stdin_eof and 0 in ready:
            chunk = os.read(0, 65536)
            if not chunk:
                stdin_eof = True  # parent closed the pipe; no more commands
            else:
                stdin_buf += chunk
            while b"\n" in stdin_buf:
                line, stdin_buf = stdin_buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    cmd = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue  # malformed line: drop, don't die
                _write_line(_handle_owner_command(cmd, session_id, task_id))

        # 2. Side-band: relay this copy's process notifications upward.
        for evt, text in _drain_sideband(reg):
            if not isinstance(evt, dict) or evt.get("session_id") not in owned_sessions:
                continue  # never leak foreign events through our pipe
            _write_line({
                "type": "sideband",
                "session_id": evt.get("session_id", ""),
                "event": evt,
                "text": text or "",
            })

        # 3. Release when all owned background processes have exited.
        if not (set(reg._running.keys()) & owned_sessions):
            # One last drain so the final completion event is relayed.
            for evt, text in _drain_sideband(reg):
                if isinstance(evt, dict) and evt.get("session_id") in owned_sessions:
                    _write_line({
                        "type": "sideband",
                        "session_id": evt.get("session_id", ""),
                        "event": evt,
                        "text": text or "",
                    })
            break

    os._exit(0)


def _handle_owner_command(cmd, session_id, task_id):
    """Run one routed tool call in the owner's registry copy; reply by id."""
    cmd_id = cmd.get("id")
    try:
        import model_tools
        out = model_tools.handle_function_call(
            cmd.get("tool", ""), cmd.get("args", {}),
            task_id=task_id, session_id=session_id,
        )
        return {"type": "response", "id": cmd_id, "ok": True, "result": out}
    except BaseException as exc:
        return {
            "type": "response", "id": cmd_id, "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _write_line(obj):
    """Write one NDJSON line to the result pipe (fd 1 in the child)."""
    os.write(1, (json.dumps(obj) + "\n").encode("utf-8"))


# ── Shared worker-pipe protocol contract (documented for future frontends) ───
#
# Result pipe (child -> parent), one NDJSON object per line:
#   type    : "result"            initial call finished
#             "response"          reply to a routed command (matches its id)
#             "sideband"          process notification relayed from an owner
#   result  : str                 raw JSON string from handle_function_call
#   ok      : bool                True -> read `result`; False -> read `error`
#   error   : str (optional)      present only when ok is False
#   tool    : tool name invoked   ("result" lines only)
#   id      : int (optional)      command id echoed back ("response" only)
#   owned_sessions: list[str]     background session ids this call spawned,
#                                 non-empty => worker stays alive as their owner
#   event   : dict                raw registry notification ("sideband" only)
#   text    : str                 formatted notification text ("sideband")
#
# Command pipe (parent -> child), one NDJSON object per line:
#   id      : int                 echoed back in the "response" line
#   tool    : str                 tool to run in the owner (e.g. process_manage)
#   args    : dict                its arguments, verbatim from the model
