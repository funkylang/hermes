"""director_hook.py — spawn the Director script as a non-blocking child.

superhermes spawns this once per llama-server generation completion (Michael's
design: "spawn a script whenever the llama-server completes message
generation"). The child runs an external program (Funky / C / shell — the
Director is not Python), with TWO separate output pipes the parent registers
with IoObject so the existing select() loop drains them alongside keyboard
input:

  stdout -> the auto-reply channel. Per the input_hook contract (the CLI's
            hermes_cli/input_hook.py): exit 0 + non-empty stdout means the
            text IS the next user input — superhermes routes it through its
            normal submit path (slash commands included).
  stderr -> the diagnostics channel. Rendered under a "Diagnostics" header,
            never interpreted as input.

Nothing blocks the TUI: "select can handle this."

Pattern reference:
  - tool_worker.py (fork + os.pipe + child fd hygiene + parent drops child ends)
  - funky_beta runtime_templates/exec.template std::create_process
    (pipe + fork + dup2; here simplified to fire-and-forget — the Director hook
    runs per generation, so no command pipe / owner loop is needed)

Unlike tool_worker, the child execvp's an external program rather than running
in-image Python, so it does NOT need model_tools inherited (no ~1s import to
avoid). The parent reaps with waitpid once both pipes hit EOF.

Public API (parent side):
    pid, out_fd, err_fd = spawn_director_script(script_path, argv)
    # register BOTH fds with IoObject (io.fds[id] = fd; io.read_jobs.append(...))
    # drain READ events per role; on both CLOSED -> os.waitpid(pid, 0);
    # os.close both fds. Decision logic lives in the caller: exit 0 + non-empty
    # stdout -> treat as user input; stderr -> diagnostics rendering.

Presence commands (annotation-3, Michael's rulings 2026-12-22): The Director
is ONE program with two modes — argv[1] selects hook mode (the 4-slot spawn
above) or a command dispatch:

    director-v1 afk     "" "" ""      # announce absence  -> exit 0, "presence: afk"
    director-v1 present "" "" ""      # announce presence -> exit 0, "presence: present"

Slots 2-4 are the unused hook slots passed as EMPTY strings (the waterproofing
rule: a five-slot call is structurally unreachable from model-generated text,
which can never carry argv). The interface is WRITE-ONLY — there is no query;
clients track the mode they last set. Exit codes: 0 announced, 2 usage error,
3 write failed (caller reports once and moves on — never blocks input).

run_presence_command() below is the BLOCKING convenience wrapper for these
(fork + pipes + reap); superhermes calls it from the composer-submit path,
where latency is one local process exec — acceptable for a presence flip that
must land BEFORE the agent's next turn is judged.

This module is the SPAWN PRIMITIVE only. Wiring it into superhermes' event
loop (deferred fork at generation completion, box rendering) lives in
superhermes.py (_maybe_spawn_director / _on_director_closed).
"""

from __future__ import annotations

import os


def spawn_director_script(script_path: str, argv: list[str] | None = None):
    """Fork + exec the Director script; return (pid, out_read_fd, err_read_fd).

    Non-blocking in the parent: os.pipe() and os.fork() do not wait on I/O.
    The script's output arrives later as bytes on the two read fds; the caller
    drains them via its select() loop and reaps `pid` once both hit EOF.

    Child fd hygiene (mirrors tool_worker.wire_worker_pipes + exec.template):
      stdout -> pipe A the parent reads   (the auto-reply / user-input channel)
      stderr -> pipe B the parent reads   (diagnostics only — kept SEPARATE so
                                          diagnostics can never be mistaken
                                          for input, and never leak to the
                                          TUI's terminal directly)
      stdin  -> /dev/null               (a misbehaving hook can never consume
                                          the user's keystrokes from the tty)
    The child execvp's `script_path` with `argv` (default: just the script);
    on exec failure it writes a marker line to STDERR (the diagnostics
    channel) and exits non-zero, so stdout stays empty and the caller's
    exit-0-gate rejects it instead of treating an error as user input.
    """
    if argv is None:
        argv = [script_path]

    out_read_fd, out_write_fd = os.pipe()
    err_read_fd, err_write_fd = os.pipe()
    pid = os.fork()

    if pid == 0:
        # ---- CHILD image (never returns) ----
        try:
            # stdout -> pipe A, stderr -> pipe B (separate channels).
            os.dup2(out_write_fd, 1)   # fd 1 -> auto-reply pipe
            os.dup2(err_write_fd, 2)   # fd 2 -> diagnostics pipe
            os.close(out_read_fd)      # child never reads its own output back
            os.close(err_read_fd)
            for fd in (out_write_fd, err_write_fd):
                if fd > 2:
                    os.close(fd)

            # stdin -> /dev/null (protect the user's TUI keystrokes).
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, 0)
            if devnull > 2:
                os.close(devnull)

            os.execvp(argv[0], argv)
        except OSError as exc:
            # exec failed (missing/non-executable script): emit a marker on
            # the DIAGNOSTICS channel so the parent's drain sees a real error,
            # not a silent pipe; stdout stays empty (no fake user input).
            try:
                msg = f"director_hook: exec failed: {type(exc).__name__}: {exc}\n"
                os.write(2, msg.encode("utf-8", "replace"))
            except OSError:
                pass
        finally:
            os._exit(127)   # never run Python atexit / flush inherited buffers

    # ---- PARENT: drop the child-side ends; keep both read fds for the loop ----
    os.close(out_write_fd)
    os.close(err_write_fd)
    return pid, out_read_fd, err_read_fd


def reap(pid: int) -> int:
    """Block-reap a finished Director child and return its exit status.

    Called by superhermes once the stdout pipe reports CLOSED (EOF), so the
    child has already exited or is about to; waitpid(0) will not stall the
    event loop in practice. Returns the raw wait status (use os.WIFEXITED /
    os.WEXITSTATUS to interpret). Best-effort: never raises for an already-
    reaped or vanished pid.
    """
    try:
        _, status = os.waitpid(pid, 0)
        return status
    except (ChildProcessError, OSError):
        return -1


def run_presence_command(script_path: str, mode: str):
    """Announce presence: BLOCKING convenience wrapper over the spawn primitive.

    argv shape (waterproofing — Michael, annotation-3): [script, mode, "", "", ""]
    — the command word in argv[1], unused hook slots 2-4 as empty strings.
    Returns (exit_code, stdout_text). Only exit 0 means "announced"; 2 = usage
    error, 3 = write failed, -1 = spawn/reap failure. stderr is returned too so
    the caller can render it as a diagnostic ONCE and move on (fail-open: a
    presence write must never block input).

    Latency note: this blocks the event loop for one local process exec (~ms),
    acceptable for a presence flip that must land BEFORE the agent's next turn
    is judged — the Director hook mode stays fully non-blocking as before.
    """
    if not script_path:
        return (-1, "director_hook: no script path configured")
    argv = [script_path, mode, "", "", ""]
    try:
        pid, out_fd, err_fd = spawn_director_script(script_path, argv)
    except OSError as exc:
        return (-1, f"director_hook: spawn failed: {exc}")

    # Drain both pipes to EOF (the child exits quickly — presence writes are
    # one atomic temp+rename), then reap. Bounded read so a misbehaving hook
    # cannot wedge us on its output. Sequential drains are deadlock-safe HERE
    # only because the Director emits one short line per channel; a hook that
    # fills a 64K pipe before exiting would block the other drain — acceptable
    # for our own trusted binary, flagged so future hooks know the constraint.
    out_chunks = []
    err_chunks = []
    try:
        while True:
            data = os.read(out_fd, 4096)
            if not data:
                break
            out_chunks.append(data)
        while True:
            data = os.read(err_fd, 4096)
            if not data:
                break
            err_chunks.append(data)
    finally:
        for fd in (out_fd, err_fd):
            try:
                os.close(fd)
            except OSError:
                pass

    status = reap(pid)
    exit_code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
    out_text = b"".join(out_chunks).decode("utf-8", "replace").strip()
    err_text = b"".join(err_chunks).decode("utf-8", "replace").strip()
    # Surface stderr (if any) as a parenthetical so the caller's single
    # diagnostic carries the full story. Exit 0 + clean stdout is the only
    # success shape; everything else is reported once and ignored after.
    if err_text:
        out_text = f"{out_text} ({err_text})" if out_text else err_text
    return (exit_code, out_text)
