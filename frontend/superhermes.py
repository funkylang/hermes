#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""superhermes.py — the per-agent TUI frontend.

Architecture (one event loop, single-threaded):
  - pyterm.Terminal   terminal lifecycle + output rendering (position model)
  - pyterm.Window      output band: append-only scrollback-style message stream
  - pyterm.EditWindow  multi-line composer band above the status bar
                      (RETURN: newline · ALT-RETURN: send)
  - pyterm.KeyScanner raw stdin bytes -> symbolic keys (Funky-derived parser)
  - io_object         the event loop: get_events() multiplexes stdin AND the
                      AI socket in one select() call

Run:  python3 frontend/superhermes.py     (from the hermes repo root, any TTY)
Quit: Ctrl-C or /quit
Stop: /stop  (interrupts an in-flight response / tool round)
New:  /new   (reset the conversation to a fresh session, hermes /reset)
Sessions live in hermes' state.db like the CLI does: previous-session
context is carried over on launch, and every turn is persisted.
"""

import atexit
import json
import os
import signal
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

# pyterm lives in its own repo; import from there during development.
sys.path.insert(0, "/home/agents/workspace/pyterm/repo")
# frontend modules (io_object, prompt_bridge).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from io_object import IoObject, get_events            # noqa: E402
from pyterm import Terminal, KeyScanner, EditWindow   # noqa: E402
from pyterm import display_width                      # noqa: E402
from pyterm import GREY                               # noqa: E402
from pyterm.keys import Key                           # noqa: E402
import prompt_bridge as pb                            # noqa: E402
# Imported at startup (conventional init) so forked tool workers inherit it
# via os.fork() instead of paying a ~1s re-import on every single tool call.
import model_tools                                    # noqa: E402
# Session persistence (P3): the same state.db the hermes CLI uses.
from hermes_state import SessionDB                    # noqa: E402
from hermes_state_ids import new_session_id           # noqa: E402
from box_display import BoxPrinter, LineKind, hex_to_rgb  # noqa: E402
from box_display import kind_infos                        # noqa: E402
import tool_worker                                       # noqa: E402

# Maximum rows the composer band may grow to (it is anchored at its bottom).
EDIT_MAX_ROWS = 6


class Superhermes:
    """The application: owns layout, event loop and AI backend."""

    def __init__(self):
        # Register cursor-exit handler BEFORE creating the Terminal so that,
        # under atexit's LIFO order, it runs LAST — after pyterm's cleanup
        # (which homes the cursor via its scroll-region reset). It reads
        # self.output_win/self.height at call time, so they'll exist by then.
        atexit.register(self._leave_cursor_after_content)

        self.term = Terminal()
        self.height = self.term.height

        # Layout bands: output stream / composer band / status bar.
        self.output_win = self.term.window(1, self.height - 2)
        # Composer: multi-line band anchored just above the status bar.
        # Grows up to EDIT_MAX_ROWS rows; a floating "Input" header rule sits
        # directly above it (see print_composer_header). The editor's RETURN
        # inserts a newline natively — ALT-RETURN submits (intercepted in run()).
        self.editor = EditWindow(
            self.term, anchor_row=self.height - 1, max_height=EDIT_MAX_ROWS,
            grow="up")
        self._header_row = None          # last row the header rule was drawn on
        self.scanner = KeyScanner()

        self.exiting = False
        self.agent_streaming = False
        self.io_obj = None  # set in run() so on_submit can register the socket

        # ── AI backend setup ────────────────────────────────────────
        cfg = pb.load_frontend_config()
        model_cfg = cfg.get("model", {}) or {}
        self.model = model_cfg.get("default", "")
        self.base_url = (model_cfg.get("base_url") or "").rstrip("/")
        api_key = model_cfg.get("api_key") or ""
        key_env = model_cfg.get("key_env") or ""
        self.api_key = api_key or os.environ.get(key_env, "")

        # Box renderer for conversation output (hermes-style layout).
        self.box = BoxPrinter(self.output_win, agent_name=self._resolve_agent_name(cfg))

        # ── Session persistence (P3) ─────────────────────────────────────
        # Same state.db as the hermes CLI, same lifecycle conventions: a
        # fresh id per launch, previous-session context injected like
        # hermes' own first-call behaviour (0 head + 16 tail), rows appended
        # at turn boundaries (concept doc, option a). All best-effort: if
        # the DB is unavailable the TUI still works, just unpersisted.
        try:
            self.session_db = SessionDB()
        except Exception:
            self.session_db = None
        self.session_id = new_session_id() if self.session_db else "superhermes-session"
        if self.session_db:
            try:
                self.session_db.ensure_session(
                    self.session_id, source="superhermes", model=self.model)
                from agent.session_context_loader import get_previous_session_context
                self._prev_ctx_note = get_previous_session_context(
                    self.session_db, self.session_id)
            except Exception:
                self._prev_ctx_note = None
        else:
            self._prev_ctx_note = None

        ctx = pb.PromptContext(
            model=self.model,
            hermes_home=Path.home() / ".hermes",
            cwd=str(Path.cwd()),
            config=cfg,
            session_id=self.session_id,
            valid_tool_names={"memory"},
        )
        self.system_prompt = pb.SessionPromptBuilder(ctx).system_prompt
        # Tool schemas for the model API (hermes' exact interface, unchanged).
        self.tools = model_tools.get_tool_definitions()

        # Conversation history: user / assistant / tool messages only. The
        # system prompt is prepended at request time, never stored here.
        self.messages = list(self._prev_ctx_note or [])
        self._assistant_buffer = ""  # current response text (for history)
        self._tool_calls_buf = []   # current response tool-call fragments

        # Tool loop state: workers for the in-flight round of tool calls.
        self.tool_workers = {}       # fd_id -> {pid, tc, buffer, envelope}
        self.round_tool_calls = []   # this round's full tool_call list
        # Owner workers (P2): background processes live in the forked worker
        # that spawned them (its registry copy holds the live Popens). A
        # session_id -> fd_id map routes process_manage calls back to them.
        self.owner_workers = {}      # session_id -> owning worker's fd_id
        self._owner_cmd_seq = 0      # monotonic ids for routed owner commands
        self.tool_results = {}       # tool_call_id -> raw result JSON string
        self.pending_tool_round = False  # set inside get_events; forked in run()
        # Messages submitted while a turn is in flight: processed FIFO after the
        # turn fully completes (no tools pending), like the hermes CLI's queue.
        self.queued_messages = []    # submitted text waiting for an idle turn

        # AI socket state (one request at a time)
        self.ai_sock = None
        self.ai_phase = None          # "connecting" | "connected" | None
        self.ai_pending_request = None  # bytes to send when connected
        self.ai_buffer = b""          # accumulated raw body bytes (post-headers)
        self.ai_sse_line_buf = ""     # partial SSE line across recv boundaries
        self.ai_headers_parsed = False  # one-shot header-parse latch per request
        self._http_error = False       # set by _extract_body on a 4xx/5xx answer
        self.ai_is_chunked = False    # Transfer-Encoding: chunked?
        self.ai_content_length = None # Content-Length, or None

    # ── Rendering ────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_agent_name(cfg):
        """Display name for RESPONSE box headers.

        Mirrors hermes' get_agent_name(): config ``agent.name`` first, then the
        legacy top-level ``name``, else "Hermes".
        """
        agent_cfg = cfg.get("agent")
        if isinstance(agent_cfg, dict):
            name = agent_cfg.get("name")
            if isinstance(name, str) and name.strip():
                return name.strip()
        name = cfg.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return "Hermes"

    def draw_header(self):
        self.term.clear_screen()
        win = self.output_win
        win.activate()
        win.draw_colour = None
        win.clear_colour = None
        win.println("superhermes")
        win.draw_colour = GREY
        win.println(f"(model: {self.model})")

    def draw_status(self, text):
        self.term.put("", 1, self.height)
        self.term.clear_line()
        self.term.set_draw_colour(GREY)
        self.term.put(text.ljust(self.term.width), 1, self.height)
        self.term.reset_colours()

    # Composer-box header rule: derived from the INPUT kind in the shared
    # box palette (box_display.kind_infos), so it never drifts from the boxes.
    def print_composer_header(self, title="Input"):
        """Draw the input-box header rule floating just above the composer band.

        Mirrors hermes' box-header style: {symbol*5} {title} {symbol fill}, with
        the background continuing to end of line. It tracks the editor's current
        top row, so it rises and falls as the composer grows and shrinks. When it
        moves, its previous row is cleared so no stale rule is left behind.
        """
        info = kind_infos[LineKind.INPUT.value]
        layout = self.editor.layout()
        if not layout:
            return
        band_top = min(row for row, _t in layout)
        row = max(1, band_top - 1)   # float directly above the band
        band_rows = {r for r, _t in layout}

        # Erase a previously drawn header that is no longer here. Skip any row
        # the band now occupies: editor.render() has just placed text there and
        # it must not be wiped — when the band grows its top line moves INTO
        # the header's old row, so clearing blindly would erase user input.
        old_row = getattr(self, "_header_row", None)
        if old_row is not None and old_row != row and old_row not in band_rows:
            self.term.write_raw(f"\x1b[{old_row};1H\x1b[2K")

        width = self.term.width
        prefix = info.symbol * 5
        label_part = f" {title} "
        fill_count = max(width - display_width(prefix) - display_width(label_part), 0)
        line = prefix + label_part + info.symbol * fill_count

        fg = hex_to_rgb(info.text_colour)
        bg = hex_to_rgb(info.background_colour)
        # Position through the model-aware primitive (CUP also syncs pyterm's
        # cursor state; raw CUPs elsewhere would leave its wrap flag stale).
        self.term.reposition(row, 1)
        self.term.set_draw_colour(fg)
        self.term.set_clear_colour(bg)
        # Background to EOL, then full reset so following output is unaffected.
        self.term.write_raw(f"{line}\x1b[0K\x1b[0m")
        self._header_row = row

    def _render_composer(self):
        """Redraw the floating header rule and the composer band together.

        The editor renders FIRST so it can blank rows its (now smaller) band no
        longer uses and refresh its content cache; only then is the header rule
        drawn — above the band, on the freshly-cleared row — otherwise the
        editor's stale-row cleanup would erase a header it knows nothing about.

        Both writes move the hardware cursor via CUP, so after the header draw
        the visible cursor would sit at its end; we restore it to the composer's
        input point last. cursor_position() returns a CELL-based column (full-
        width glyphs count double) — that is what CUP expects for wide chars.
        """
        self._sync_output_region()
        self.editor.render()
        self.print_composer_header()
        # The header draw was the last thing to move the real cursor; bring it
        # back to the input point (reposition also keeps pyterm's cursor model
        # in sync, so output writes never see a stale wrap state).
        crow, ccol = self.editor.cursor_position()
        self.term.reposition(crow, ccol)

    def _composer_box_top(self):
        """Top row of the composer box (its floating header), or None if empty."""
        layout = self.editor.layout()
        if not layout:
            return None
        return max(1, min(row for row, _t in layout) - 1)

    def _sync_output_region(self):
        """Keep the output window's scroll region above the composer box.

        The floating header and band overlay rows that would otherwise belong
        to the output stream; if the stream scrolled through them it would both
        displace the header and smear its rule characters into streamed text.
        Shrinking the region to end just above the box's top row keeps them in
        separate, non-overlapping bands that grow/shrink together.

        Applied directly to the terminal (not just output_win.bottom) so there
        is never a stale wide region lingering between this call and the next
        window activate() — that gap is what let a stream scroll full-height.
        """
        top = self._composer_box_top()
        bottom = (top - 1) if top is not None else (self.height - 2)
        bottom = max(self.output_win.top, bottom)
        self.output_win.bottom = bottom
        # Apply immediately and idempotently (activate() does this too, but only
        # on the next write — we must not leave a wide region in the meantime).
        # set_scroll_region saves/restores the cursor itself.
        if (self.term.scroll_top != self.output_win.top or
                self.term.scroll_bottom != bottom):
            self.term.set_scroll_region(self.output_win.top, bottom)

    def print_user_message(self, text):
        # Render the submitted message as an INPUT box in the output area.
        self.box.print_text_box(LineKind.INPUT, text)

    def print_agent_message(self, text):
        """Print a complete agent message (non-streamed response)."""
        self.box.print_text_box(LineKind.RESPONSE, text)
        self._assistant_buffer = text  # non-streamed: save for history on finish

    # Streaming agent output: tokens stream into an open RESPONSE box.
    def _stream_agent_token(self, delta_text):
        """Stream a token into the active response box."""
        if not getattr(self, "_stream_started", False):
            # First token: open the response box (header rule + colours).
            self.box.stream_start(LineKind.RESPONSE)
            self._stream_started = True
        self._assistant_buffer += delta_text  # keep a copy for history
        self.box.stream_text_token(delta_text)

    def _finish_agent_stream(self):
        """End the streaming response, flushing any remaining wrapped text."""
        # Flush a trailing partial SSE line before finishing (the server does not
        # always terminate the last SSE event with a newline).
        if self.ai_sse_line_buf.strip():
            self._process_sse_lines(self.ai_sse_line_buf + "\n")
        if getattr(self, "_stream_started", False):
            # finish_stream() flushes held-back text and restores window colours.
            self.box.finish_stream()
        self._stream_started = False
        self.agent_streaming = False

        if self._tool_calls_buf:
            # Model wants to run tools. We must NOT fork here: this runs inside
            # get_events(), whose state was already cloned — registering fds on
            # self.io_obj now would be lost. Instead, flag it so run()'s AI_DONE
            # handler forks after get_events returns (when state is synced).
            self.draw_status("tooling...")
            self.pending_tool_round = True
        else:
            self._append_assistant_history()
            self.draw_status("ready")
            # NB: no queue flush here — this runs inside get_events, before
            # run()'s AI_DONE handler has closed the finished socket. Flushing
            # now would hand run() the WRONG socket to close (it would kill the
            # brand-new request just started instead of the one that finished).

    def _append_assistant_history(self):
        """Store this response's text so later turns have full context.

        Called on stream finish (both streamed and non-streamed). A response that
        produced no text (e.g. it was pure tool calls) adds nothing yet — its
        assistant+tool_calls message is appended in the tool loop instead.
        """
        text = self._assistant_buffer.strip()
        if text:
            self.messages.append({"role": "assistant", "content": text})
            self._persist_message("assistant", text)
        self._assistant_buffer = ""

    # ── Tool loop (forked workers over pipes) ─────────────────────────────

    def print_tool_call(self, name, args):
        """Render a tool invocation the model is about to run."""
        summary = f"{name} {json.dumps(args)}"
        self.box.print_text_box(LineKind.TOOL_CALL, summary)

    def print_tool_result(self, name, result):
        """Render a tool result box (truncated so large outputs stay readable)."""
        text = result if isinstance(result, str) else json.dumps(result)
        if len(text) > 1000:
            text = text[:1000] + " …[truncated]"
        self.box.print_text_box(LineKind.TOOL_RESULT, f"{name} →\n{text}")

    def print_process_notification(self, session_id, text):
        """Render a background-process event relayed by an owner worker."""
        if not text:
            return
        header = f"process {session_id}" if session_id else "process"
        self.box.print_text_box(LineKind.PROCESS, f"{header} →\n{text}")

    def _start_tool_round(self):
        """Fork a worker for each tool call in the just-finished response.

        Non-blocking: fork() and pipe() return immediately; results arrive later
        as events on each worker's pipe (read via io_object).

        P2 routing: a process_manage call whose session_id is held by a live
        owner worker is sent over that worker's command pipe instead of forking
        — only the owner's registry copy knows the background process.
        """
        self.round_tool_calls = list(self._tool_calls_buf)
        self._tool_calls_buf = []  # consumed for this round

        io_obj = self.io_obj
        for i, tc in enumerate(self.round_tool_calls):
            name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                args = {"__raw_arguments__": raw_args}  # defensive

            self.print_tool_call(name, args)

            if name == "process_manage" and args.get("session_id"):
                owner_fd = self.owner_workers.get(str(args["session_id"]))
                if owner_fd is not None and owner_fd in self.tool_workers:
                    self._route_to_owner(owner_fd, tc)
                    continue

            pid, read_fd, cmd_fd = tool_worker.spawn_tool_worker(
                name, args, session_id=self.session_id)
            fd_id = f"tw{i}"
            io_obj.fds[fd_id] = read_fd
            io_obj.read_jobs.append((fd_id, self._tool_worker_read_handler))
            self.tool_workers[fd_id] = {
                "pid": pid, "tc": tc, "buffer": b"", "envelope": None,
                "cmd_fd": cmd_fd,          # command pipe (owner commands only)
                "pending_cmds": {},        # seq id -> tc routed to an owner
            }

    def _route_to_owner(self, fd_id, tc):
        """Send one tool call over an owner worker's command pipe.

        The reply arrives later as a "response" NDJSON line matched by seq id
        (see _tool_worker_read_handler). If the write fails the owner already
        died: deliver a tool error for this call instead of losing it.
        """
        worker = self.tool_workers[fd_id]
        seq = self._owner_cmd_seq
        self._owner_cmd_seq += 1
        try:
            tool_worker.send_owner_command(
                worker["cmd_fd"], seq, tc["function"]["name"],
                json.loads(tc["function"]["arguments"])
                if tc["function"]["arguments"] else {})
        except OSError as exc:
            self._deliver_tool_result(tc, json.dumps(
                {"error": f"owner worker gone: {exc}"}))
            return
        worker["pending_cmds"][seq] = tc

    def _deliver_tool_result(self, tc, result):
        """Record one tool result, render it, finalize the round if complete."""
        self.tool_results[tc.get("id") or ""] = result
        self.print_tool_result(tc["function"]["name"], result)
        # Round is done when EVERY one of its calls has a recorded result —
        # forked and/or routed. A late routed reply after finalize (empty
        # round) must never re-trigger it, so an empty round returns False.
        if self.round_tool_calls and all(
            (t.get("id") or "") in self.tool_results for t in self.round_tool_calls):
            self._finalize_tool_round()

    def _tool_worker_read_handler(self, io_obj, fd_id, data):
        """io_object read handler: parse a worker's NDJSON lines.

        Three line types (see tool_worker protocol):
          result   - the initial call finished (envelope); may carry
                     owned_sessions -> this worker is now their owner.
          response - reply to a routed command; matched by seq id.
          sideband - background-process notification relayed by an owner.
        """
        worker = self.tool_workers.get(fd_id)
        if not worker:
            return None
        worker["buffer"] += data
        while b"\n" in worker["buffer"]:
            line, worker["buffer"] = worker["buffer"].split(b"\n", 1)
            if not line.strip():
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                # A tool that strays a non-NDJSON print onto our pipe: drop the
                # bad line and keep parsing — never clog the parser on it.
                continue
            if not isinstance(msg, dict) or msg.get("type") != "response":
                # One-shot workers emit exactly one result; owners may emit
                # result (once) + responses + sidebands. Keep only the result.
                if msg.get("type") == "result":
                    worker["envelope"] = msg
                    self._register_owner(worker, fd_id, msg)
                elif msg.get("type") == "sideband":
                    self.print_process_notification(
                        msg.get("session_id", ""), msg.get("text", ""))
                continue
            tc = worker["pending_cmds"].pop(msg.get("id"), None)
            if tc is None:
                continue  # unknown/late seq id
            result = msg.get("result") or json.dumps(
                {"error": msg.get("error", "no result from owner worker")})
            self._deliver_tool_result(tc, result)

    def _register_owner(self, worker, fd_id, envelope):
        """Promote a worker to owner of the sessions it just registered.

        Hermes' process registry is in-memory per process: background sessions
        spawned in a forked child exist ONLY in that child's copy (Popen
        handles + reader threads). Keep the worker alive as long as superhermes
        needs to route commands at it — we never close its command pipe until
        it exits, and session ids map back here for routing.
        """
        for sid in envelope.get("owned_sessions") or []:
            self.owner_workers[sid] = fd_id

    def _on_tool_worker_closed(self, io_obj, fd_id):
        """Worker pipe hit EOF: reap it, record its result, check round state."""
        worker = self.tool_workers.pop(fd_id, None)
        if not worker:
            return
        # Reap the exited child; close both pipe ends on our side.
        try:
            os.waitpid(worker["pid"], 0)
        except OSError:
            pass
        for close_fd in (io_obj.fds.pop(fd_id, None), worker.get("cmd_fd")):
            if close_fd is not None:
                try:
                    os.close(close_fd)
                except OSError:
                    pass

        # De-register the sessions this owner held (it can no longer serve).
        for sid in [s for s, f in self.owner_workers.items() if f == fd_id]:
            del self.owner_workers[sid]

        # A dead owner's still-pending routed calls get an error, not silence.
        tc = worker["tc"]
        for routed_tc in worker.get("pending_cmds", {}).values():
            self._deliver_tool_result(
                routed_tc, json.dumps({"error": "owner worker exited early"}))

        envelope = worker["envelope"]
        # Defensive: if the handler never saw a complete newline, try once more.
        if envelope is None and worker["buffer"].strip():
            try:
                parsed = json.loads(worker["buffer"].decode("utf-8").strip())
                if parsed.get("type") == "result":
                    envelope = parsed
            except json.JSONDecodeError:
                envelope = None
        if envelope is not None:
            self._register_owner(worker, fd_id, envelope)

        # The raw tool result JSON string (handle_function_call's return value).
        self._deliver_tool_result(
            tc, (envelope or {}).get("result", '{"error": "no result from worker"}'))

    def _kill_process_tree(self, root_pid):
        """Send SIGKILL to root_pid and EVERY descendant process.

        Walks /proc to find all descendants regardless of process group / session.
        This is required because hermes' terminal tool setsid()s the commands it
        runs — so killing only the worker (or its process group) would orphan the
        actual command. Pure stdlib (no subprocess), called only on /stop / exit.
        """
        children = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", "rb") as f:
                    stat = f.read().decode("ascii", errors="ignore")
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue  # process vanished or unreadable
            children.setdefault(ppid, []).append(int(entry))

        # BFS from root_pid to collect the whole subtree.
        pids = []
        queue = [root_pid]
        while queue:
            pid = queue.pop()
            pids.append(pid)
            queue.extend(children.get(pid, []))

        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass  # already gone

    def _cleanup_tool_workers(self, include_owners=False):
        """Terminate and reap in-flight tool workers (and their subprocesses).

        Used on exit so we never leave orphaned worker processes. With
        include_owners=True (exit path) owner workers die too — when superhermes
        goes, its background world goes with it. On /stop only one-shot workers
        are popped before this runs, so owners survive there.
        """
        for fd_id in list(self.tool_workers.keys()):
            worker = self.tool_workers.pop(fd_id)
            if not include_owners and any(
                    f == fd_id for f in self.owner_workers.values()):
                self.tool_workers[fd_id] = worker  # keep: it's an owner
                continue
            pid = worker["pid"]
            # Kill the worker's whole process subtree, not just its PID: a tool
            # (e.g. terminal) may have spawned commands that setid() away from us.
            self._kill_process_tree(pid)
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass  # already reaped by _on_tool_worker_closed
            cmd_fd = worker.get("cmd_fd")
            if cmd_fd is not None:
                try:
                    os.close(cmd_fd)
                except OSError:
                    pass

    def _finalize_tool_round(self):
        """Append the assistant tool_call msg + results to history; re-request."""
        # Assistant message carrying the tool calls (OpenAI format).
        assistant_msg = {
            "role": "assistant",
            "content": self._assistant_buffer.strip() or None,
            "tool_calls": [
                {"id": tc.get("id"), "type": "function",
                 "function": {"name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"]}}
                for tc in self.round_tool_calls
            ],
        }
        self.messages.append(assistant_msg)
        # Persist exactly what goes into history (P3): assistant row with its
        # tool_calls, then one tool row per call (same truncated content).
        self._persist_message(
            "assistant", assistant_msg["content"],
            tool_calls=assistant_msg["tool_calls"])
        for tc in self.round_tool_calls:
            tc_id = tc.get("id") or ""
            result = self.tool_results.get(tc_id, "")
            # Truncate huge results so they don't blow up the prompt.
            if len(result) > 8000:
                result = result[:8000] + "…[truncated]"
            self.messages.append(
                {"role": "tool", "tool_call_id": tc_id, "content": result})
            self._persist_message("tool", result, tool_call_id=tc_id)

        # Reset round state and continue the conversation (no new user message).
        self.round_tool_calls = []
        self.tool_results = {}
        self._assistant_buffer = ""
        self._continue_with_tool_results()

    def _continue_with_tool_results(self):
        """Re-request with existing history (tool results included), no new user msg."""
        url = urlparse(self.base_url)
        host = url.hostname or "localhost"
        port = url.port or 80
        path = (url.path.rstrip("/") if url.path else "") + "/v1/chat/completions"

        messages = [{"role": "system", "content": self.system_prompt}] + self.messages
        kwargs = pb.build_api_kwargs(
            "chat_completions", self.model, messages,
            tools=self.tools, base_url=self.base_url,
        )
        kwargs["stream"] = True
        body = json.dumps(kwargs).encode("utf-8")

        lines = [
            f"POST {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Content-Type: application/json",
            "Accept: text/event-stream, application/json",
            "Connection: close",
        ]
        if self.api_key:
            lines.append("Authorization: Bearer " + self.api_key)
        lines.append(f"Content-Length: {len(body)}")
        lines.append("")
        http_request = ("\r\n".join(lines).encode("utf-8") + b"\r\n" + body)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            sock.connect((host, port))
            self.ai_phase = "connected"
            sock.sendall(http_request)
        except BlockingIOError:
            self.ai_phase = "connecting"
            self.ai_pending_request = http_request

        self.ai_sock = sock
        self.ai_buffer = b""
        self.ai_sse_line_buf = ""
        self.ai_headers_parsed = False
        self._http_error = False
        self.ai_is_chunked = False
        self.ai_content_length = None
        self.agent_streaming = True
        self._stream_started = False
        self.draw_status("thinking...")
        self._register_ai_socket()

    def _stop_current(self):
        """Interrupt the in-flight request / tool round; return to a clean state.

        Runs from on_submit (outside get_events), so mutating self.io_obj here is
        safe — the same place AI_DONE and worker forks already happen.
        """
        io = self.io_obj
        # Detach + close the AI socket (if open).
        if io is not None and "ai" in io.fds:
            del io.fds["ai"]
            io.contexts.pop("ai", None)
            io.read_jobs = [r for r in io.read_jobs if r[0] != "ai"]
        if self.ai_sock:
            try:
                self.ai_sock.close()
            except OSError:
                pass
            self.ai_sock = None
        # Detach + kill only ONE-SHOT workers; leave owner workers and their
        # background children alone: /stop cancels this turn, not the user's
        # long-running processes (open question 3 — decided: never touch them).
        if io is not None and self.tool_workers:
            owner_fds = {f for f in self.owner_workers.values()}
            worker_fds = [f for f in self.tool_workers if f not in owner_fds]
            for fd_id in worker_fds:
                rfd = io.fds.pop(fd_id, None)
                if rfd is not None:
                    try:
                        os.close(rfd)
                    except OSError:
                        pass
                cmd_fd = self.tool_workers[fd_id].get("cmd_fd")
                if cmd_fd is not None:
                    try:
                        os.close(cmd_fd)
                    except OSError:
                        pass
            io.read_jobs = [r for r in io.read_jobs if r[0] not in worker_fds]
        self._cleanup_tool_workers()
        # Reset round / stream state.
        self.pending_tool_round = False
        self.agent_streaming = False
        self._stream_started = False
        self.round_tool_calls = []
        self.tool_results = {}
        self.draw_status("stopped")
        self._render_composer()
        # NOTE: deliberately do NOT flush queued messages here — the user
        # stopped on purpose; queued text waits for the next natural turn end.

    def print_error(self, text):
        self.box.print_text_box(LineKind.ERROR, text)

    # ── Session persistence (P3) ─────────────────────────────────────────

    def _persist_message(self, role, content=None, **kwargs):
        """Append one conversation row to state.db; never fatal to the TUI.

        Turn-boundary sqlite writes are the P3 design decision (concept doc,
        option a): local WAL writes are sub-millisecond and match hermes' own
        inline persistence style. A DB error must never kill the loop, so it
        is swallowed — the conversation continues unpersisted for that row.
        """
        if not self.session_db:
            return
        try:
            self.session_db.append_message(
                self.session_id, role, content=content, **kwargs)
        except Exception:
            pass

    def _start_new_session(self):
        """/new — hermes' /reset semantics: end this session's row, open a
        fresh one and re-seed its previous-session context (0+16)."""
        if self.session_db:
            try:
                sess = self.session_db.get_session(self.session_id)
                if sess and not sess.get("ended_at"):
                    self.session_db.end_session(self.session_id, "new_session")
            except Exception:
                pass
        try:
            fresh = new_session_id() if self.session_db else "superhermes-session"
            prev_ctx = []
            if self.session_db:
                self.session_db.ensure_session(
                    fresh, source="superhermes", model=self.model)
                from agent.session_context_loader import get_previous_session_context
                prev_ctx = list(get_previous_session_context(
                    self.session_db, fresh))
        except Exception:
            fresh, prev_ctx = "superhermes-session", []
        self.session_id = fresh
        self.messages = prev_ctx
        self.box.print_text_box(LineKind.INPUT, "/new — conversation reset")

    # ── AI backend ───────────────────────────────────────────────────────

    def start_ai_request(self, user_text):
        """Create non-blocking socket to AI server, queue request."""
        url = urlparse(self.base_url)
        host = url.hostname or "localhost"
        port = url.port or 80
        path = (url.path.rstrip("/") if url.path else "") + "/v1/chat/completions"

        # This turn's user message joins the history once; tool-loop re-requests
        # (P1 step 5) reuse self.messages without appending again.
        self.messages.append({"role": "user", "content": user_text})
        self._assistant_buffer = ""  # accumulate this response for history
        self._tool_calls_buf = []   # accumulate streamed tool-call fragments
        messages = [{"role": "system", "content": self.system_prompt}] + self.messages
        kwargs = pb.build_api_kwargs(
            "chat_completions", self.model, messages,
            tools=self.tools, base_url=self.base_url,
        )
        # Frontend requirement: we render streamed tokens (print_wrapped), so
        # always request SSE. The upstream transport doesn't take stream as a
        # param, so set it on the wire payload directly.
        kwargs["stream"] = True
        body = json.dumps(kwargs).encode("utf-8")

        lines = [
            f"POST {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Content-Type: application/json",
            "Accept: text/event-stream, application/json",
            "Connection: close",
        ]
        if self.api_key:
            auth_val = "Bearer " + self.api_key
            lines.append("Authorization: " + auth_val)
        lines.append(f"Content-Length: {len(body)}")
        lines.append("")
        http_request = ("\r\n".join(lines).encode("utf-8") + b"\r\n" + body)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)

        try:
            sock.connect((host, port))
            # Connect completed immediately (rare for localhost)
            self.ai_phase = "connected"
            sock.sendall(http_request)
        except BlockingIOError:
            # Non-blocking connect in progress — io_object will detect completion
            self.ai_phase = "connecting"
            self.ai_pending_request = http_request

        self.ai_sock = sock
        self.ai_buffer = b""
        self.ai_sse_line_buf = ""
        self.ai_headers_parsed = False
        self._http_error = False
        self.ai_is_chunked = False
        self.ai_content_length = None
        self.agent_streaming = True
        self._stream_started = False
        self.draw_status("thinking...")

    def _ai_read_handler(self, io_obj, fd_id, data):
        """Called by get_events() when AI socket is ready (connect or data)."""
        events = []

        # Handle connect completion: data=None means the socket just became writable/connected
        if data is None and self.ai_phase == "connecting":
            # io_object already checked SO_ERROR; we get here only on success
            self.ai_phase = "connected"
            # Sync phase to io_obj so it watches for READABILITY next time, not writability
            io_obj.contexts["ai"]["phase"] = "connected"
            if self.ai_pending_request:
                try:
                    self.ai_sock.sendall(self.ai_pending_request)
                    self.ai_pending_request = None
                except (BlockingIOError, OSError) as e:
                    events.append(("AI_ERROR", "ai", f"send failed: {e}"))
            return events

        # No data (empty recv) = connection closed by server (Connection: close).
        # Flush any trailing partial SSE line, then finish.
        if not data:
            if self.agent_streaming:
                self._finish_agent_stream()
                events.append(("AI_DONE", "ai", None))
            return events

        # Process incoming bytes: HTTP headers + SSE stream or JSON body
        self.ai_buffer += data
        body_bytes = self._extract_body()
        if not body_bytes:
            if self._http_error:
                # Server answered an error status: go through the normal
                # AI_DONE cleanup (run() closes the socket, resets state).
                events.append(("AI_DONE", "ai", None))
            return events  # else: still waiting for more data

        # Detect response format: SSE stream ("data:" lines) vs single JSON object
        if body_bytes.lstrip().startswith(b"data:") or b"\ndata:" in body_bytes:
            # SSE streaming mode: parse "data:" event lines
            sse_text = body_bytes.decode("utf-8", errors="replace")
            self.ai_sse_line_buf += sse_text
            self._process_sse_lines(self.ai_sse_line_buf)
            if "[DONE]" in sse_text:
                self._finish_agent_stream()
                events.append(("AI_DONE", "ai", None))
        else:
            # Non-streamed JSON response: parse complete answer directly
            try:
                parsed = json.loads(body_bytes.decode("utf-8", errors="replace"))
                content_parts = []
                for choice in parsed.get("choices", []):
                    msg = choice.get("delta") or choice.get("message") or {}
                    if msg.get("content"):
                        content_parts.append(msg["content"])
                answer_text = "".join(content_parts).strip()
                if answer_text:
                    self.print_agent_message(answer_text)
                else:
                    self.print_error("Empty response from server")
            except json.JSONDecodeError as e:
                self.print_error(f"Failed to parse response: {str(e)[:50]}")
            # Mark as done regardless
            if self.agent_streaming:
                self._finish_agent_stream()
                events.append(("AI_DONE", "ai", None))

        return events

    def _process_sse_lines(self, line_buf):
        """Consume complete (newline-terminated) SSE lines from the buffer.

        Leaves any trailing partial line in self.ai_sse_line_buf for the next
        round or for flushing on EOF.
        """
        # Only process up to the last newline; anything after it is a partial
        # line that may still grow on the next recv.
        last_nl = line_buf.rfind("\n")
        if last_nl < 0:
            return  # No complete line yet; buffer holds the partial

        complete, partial = line_buf[: last_nl + 1], line_buf[last_nl + 1 :]
        for raw_line in complete.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices", []):
                d = choice.get("delta") or {}
                if d.get("content"):
                    self._stream_agent_token(d["content"])
                # Tool calls stream as fragments keyed by index; merge them here.
                for tc in d.get("tool_calls") or []:
                    self._merge_tool_call_delta(tc)

        # Store only the partial remainder back in the buffer (method-level).
        self.ai_sse_line_buf = partial

    def _merge_tool_call_delta(self, tc):
        """Merge one streamed tool_call fragment by its index.

        OpenAI streams tool calls incrementally: id and function.name usually
        appear once (first sighting), while function.arguments is built up
        across several chunks. We accumulate both so the full call can be
        reconstructed when the response finishes.
        """
        idx = tc.get("index", 0)
        buf = self._tool_calls_buf
        # Grow the buffer so there is a slot at index idx.
        while len(buf) <= idx:
            buf.append({"id": None, "type": "function",
                        "function": {"name": "", "arguments": ""}})
        entry = buf[idx]
        if tc.get("id"):
            entry["id"] = tc["id"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            entry["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            entry["function"]["arguments"] += fn["arguments"]

    def _find_header_end(self):
        """Index just past the header/body separator, or None if incomplete."""
        # Try \r\n\r\n first, then \n\n as fallback
        idx = self.ai_buffer.find(b"\r\n\r\n")
        if idx >= 0:
            return idx + 4
        idx = self.ai_buffer.find(b"\n\n")
        if idx >= 0:
            return idx + 2
        return None

    def _extract_body(self):
        """Incrementally parse the HTTP response body from the byte stream.

        Headers are parsed exactly once; afterwards every call decodes more of
        the body from self.ai_buffer (chunked or Content-Length framing) and
        returns the newly available bytes (or b"" while more data is needed).
        Scanning for the header separator on every call would misparse SSE
        payloads, which contain their own blank-line sequences.
        """
        if not self.ai_headers_parsed:
            header_end = self._find_header_end()
            if header_end is None:
                return b""  # Headers not complete yet
            raw_headers = self.ai_buffer[:header_end].decode("utf-8", errors="replace")
            self.ai_headers_parsed = True
            self.ai_buffer = self.ai_buffer[header_end:]  # body-only from now on

            # Check status code for errors
            status_line = raw_headers.split("\r\n")[0] if raw_headers else ""
            if any(code in status_line for code in ["400", "401", "403", "404", "429", "500"]):
                # Signal the caller to emit AI_DONE so run() performs the
                # standard cleanup (detach + close socket, reset state).
                # Closing here directly would strand the "ai" entry in the
                # io object and leave agent_streaming stuck.
                self._http_error = True
                self.print_error(f"Server error: {status_line}")
                self._finish_agent_stream()
                return b""

            self.ai_is_chunked = "chunked" in raw_headers.lower()
            self.ai_content_length = None
            for line in raw_headers.splitlines():
                if line.lower().startswith("content-length:"):
                    try:
                        self.ai_content_length = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass

        # From here on ai_buffer holds only body bytes.
        if self.ai_is_chunked:
            # Decode as many complete chunks as are available.
            body_data = self.ai_buffer
            decoded = b""
            while True:
                header_end_idx = body_data.find(b"\r\n")
                if header_end_idx < 0:
                    break  # Incomplete chunk size line
                size_token = body_data[:header_end_idx].split(b";")[0]
                try:
                    size = int(size_token, 16)
                except ValueError:
                    break  # Garbage — leave for error handling upstream
                payload_end = header_end_idx + 2 + size
                if len(body_data) < payload_end + 2:
                    break  # Incomplete chunk payload
                decoded += body_data[header_end_idx + 2 : payload_end]
                body_data = body_data[payload_end + 2:]
                if size == 0:
                    break  # Terminal chunk
            self.ai_buffer = body_data  # Keep any remaining bytes
            return decoded

        # Regular (Content-Length) or connection-close framing.
        if self.ai_content_length is not None:
            if len(self.ai_buffer) < self.ai_content_length:
                return b""  # Incomplete — wait for the rest
            body = self.ai_buffer[:self.ai_content_length]
            self.ai_buffer = self.ai_buffer[self.ai_content_length:]
            return body
        # No length advertised: hand over what we have (final bytes come with
        # connection close; the handler finishes on CLOSED).
        body = self.ai_buffer
        self.ai_buffer = b""
        return body

    # ── Input handling ───────────────────────────────────────────────────

    def _try_submit(self):
        """ALT-RETURN: send the composed text (or run a command).

        Returns True if the composer was consumed (so a re-render is needed).
        An empty/whitespace-only composer is left untouched.
        """
        text = self.editor.get_text().strip()
        if not text:
            return False
        self.on_submit(text)
        # A sent message leaves the composer — clear the band.
        self.editor.set_text("")
        return True

    def on_submit(self, text):
        if text == "/quit":
            self.exiting = True
            return
        # /stop: interrupt an in-flight request / tool round (stays running).
        if text == "/stop":
            self._stop_current()
            return
        # /new: reset the conversation to a fresh session (hermes /reset).
        if text == "/new":
            self._start_new_session()
            return
        # A turn is in flight: queue instead of dropping — the text would be
        # silently lost otherwise (and its User box + DB row would lie).
        if self.agent_streaming or self.pending_tool_round:
            self.queued_messages.append(text)
            n = len(self.queued_messages)
            self.draw_status(f"queued ({n} waiting)")
            return
        self.print_user_message(text)
        self._persist_message("user", text)
        if not self.agent_streaming:
            self.start_ai_request(text)
            self._register_ai_socket()

    def _flush_queued_message(self):
        """After a turn completes idle, send the next queued message (if any).

        Only natural turn end (run()'s AI_DONE branch without a tool round)
        flushes the queue: deliberate commands (/stop, /new) should not
        immediately re-trigger or redirect work the user asked to hold.
        Runs outside get_events, so starting a new request is safe there.
        """
        if not self.queued_messages or self.agent_streaming:
            return
        text = self.queued_messages.pop(0)
        self.print_user_message(text)
        self._persist_message("user", text)
        self.start_ai_request(text)
        self._register_ai_socket()

    def _register_ai_socket(self):
        """Register the AI socket with the io object for event handling."""
        if not self.ai_sock or self.io_obj is None:
            return
        io = self.io_obj
        io.fds["ai"] = self.ai_sock.fileno()
        io.contexts["ai"] = {"sock": self.ai_sock, "phase": self.ai_phase}
        io.read_jobs.append(("ai", self._ai_read_handler))

    # ── Main loop ────────────────────────────────────────────────────────

    def run(self):
        self.term.restore_cursor = False

        self.draw_header()
        self.term.enter()          # raw keyboard input mode
        if self._prev_ctx_note:
            # Hermes-style continuity: this launch seeded context from the
            # previous session (0 head + 16 tail) — say so, once.
            self.box.print_text_box(
                LineKind.PROCESS,
                f"continuing from previous session "
                f"({len(self._prev_ctx_note)} messages carried over)")
        self.draw_status("ready")
        self._render_composer()
        self.editor.focus()

        io_obj = IoObject()
        self.io_obj = io_obj  # expose to on_submit for socket registration
        try:
            while not self.exiting:
                io_obj, events = get_events(io_obj, timeout=0.1)
                if io_obj is None:
                    break
                # Sync the live io_obj so socket registration mutates the object
                # that will be cloned by the next get_events() call. The inner
                # context dicts are shared by reference across clones, so phase
                # updates in _ai_read_handler persist between iterations.
                self.io_obj = io_obj

                changed = False
                for event_type, fd_id, data in events:
                    if event_type == "KEY":
                        for key in self.scanner.feed(data):
                            if key == Key.CTRL_C:
                                self.exiting = True
                                break
                            if isinstance(key, tuple):
                                # (Key.NEW_WINDOW_SIZE, width, height) report.
                                if key[0] == Key.NEW_WINDOW_SIZE:
                                    self.term.resize()
                                    self.height = self.term.height
                                    self.editor.resize()
                                    changed = True
                                continue
                            # NB: handle_key must ALWAYS be called per key —
                            # never guard it behind `changed or ...` (the
                            # short-circuit drops every subsequent key).
                            if key == Key.ALT_RETURN:
                                if self._try_submit():
                                    changed = True  # composer text was cleared
                            else:
                                c = self.editor.handle_key(key)
                                changed = changed or c

                    elif event_type == "AI_DONE":
                        # Response complete: detach the socket from io_object
                        # so it stops being watched, and close it (idempotent).
                        try:
                            if "ai" in io_obj.fds:
                                del io_obj.fds["ai"]
                            if "ai" in io_obj.contexts:
                                del io_obj.contexts["ai"]
                            io_obj.read_jobs = [r for r in io_obj.read_jobs if r[0] != "ai"]
                        except (AttributeError, KeyError):
                            pass
                        if self.ai_sock:
                            try:
                                self.ai_sock.close()
                            except OSError:
                                pass
                            self.ai_sock = None
                        # The stream ended at its own last glyph; move the
                        # hardware cursor back to the composer now.
                        self._render_composer()

                        # Fork tool workers here (NOT inside get_events, where
                        # registering their fds on self.io_obj would be lost to
                        # the clone). State is synced now, so this works.
                        if self.pending_tool_round:
                            self.pending_tool_round = False
                            self._start_tool_round()
                        else:
                            # Turn fully idle (no tools pending): continue with
                            # the next queued message, if any. Runs here — after
                            # the finished socket is closed above — never inside
                            # get_events, or run() would close the new socket.
                            self._flush_queued_message()

                    elif event_type == "CLOSED" and fd_id in self.tool_workers:
                        # A tool worker's pipe hit EOF (it exited); finalize it.
                        self._on_tool_worker_closed(io_obj, fd_id)

                if changed:
                    self._render_composer()
        except KeyboardInterrupt:
            pass
        finally:
            # End this session's row in state.db (hermes' "cli_close"
            # convention; a /new-reset already-ended session is untouched).
            if self.session_db:
                try:
                    self.session_db.end_session(self.session_id, "cli_close")
                except Exception:
                    pass
            # Never leave in-flight tool workers orphaned when we exit.
            self._cleanup_tool_workers(include_owners=True)
            if self.ai_sock:
                try:
                    self.ai_sock.close()
                except OSError:
                    pass
            self.editor.blur()
            self.term.exit()

    def _leave_cursor_after_content(self):
        """atexit (runs last): clear composer/status rows; place cursor after content."""
        if not getattr(self, "output_win", None):
            return
        # The composer band may occupy several rows; clear exactly the ones it
        # currently uses, plus the floating header just above it (never more —
        # those would belong to the output stream).
        editor_rows = {row for row, _t in self.editor.layout()}
        rows_to_clear = set(editor_rows) | {self.height}
        if editor_rows:
            rows_to_clear.add(max(1, min(editor_rows) - 1))   # header rule
        for row in sorted(rows_to_clear):
            self.term.write_raw(f"\x1b[{row};1H\x1b[2K")
        row = self.output_win.row
        if row >= self.height:
            row = self.height - 1
        self.term.reposition(row, 1)


def main():
    Superhermes().run()


if __name__ == "__main__":
    main()
