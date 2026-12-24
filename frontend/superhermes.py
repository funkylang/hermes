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
import datetime
import json
import os
import signal
import socket
import sys
import time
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
import director_hook                                     # noqa: E402  (Director spawn primitive)
# Tagged memory system (Sisyphus test agent only).
os.environ["HERMES_USE_TAGGED_MEMORY"] = "1"
from new_memory_tool import NewMemoryTool, MemoryConfig   # noqa: E402

# Maximum rows the composer band may grow to (it is anchored at its bottom).
EDIT_MAX_ROWS = 6

# Stall watchdog: seconds of socket silence (no connect, headers, or body
# bytes) while a request is in flight before ONE diagnostic is rendered.
# Generous on purpose — long prefills are legitimate silence under round-
# robin serving; this catches HANGS, not slow work. Server-side prefill/
# queue status events (proposal: llama.cpp improve/prefill-queue-status-api-
# proposal.txt) will replace the guesswork with real state when they land.
AI_STALL_SECONDS = 60

# Commands this frontend handles. Unknown "/..." submits are guarded below —
# they must never fall through to the model as prose (mirrors the CLI's
# unknown-command behaviour: say nothing was sent, suggest a near-miss).
SUPPORTED_COMMANDS = ("/quit", "/stop", "/new", "/reset", "/afk", "/back",
                      "/help", "/pi")


def looks_like_slash_command(text):
    """Mirror of cli.py's _looks_like_slash_command (importing the REPL
    module would drag prompt_toolkit in): ``/help`` yes, ``/Users/x/f.md``
    no — a command's first word has no further ``/``."""
    if not text or not text.startswith("/"):
        return False
    return "/" not in text.split()[0][1:]


def unknown_command_text(typed):
    """(lead, pointer) lines for an unhandled slash token, CLI-style:
    "Unknown command X — nothing was sent." plus a fuzzy did-you-mean and
    the /help pointer (difflib cutoff 0.6, like cli_unknown_command.py)."""
    import difflib
    base = typed.split()[0] if typed.split() else typed
    close = difflib.get_close_matches(base, list(SUPPORTED_COMMANDS), n=1, cutoff=0.6)
    hint = f" Did you mean {close[0]}?" if close else ""
    return (f"Unknown command {base} — nothing was sent.{hint}\n"
            "Type /help for the full list.")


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
        # Per-agent prompt-cache wire identity (config model.prompt_cache_key,
        # a stored UUID — same contract the fork's CLI sends; see
        # concepts/prompt-cache-key.txt). Sent VERBATIM on every main request
        # when present; absent/empty/non-string -> no key sent. Session end
        # (/quit, Ctrl-C, /new) deletes the server-side cache for this key.
        _pck = model_cfg.get("prompt_cache_key")
        _pck_val = _pck.strip() if isinstance(_pck, str) else ""
        self.prompt_cache_key = _pck_val
        # Did any request this session carry the key? (delete only when yes)
        self._cache_key_used = False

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
            include_memory=False,  # We'll add our tagged memory blocks manually
        )
        
        # Get the base system prompt without core memory blocks. The builder is
        # kept: its adapter carries the prompt-manifest observability state
        # that /pi reads (components recorded at build time).
        self._prompt_builder = pb.SessionPromptBuilder(ctx)
        base_prompt = self._prompt_builder.system_prompt
        
        # ── Tagged memory system (Sisyphus only) ──────────────────────
        # Create the new memory tool instance and add its tagged blocks to prompt.
        memory_config = MemoryConfig(
            base_dir=os.path.expanduser("~/.hermes/memories"),
            file_limits={
                "MEMORY.md": 8000,
                "USER.md": 4000,
                "RULES.md": 6000,
                "HISTORY.md": 1000000,
            },
            history_injection_bytes=8192,
            entry_soft_limit=512,
            entry_hard_limit=1024,
        )
        self.memory_tool = NewMemoryTool(config=memory_config)
        
        # Build the final system prompt with tagged memory blocks.
        memory_blocks = self.memory_tool.generate_prompt_blocks()
        if memory_blocks:
            memory_section_parts = []
            for block_text, label in memory_blocks:
                memory_section_parts.append(f"{block_text}\n\n(Source: {label})")
            memory_section = "\n\n".join(memory_section_parts)
            self.system_prompt = base_prompt + "\n\n" + memory_section
        else:
            self.system_prompt = base_prompt
        
        # Tool schemas for the model API (hermes' exact interface, unchanged).
        self.tools = model_tools.get_tool_definitions()
        
        # Replace the memory tool schema with our new tagged version.
        self.tools = [
            self.memory_tool.get_tool_schema() if t["function"]["name"] == "memory" else t
            for t in self.tools
        ]

        # Conversation history: user / assistant / tool messages only. The
        # system prompt is prepended at request time, never stored here.
        self.messages = list(self._prev_ctx_note or [])
        self._assistant_buffer = ""  # current response text (for history)
        self._tool_calls_buf = []   # current response tool-call fragments
        # Reasoning stream (thinking tokens, delta.reasoning_content): rendered
        # into a REASONING box while it arrives, accumulated per generation for
        # the Director payload. Box lifecycle mirrors _assistant_buffer/_stream_started.
        self._reasoning_buffer = ""
        self._reasoning_stream_started = False
        # Conversation-message count of the last captured request (set in
        # record_prompt_capture). /pi compares it against len(self.messages)
        # to tell an already-sent last entry from a genuinely unsent tail.
        self._captured_msg_count = 0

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
        self.queued_messages = []    # (text, from_director) pairs awaiting an idle turn

        # AI socket state (one request at a time)
        self.ai_sock = None
        self.ai_phase = None          # "connecting" | "connected" | None
        self.ai_pending_request = None  # bytes to send when connected
        self.ai_send_offset = 0         # how much of it already reached the kernel
        # Set by the connect-completion handler once SO_ERROR proves the socket
        # is up; gates the run() send-resume nudge (sending before connect
        # completes would raise ENOTCONN and abort a healthy request).
        self._ai_connect_done = False
        self.ai_buffer = b""          # accumulated raw body bytes (post-headers)
        self.ai_sse_line_buf = ""     # partial SSE line across recv boundaries
        self.ai_headers_parsed = False  # one-shot header-parse latch per request
        self._http_error = False       # set by _extract_body on a 4xx/5xx answer
        self.ai_is_chunked = False    # Transfer-Encoding: chunked?
        self.ai_content_length = None # Content-Length, or None
        # ── Stall watchdog ────────────────────────────────────────────
        # A request in flight must keep producing SOME signal (connect,
        # headers, or body bytes). Silence beyond AI_STALL_SECONDS while
        # agent_streaming renders ONE diagnostic with the socket state —
        # turning a silent "thinking..." hang into readable evidence
        # (2026-12-22 stall incident: tool result rendered, then nothing;
        # artifacts alone could not say which side dropped the ball).
        self._ai_last_signal = None   # time of last socket signal this request
        self._ai_stall_reported = False  # one diagnostic per stalled request

        # ── Director hook (spawned per generation completion) ──────────
        # director-v1 path comes from config input_hook.script (same file
        # the CLI uses). Spawn is DEFERRED: _finish_agent_stream runs inside
        # get_events() where fd registration would be lost, so it only flags;
        # run()'s AI_DONE handler does the actual fork once state is synced.
        ih_cfg = cfg.get("input_hook") if isinstance(cfg, dict) else None
        self.director_script = (
            os.path.expanduser(str(ih_cfg.get("script", "")))
            if isinstance(ih_cfg, dict) and ih_cfg.get("script") else ""
        )
        self.pending_director_hook = None  # payload set in _finish_agent_stream
        # One record per spawn, keyed by hook id; each spawn owns TWO fds
        # (stdout = auto-reply channel, stderr = diagnostics channel), both
        # registered under role-tagged fd_ids in director_fd_roles.
        self.director_hooks = {}           # hook_id -> {pid, out, err, *_done}
        self.director_fd_roles = {}        # fd_id -> (hook_id, "out"|"err")
        self._director_seq = 0             # monotonic hook-id counter

        # ── Presence (annotation-3 rulings, 2026-12-22) ─────────────────
        # Default posture is PRESENT; absence is the explicit exception
        # (/afk). ANY other text — or /back — announces presence. The flip
        # happens at INPUT INTERCEPTION time (on_submit), by CALLING The
        # Director (five-slot argv dispatch; it never writes state files
        # itself). WRITE-ONLY interface: no query command exists, so this
        # client tracks the mode it last set; reads for display are plain
        # reads of the shared state file (allowed — reads are not writes).
        self.presence_mode = "present"
        self._presence_since = None       # datetime when AFK was announced
        self._presence_diag_shown = False # one diagnostic per failure streak
        self._status_phase = "ready"      # phase text shown before presence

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

    # ── Presence / AFK (annotation-3 rulings, 2026-12-22) ────────────────
    # Michael: "/afk" announces absence; ANY other text — or "/back" —
    # announces presence. The flip happens at INPUT INTERCEPTION time
    # (on_submit), by CALLING The Director — the frontend never writes
    # Director state files itself. WRITE-ONLY interface: no query exists,
    # so the client tracks the mode it last set (reads for display are
    # plain reads of the shared state file — allowed, not writes).

    def _presence_state_path(self):
        """Canonical shared presence file (read-only; the Director owns it)."""
        return "/home/agents/workspace/director/state/shared/presence.txt"

    def read_presence_file(self):
        """Plain read of the shared state file (R3: reads are not writes).

        The Director writes "present" or "afk <ISO-timestamp>"; we take the
        first word. Returns "present"/"afk"/None (unavailable -> caller falls
        back to its tracked mode; the Director's read side fails safe to
        present anyway).
        """
        try:
            with open(self._presence_state_path(), encoding="utf-8") as f:
                raw = f.read().strip()
            first = raw.split()[0].lower() if raw else ""
            return first if first in ("present", "afk") else None
        except (OSError, IndexError):
            return None

    def announce_presence(self, mode):
        """Set presence via The Director's command dispatch. Fail-open.

        argv shape (waterproofing): [script, mode, "", "", ""] — five slots,
        unused hook slots empty. Exit 0 = announced; 2 = usage error; 3 =
        write failed; -1 = spawn/reap failure. On any failure: ONE diagnostic
        (per failure streak — reset on the next success) and CONTINUE; the
        user's text still reaches the agent, only the presence fact lags.
        """
        exit_code, out_text = director_hook.run_presence_command(
            self.director_script, mode)
        if exit_code == 0:
            self.presence_mode = mode
            self._presence_since = (
                datetime.datetime.now() if mode == "afk" else None)
            self._presence_diag_shown = False
            self.draw_status(self.status_text())
            return True
        # No Director configured -> no presence fact to set; stay silent
        # (the tracked default "present" stands, per the fail-safe posture).
        if not self.director_script:
            return False
        # Failure discipline: report once, move on — never retry-storm,
        # never block input on it (matches the fail-open philosophy).
        if not self._presence_diag_shown:
            self._presence_diag_shown = True
            detail = out_text or f"exit {exit_code}"
            self.box.print_text_box(
                LineKind.DIAGNOSTICS,
                f"Director presence write failed ({mode}): {detail}\n"
                "Continuing — only the presence fact lags.")
        return False

    def status_text(self):
        """Status line = phase text + user-presence segment (R6 display).

        Presence source: the file just set/last set. The write-only interface
        has no query, so the client tracks its last-set mode; the file read is
        a plain read for display (falls back to the tracked mode when the file
        is unavailable — the Director fails safe to present on unreadable
        state). AFK carries a since-when timestamp.
        """
        seg = "present"
        if self.presence_mode == "afk":
            seg = "AFK"
            if self._presence_since:
                seg += f" since {self._presence_since:%H:%M}"
        return f"{self._status_phase}  |  user: {seg}"

    def draw_status_with_presence(self, phase_text):
        """Record the phase text and redraw the status line with presence."""
        self._status_phase = phase_text
        self.draw_status(self.status_text())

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
    def _stream_reasoning_token(self, delta_text):
        """Stream a thinking token into the open REASONING box.

        The reasoning stream arrives BEFORE the answer (delta.reasoning_content),
        so it owns the streaming slot first; the first content token then closes
        this box and opens the RESPONSE box (BoxPrinter allows one open stream
        at a time — the two boxes are sequential, never interleaved). Reasoning
        that arrives after content has started is still accumulated for the
        Director payload, just not re-opened into a second box mid-answer.
        """
        self._reasoning_buffer += delta_text  # keep a copy for the Director
        if getattr(self, "_stream_started", False):
            return  # answer already streaming — don't fight it for the slot
        if not getattr(self, "_reasoning_stream_started", False):
            self.box.stream_start(LineKind.REASONING)
            self._reasoning_stream_started = True
        self.box.stream_text_token(delta_text)

    def _stream_agent_token(self, delta_text):
        """Stream a token into the active response box."""
        if not getattr(self, "_stream_started", False):
            # First content token: close a still-open reasoning box so the two
            # stream sequentially (one open stream at a time in BoxPrinter).
            if getattr(self, "_reasoning_stream_started", False):
                self.box.finish_stream()
                self._reasoning_stream_started = False
            # Open the response box (header rule + colours).
            self.box.stream_start(LineKind.RESPONSE)
            self._stream_started = True
        self._assistant_buffer += delta_text  # keep a copy for history
        self.box.stream_text_token(delta_text)

    def _finish_agent_stream(self):
        """End the streaming response, flushing any remaining wrapped text."""
        # Snapshot this generation's payload for the Director hook BEFORE the
        # buffer is cleared below (history append) or consumed by the tool loop.
        # Runs inside get_events(), so we only capture + flag here; the actual
        # fork happens in run()'s AI_DONE handler once state is synced.
        self._capture_director_payload()

        # Flush a trailing partial SSE line before finishing (the server does not
        # always terminate the last SSE event with a newline).
        if self.ai_sse_line_buf.strip():
            self._process_sse_lines(self.ai_sse_line_buf + "\n")
        if getattr(self, "_reasoning_stream_started", False):
            # A reasoning-only generation (e.g. finish_reason=tool_calls with no
            # answer text) still owes its box a proper close.
            self.box.finish_stream()
            self._reasoning_stream_started = False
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
            self.draw_status_with_presence("tooling...")
            self.pending_tool_round = True
        else:
            self._append_assistant_history()
            self.draw_status_with_presence("ready")
            # NB: no queue flush here — this runs inside get_events, before
            # run()'s AI_DONE handler has closed the finished socket. Flushing
            # now would hand run() the WRONG socket to close (it would kill the
            # brand-new request just started instead of the one that finished).

    def _capture_director_payload(self):
        """Snapshot the just-finished generation for the Director hook.

        Builds director-v1's 3-argument contract: reasoning, content, and a
        key=value metadata_block (session_id + total_messages + finish_reason;
        context_used is not tracked by superhermes yet, so the Director's
        threshold rules stay inert until that lands — it degrades gracefully).
        Sets self.pending_director_hook; run()'s AI_DONE handler does the fork.
        """
        if not self.director_script:
            return  # no Director configured — nothing to do
        content = self._assistant_buffer          # response text this generation
        # This generation's thinking stream (delta.reasoning_content tokens,
        # accumulated in _stream_reasoning_token; getattr keeps stubs safe).
        reasoning = getattr(self, "_reasoning_buffer", "") or ""
        finish_reason = "tool_calls" if self._tool_calls_buf else "stop"
        meta = {
            "session_id": self.session_id,
            "total_messages": str(len(self.messages)),
            "finish_reason": finish_reason,
        }
        metadata_block = "\n".join(f"{k}={v}" for k, v in meta.items())
        self.pending_director_hook = {
            "reasoning": reasoning,
            "content": content,
            "metadata_block": metadata_block,
        }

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
        
        Memory calls are handled directly through our new tagged memory system,
        not forked to workers (Sisyphus test agent only).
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

            # Memory tool: handle directly via our tagged system (Sisyphus only)
            if name == "memory":
                result = self.memory_tool.handle_call(args)
                self._deliver_tool_result(tc, result)
                continue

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

    # ── Director hook (spawned per generation completion) ───────────────

    def _maybe_spawn_director(self):
        """Fork the Director script for the just-finished generation.

        Called from run()'s AI_DONE handler — AFTER get_events() returned and
        state is synced, so registering fds on self.io_obj here is safe (the
        same reason tool workers defer their fork to this point). Non-blocking:
        spawn_director_script returns immediately; output arrives later as READ
        events on the registered fd, drained by _director_read_handler.

        Fail-open: any spawn error is swallowed — a broken Director must never
        wedge the TUI (the whole point of "select can handle this").
        """
        payload = self.pending_director_hook
        self.pending_director_hook = None
        if not payload or not self.director_script:
            return
        try:
            pid, out_fd, err_fd = director_hook.spawn_director_script(
                self.director_script,
                [self.director_script, payload["reasoning"],
                 payload["content"], payload["metadata_block"]],
            )
        except OSError:
            return  # fail-open: never break the turn on a Director error
        hook_id = f"dir{self._director_seq}"
        self._director_seq += 1
        rec = {"pid": pid, "out": b"", "err": b"",
               "out_done": False, "err_done": False}
        self.director_hooks[hook_id] = rec
        io_obj = self.io_obj
        for role, fd in (("out", out_fd), ("err", err_fd)):
            fd_id = f"{hook_id}-{role}"
            io_obj.fds[fd_id] = fd
            io_obj.read_jobs.append((fd_id, self._director_read_handler))
            self.director_fd_roles[fd_id] = (hook_id, role)

    def _director_read_handler(self, io_obj, fd_id, data):
        """io_object read handler: accumulate Director bytes per channel.

        stdout accumulates into rec["out"] (the auto-reply channel), stderr
        into rec["err"] (diagnostics). Returns no events — output is acted on
        once both pipes hit EOF, so a directive lands as one complete action
        rather than fragmenting mid-stream.
        """
        role_info = self.director_fd_roles.get(fd_id)
        if role_info is None or not data:
            return None
        hook_id, role = role_info
        rec = self.director_hooks.get(hook_id)
        if rec is not None:
            rec[role] += data
        return None

    def _on_director_fd_closed(self, io_obj, fd_id):
        """One Director pipe hit EOF (the child exited): deregister it.

        When BOTH channels are closed the spawn finalizes: reap, render
        diagnostics under their "Diagnostics" header, and apply the
        input_hook decision logic to stdout (exit 0 + non-empty -> the text
        is treated exactly like user input).
        """
        role_info = self.director_fd_roles.pop(fd_id, None)
        if role_info is None:
            return
        hook_id, role = role_info
        # Deregister the fd so select() stops watching it.
        try:
            fd_num = io_obj.fds.pop(fd_id, None)
            io_obj.read_jobs = [r for r in io_obj.read_jobs if r[0] != fd_id]
            if fd_num is not None:
                os.close(fd_num)
        except OSError:
            pass
        rec = self.director_hooks.get(hook_id)
        if rec is None:
            return
        rec[f"{role}_done"] = True
        if rec["out_done"] and rec["err_done"]:
            self._finalize_director(hook_id, rec)

    def _finalize_director(self, hook_id, rec):
        """Both Director pipes closed: reap + diagnostics + decision logic.

        The CLI input_hook contract (hermes_cli/input_hook.py), applied here:
          - stderr (diagnostics) renders under a "Diagnostics" header, if any;
          - exit 0 AND stdout non-empty -> the stdout text IS the next user
            input: route it through on_submit(director_injected=True), which
            parses slash commands (/quit, /stop, /new, /reset), queues while
            a turn is in flight, and otherwise persists and sends it — while
            RENDERING it under the Director label (it is not the human
            speaking);
          - any other exit or empty stdout -> nothing happens; the human
            stays in control.
        Fail-open: a rendering/submit error here must never wedge the loop.
        """
        self.director_hooks.pop(hook_id, None)
        status = director_hook.reap(rec["pid"])
        exit_code = (os.WEXITSTATUS(status)
                     if os.WIFEXITED(status) else -1)
        err_text = rec["err"].decode("utf-8", "replace").strip()
        out_text = rec["out"].decode("utf-8", "replace").strip()
        try:
            if err_text:
                self.box.print_text_box(LineKind.DIAGNOSTICS, err_text)
            if exit_code == 0 and out_text:
                self.on_submit(out_text, director_injected=True)
        except Exception:
            pass   # fail-open: never break the TUI on a Director-handling error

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
        self._reasoning_buffer = ""   # next generation gets a fresh thinking box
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
            prompt_cache_key=self.prompt_cache_key,
        )
        kwargs["stream"] = True
        body = json.dumps(kwargs).encode("utf-8")
        self.record_prompt_capture(kwargs, body)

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
        except OSError:
            pass  # EINPROGRESS (normal for non-blocking) or immediate failure —
                   # the handler's SO_ERROR check verifies and reports either way
        # Resumable drain via the handler (offset-tracked); stays "connecting"
        # until fully sent so a partial delivery never deadlocks.
        self.ai_phase = "connecting"
        self.ai_pending_request = http_request
        self.ai_send_offset = 0
        self._ai_connect_done = False

        self.ai_sock = sock
        self.ai_buffer = b""
        self.ai_sse_line_buf = ""
        self.ai_headers_parsed = False
        self._http_error = False
        self.ai_is_chunked = False
        self.ai_content_length = None
        self.agent_streaming = True
        self._stream_started = False
        self._reasoning_stream_started = False
        self.draw_status_with_presence("thinking...")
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
        self._reasoning_stream_started = False
        self.round_tool_calls = []
        self.tool_results = {}
        self.draw_status_with_presence("stopped")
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
        # Session end: free the server-side cache for the key this
        # session used (no-op when no key was configured/sent). Runs
        # before the reset banner so its honest result is visible.
        self._delete_prompt_cache()
        self.session_id = fresh
        self.messages = prev_ctx
        self.box.print_text_box(LineKind.INPUT, "/new — conversation reset")

    # ── AI backend ───────────────────────────────────────────────────────

    def _note_cache_key_sent(self, kwargs):
        """Shared send-site note: this request carried the agent's key.

        record_prompt_capture() is the ONE funnel both request builders
        (start_ai_request, _continue_with_tool_results) pass through, so
        noting it here covers every send. Session end (/quit, Ctrl-C,
        /new//reset) deletes the server-side cache only when a key was
        actually used.
        """
        if kwargs.get("prompt_cache_key"):
            self._cache_key_used = True

    def _delete_prompt_cache(self):
        """Delete this agent's server-side prompt cache at session end.

        POSTs to the fork's cache-delete endpoint (Athena's llama.cpp
        extension; concepts/cache-delete-endpoint.txt): root-level
        /cache/delete?key=<key>, outside /v1/. Only fires when a request
        this session actually carried the key (_note_cache_key_sent).

        Fail-open by design: a server without the endpoint yet answers
        404 (the running rocky2 build predates it), unreachable/timeout
        errors are possible — all are reported honestly in an INFO box
        and never block exit or reset. Blocking call with a short
        timeout: session end is a natural stall point (the TUI is going
        away or resetting); /new freezes at most `timeout` seconds.
        """
        if not self.prompt_cache_key or not self._cache_key_used:
            return
        import urllib.error
        import urllib.parse
        import urllib.request
        # Same addressing as the chat endpoint: keep any base_url path
        # prefix (reverse-proxy case) and append the root-level route
        # (Athena registers /cache/delete next to /status, outside /v1/).
        parsed = urlparse(self.base_url)
        prefix = parsed.path.rstrip("/") if parsed.path else ""
        url = (f"{parsed.scheme}://{parsed.netloc}{prefix}/cache/delete?key="
               + urllib.parse.quote(self.prompt_cache_key))
        try:
            req = urllib.request.Request(url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = resp.read().decode("utf-8", "replace").strip()
                self.box.print_text_box(
                    LineKind.INFO,
                    f"prompt cache deleted (HTTP {resp.status}): "
                    f"{body[:300]}")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace").strip()[:200]
            except Exception:
                pass
            self.box.print_text_box(
                LineKind.INFO,
                f"prompt cache delete answered HTTP {exc.code} — the "
                f"server may not have the /cache/delete endpoint yet. "
                f"{detail}")
        except Exception as exc:
            self.box.print_text_box(
                LineKind.INFO,
                f"prompt cache delete failed (ignored): {exc}")

    def record_prompt_capture(self, kwargs, body):
        """Feed the /pi wire-capture stores with this request's exact bytes.

        The CLI fills these through an httpx request hook on the agent client;
        the frontend owns its socket path, so it calls the same in-memory
        stores directly: per-message raw slices (the slicer that hook uses —
        wire-exact), the parsed body (tool schemas + server parameters) and
        the byte length. The send is then snapshotted into the prompt
        manifest; its system components were attached to the adapter when
        build_system_prompt ran. Fail-open: observability never breaks a turn,
        but a failure is REPORTED (the user relies on /pi seeing every real
        request) — a silent swallow once hid a broken capture path."""
        try:
            from agent import prompt_capture
            from agent.prompt_manifest import get_or_create_manifest
            prompt_capture.set_wire_body(kwargs)
            parts = prompt_capture._collect_message_slices(body)
            prompt_capture.set_message_parts(parts)
            prompt_capture.set_last_prompt_chars(len(body))
            # Remember how many CONVERSATION messages this request carried
            # (the captured slices include the leading system slice, so minus
            # one). /pi uses it to decide whether the last history entry was
            # already sent (no live tail) or appended after the send (a real
            # unsent tail) — see _show_prompt_info.
            self._captured_msg_count = max(0, len(parts) - 1)
            # Shared: remember this request carried the agent's key so
            # session end knows a server-side cache exists to delete.
            self._note_cache_key_sent(kwargs)
            adapter = self._prompt_builder.agent_adapter
            rec = get_or_create_manifest(adapter).record_send(adapter)
            if rec is None:
                raise RuntimeError("record_send returned no record")
        except Exception as exc:
            try:
                self.box.print_text_box(
                    LineKind.ERROR, f"/pi capture failed: {exc}")
            except Exception:
                pass  # never let the report itself break the turn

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
        self._reasoning_buffer = ""          # per-generation thinking text
        self._reasoning_stream_started = False
        messages = [{"role": "system", "content": self.system_prompt}] + self.messages
        kwargs = pb.build_api_kwargs(
            "chat_completions", self.model, messages,
            tools=self.tools, base_url=self.base_url,
            prompt_cache_key=self.prompt_cache_key,
        )
        # Frontend requirement: we render streamed tokens (print_wrapped), so
        # always request SSE. The upstream transport doesn't take stream as a
        # param, so set it on the wire payload directly.
        kwargs["stream"] = True
        body = json.dumps(kwargs).encode("utf-8")
        self.record_prompt_capture(kwargs, body)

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
        except OSError:
            pass  # EINPROGRESS (normal for non-blocking) or immediate failure —
                   # the handler's SO_ERROR check verifies and reports either way
        # The request goes out through the handler's RESUMABLE drain (offset-
        # tracked via ai_send_offset); phase stays "connecting" until it is
        # fully sent, so a partial delivery resumes instead of deadlocking.
        self.ai_phase = "connecting"
        self.ai_pending_request = http_request
        self.ai_send_offset = 0
        self._ai_connect_done = False

        self.ai_sock = sock
        self.ai_buffer = b""
        self.ai_sse_line_buf = ""
        self.ai_headers_parsed = False
        self._http_error = False
        self.ai_is_chunked = False
        self.ai_content_length = None
        self.agent_streaming = True
        self._stream_started = False
        self._reasoning_stream_started = False
        self.draw_status_with_presence("thinking...")

    def _drain_ai_send(self):
        """Push the pending request out as far as the socket accepts — resumable.

        ``sendall`` on a NON-BLOCKING socket raises BlockingIOError after a
        partial delivery and forgets how far it got; the 2026-12-24 hang was
        exactly that: the remainder sat in ai_pending_request forever while the
        client waited for a response and the server waited for the missing body
        bytes. This drain tracks ``ai_send_offset`` and resumes on every
        writable cycle until the whole request is out.

        Returns None when the request is fully sent (or none pending); an error
        string on terminal failure (caller reports + aborts)."""
        if not self.ai_pending_request:
            return None
        while self.ai_send_offset < len(self.ai_pending_request):
            chunk = self.ai_pending_request[self.ai_send_offset:]
            try:
                sent = self.ai_sock.send(chunk)
            except BlockingIOError:
                break  # buffer full — resume on the next writable cycle
            except OSError as e:
                return f"request send failed: {e}"
            if sent <= 0:
                return "request send failed: the server closed the connection"
            self.ai_send_offset += sent
        if self.ai_send_offset >= len(self.ai_pending_request):
            self.ai_pending_request = None
            self.ai_send_offset = 0
        return None

    def _abort_ai_request(self, io_obj):
        """Cleanly tear down a request that failed before/while sending.

        Detaches the socket from the io object, closes it, resets the turn
        state and reports ready. No AI_DONE event needed: nothing was streamed
        and no tool round can be pending on a pre-response failure."""
        if io_obj is not None and "ai" in getattr(io_obj, "fds", {}):
            del io_obj.fds["ai"]
            io_obj.contexts.pop("ai", None)
            io_obj.read_jobs = [r for r in io_obj.read_jobs if r[0] != "ai"]
        if self.ai_sock:
            try:
                self.ai_sock.close()
            except OSError:
                pass
            self.ai_sock = None
        self.ai_pending_request = None
        self.ai_send_offset = 0
        self._ai_connect_done = False
        self.agent_streaming = False
        self.draw_status_with_presence("ready")

    def _ai_read_handler(self, io_obj, fd_id, data):
        """Called by get_events() when AI socket is ready (connect or data)."""
        events = []

        # Handle connect completion: data=None means the socket just became writable/connected
        if data is None and self.ai_phase == "connecting":
            # io_object calls this on EVERY writable-while-connecting cycle and
            # does NOT distinguish connect success from failure — verify SO_ERROR.
            try:
                err = self.ai_sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            except OSError:
                err = -1
            if err:
                self.print_error(
                    f"Could not connect to {self.base_url} (OS error {err}).")
                self._abort_ai_request(io_obj)
                return events
            self._ai_connect_done = True  # gates the run() send-resume nudge
            self._note_ai_signal()   # watchdog: connect proves the server is reachable
            drain_err = self._drain_ai_send()
            if drain_err:
                self.print_error(drain_err)
                self._abort_ai_request(io_obj)
                return events
            if self.ai_pending_request is None:
                # Request fully out — watch for the response now.
                self.ai_phase = "connected"
                io_obj.contexts["ai"]["phase"] = "connected"
            # else: partial send — stay write-watched ("connecting"); the next
            # writable cycle resumes from ai_send_offset. (The old code used
            # sendall here: a partial delivery raised BlockingIOError, emitted
            # an AI_ERROR nobody handled, and deadlocked client and server.)
            return events

        # No data (empty recv) = connection closed by server (Connection: close).
        # Flush any trailing partial SSE line, then finish.
        if not data:
            if self.agent_streaming:
                self._finish_agent_stream()
                events.append(("AI_DONE", "ai", None))
            return events

        # Process incoming bytes: HTTP headers + SSE stream or JSON body
        self._note_ai_signal()   # watchdog: any bytes prove the server is alive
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
                reasoning_parts = []
                for choice in parsed.get("choices", []):
                    msg = choice.get("delta") or choice.get("message") or {}
                    if msg.get("reasoning_content"):
                        reasoning_parts.append(msg["reasoning_content"])
                    if msg.get("content"):
                        content_parts.append(msg["content"])
                # Thinking first (its own box), then the answer — same order as
                # the streaming path renders them.
                reasoning_text = "".join(reasoning_parts).strip()
                if reasoning_text:
                    self.box.print_text_box(LineKind.REASONING, reasoning_text)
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
                if d.get("reasoning_content"):
                    # Thinking stream: render into the REASONING box (and keep
                    # it for the Director payload). Arrives before the answer.
                    self._stream_reasoning_token(d["reasoning_content"])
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

    def on_submit(self, text, director_injected=False):
        if text == "/quit":
            self.exiting = True
            return
        # /stop: interrupt an in-flight request / tool round (stays running).
        if text == "/stop":
            self._stop_current()
            return
        # ── Presence commands (annotation-3, Michael's rulings) ─────────
        # Interception-time flip: the presence fact is set by CALLING The
        # Director here — never in the hook (which fires only after
        # generations), and the frontend never writes state files itself.
        # /afk announces absence; ANY other text (or /back) announces
        # presence. Both commands are INVISIBLE to the agent (swallowed like
        # stop/reset/quit/pi — ruling c); ordinary text sets presence=present
        # silently ALONGSIDE reaching the agent as its message.
        if text == "/afk":
            self.announce_presence("afk")
            return
        if text == "/back":
            self.announce_presence("present")
            return
        # /new: reset the conversation to a fresh session (hermes /reset).
        # /reset is accepted as an alias — the Director hook emits CLI-style
        # commands, and this keeps its output working unchanged.
        if text in ("/new", "/reset"):
            self._start_new_session()
            return
        # /help: list what this frontend actually handles (the CLI's full
        # command suite is not ported to the TUI).
        if text == "/help":
            self.box.print_text_box(LineKind.PROCESS, "\n".join([
                "superhermes commands:",
                "  /quit   leave the TUI",
                "  /stop   interrupt the in-flight response / tool round",
                "  /new    reset to a fresh session (alias: /reset)",
                "  /afk    announce absence (the Director tells the agent"
                " to continue without you)",
                "  /back   announce presence (any ordinary text does this"
                " too — /back is just sugar)",
                "  /pi     what the last request was made of (before the "
                "first send: a preview of the next one)",
                "  /help   this list",
                "",
                "Unknown commands are rejected — nothing is sent to the model.",
            ]))
            return
        # /pi [N]: prompt provenance (the CLI's /pi) — overview table for the
        # last sent request, or a drill-down into numbered part N.
        words = text.split()
        if words and words[0] == "/pi":
            self._show_prompt_info(words[1] if len(words) > 1 else "")
            return
        # Guard rail: an unhandled slash command must never fall through to
        # the model as prose (it would be answered as chat text) — the CLI's
        # unknown-command contract applies here instead.
        if looks_like_slash_command(text):
            self.box.print_text_box(LineKind.ERROR, unknown_command_text(text))
            return
        # Ruling (b): ANY ordinary text announces PRESENCE — the default
        # posture; absence is the explicit exception. The flip happens HERE,
        # at interception time, silently alongside the message reaching the
        # agent. Director-injected text is NOT human input and never flips
        # presence (the agent cannot fake presence via model output).
        if not director_injected:
            self.announce_presence("present")
        # A turn is in flight: queue instead of dropping — the text would be
        # silently lost otherwise (and its User box + DB row would lie). Each
        # entry carries its origin (text, from_director) so a Director
        # injection keeps its label when it is flushed later.
        if self.agent_streaming or self.pending_tool_round:
            self.queued_messages.append((text, director_injected))
            n = len(self.queued_messages)
            self.draw_status_with_presence(f"queued ({n} waiting)")
            return
        # Director-injected text renders under the Director label — it is NOT
        # the human user speaking (the queue-flush path does the same). The
        # DB row stays role="user": that is what the model actually receives.
        if director_injected:
            self.box.print_text_box(LineKind.DIRECTOR, text)
        else:
            self.print_user_message(text)
        self._persist_message("user", text)
        if not self.agent_streaming:
            self.start_ai_request(text)
            self._register_ai_socket()

    def _show_prompt_info(self, arg):
        """/pi [part] — prompt provenance of the last sent request.

        Same data sources as the CLI's /pi: system components from the prompt
        manifest (recorded at build time on the adapter), conversation
        messages / tool schemas / server parameters from the wire capture fed
        at send time (record_prompt_capture). Token counts stay "-" until
        usage parsing lands. Bare "/pi" renders the overview table; a number
        drills into that part's full text — numbers come from the last table,
        so run /pi first (CLI behaviour).

        Before the FIRST request there is no record/capture yet (the manifest
        only fills at send time), so a bare "/pi" falls back to a PREVIEW of
        the request that WOULD be sent next: system components from the build,
        current history, tool schemas and server parameters. The preview uses
        temporary capture stores and is restored afterwards — the global
        capture must never be clobbered (a request may be in flight)."""
        try:
            from agent.prompt_manifest import get_or_create_manifest
            adapter = self._prompt_builder.agent_adapter
            manifest = get_or_create_manifest(adapter)
            if arg.isdigit():
                n = int(arg)
                found = manifest.get_line(n, display_mode="human")
                header = manifest.get_line_header(n)
                # Pre-first-request fallback: the numbers on screen came from
                # the preview (no real record exists yet), whose line map lives
                # on the frozen snapshot — resolve there instead of failing.
                if found is None and not getattr(manifest, "_records", None):
                    pv = getattr(self, "_pi_preview", None)
                    if pv:
                        found, header = self._preview_get_line(pv, n)
                if found is None:
                    text = ("No prompt info part with that number yet — "
                            "run /pi first.")
                else:
                    text = f"{header or 'part ' + arg}\n\n{found[1]}"
            elif not getattr(manifest, "_records", None):
                # Pre-first-request preview (see docstring).
                text = self._preview_prompt()
            else:
                # LIVE TAIL rule (superhermes variant of the CLI's): a live
                # tail is the last history entry ONLY when no request has sent
                # it yet. superhermes captures its body from self.messages at
                # send time, so every message present THEN is in the captured
                # wire body; only entries appended AFTER the send (the assistant
                # reply, tool results of a finished round) are genuinely unsent.
                # _captured_msg_count records how many conversation messages the
                # last request carried — if history has not grown past it, there
                # is no unsent tail (passing one would double-count it).
                tail = None
                if len(self.messages) > self._captured_msg_count:
                    tail = self.messages[-1]
                text = manifest.render(agent=adapter, live_tail=tail)
        except Exception as exc:
            text = f"/pi failed: {exc}"
        self.box.print_text_box(LineKind.INFO, text)

    def _preview_prompt(self):
        """Render the request that WOULD be sent next, without sending it.

        Builds the exact kwargs start_ai_request() would build from the
        CURRENT state (system prompt + history + tools + server params) and
        runs them through the prompt manifest's own render(), so the preview
        shows the real parts with the real byte counts. Isolation guarantees:
          - the global prompt_capture stores are saved, filled with the
            preview body, then RESTORED (a request may be in flight);
          - a throwaway PromptManifest snapshots the adapter's system nodes
            (no record is added to the real manifest, so a later real /pi
            still shows the actual last send);
          - the real manifest's line map is untouched; drill-down numbers in
            the preview resolve against the preview render only.

        Fail-open: any error degrades to the manifest's own empty-session
        message rather than breaking /pi.
        """
        from agent import prompt_capture
        from agent.prompt_manifest import PromptManifest, PromptRecord

        # The request that would go out next (mirrors start_ai_request).
        messages = [{"role": "system", "content": self.system_prompt}] + list(self.messages)
        kwargs = pb.build_api_kwargs(
            "chat_completions", self.model, messages,
            tools=self.tools, base_url=self.base_url,
            prompt_cache_key=self.prompt_cache_key,
        )
        kwargs["stream"] = True
        body = json.dumps(kwargs).encode("utf-8")

        # Save + fill the global capture stores; restore in finally.
        saved_body = prompt_capture.get_wire_body()
        saved_parts = prompt_capture.get_message_parts()
        saved_chars = prompt_capture.get_last_prompt_chars()
        try:
            prompt_capture.set_wire_body(kwargs)
            prompt_capture.set_message_parts(
                prompt_capture._collect_message_slices(body))
            prompt_capture.set_last_prompt_chars(len(body))

            # Throwaway manifest with a record carrying the built components.
            adapter = self._prompt_builder.agent_adapter
            nodes = list(getattr(adapter, "_pm_system_nodes", None) or [])
            preview = PromptManifest()
            rec = PromptRecord(seq=1, system_components=nodes,
                               label="(preview — not sent yet)")
            preview._records.append(rec)
            preview._next_seq = 2

            # NO live tail here: unlike the between-turns /pi (where the last
            # history entry is the one piece no request has sent yet), this
            # preview builds its body FROM self.messages — every message is
            # already in the captured wire body, so there is no unsent tail.
            # Passing one would double-count it (see render()'s sys-slice skip:
            # the same reasoning applies to a fully-captured history).
            rendered = preview.render(agent=adapter, live_tail=None)
            # Freeze the preview so its numbered rows stay drillable: the
            # throwaway manifest's line map dies with it otherwise, and a later
            # "/pi N" would resolve against the (empty) real manifest and fail.
            # The wire body + message slices are snapshotted too, because get_line
            # reads tool schemas / messages / server params from the GLOBAL
            # capture at call time — which this finally block restores. Keeping a
            # frozen copy lets _preview_get_line re-fill it on drill-down.
            self._pi_preview = {
                "manifest": preview,
                "wire_body": kwargs,
                "message_parts": list(prompt_capture.get_message_parts()),
                "last_chars": len(body),
            }
            return ("[preview — no request sent yet; this is what the NEXT "
                    "request would contain]\n\n" + rendered)
        finally:
            prompt_capture.set_wire_body(saved_body)
            prompt_capture.set_message_parts(saved_parts)
            prompt_capture.set_last_prompt_chars(saved_chars)

    def _preview_get_line(self, pv, line_no):
        """Resolve a numbered part of the frozen pre-first-request preview.

        Mirrors the save/fill/restore isolation of _preview_prompt: the global
        wire-capture stores are temporarily refilled with the preview's frozen
        body so get_line can read tool schemas / messages / server params, then
        restored (a real request may be in flight). Returns (found, header)
        exactly as _show_prompt_info expects; both None when unresolvable."""
        from agent import prompt_capture
        saved_body = prompt_capture.get_wire_body()
        saved_parts = prompt_capture.get_message_parts()
        saved_chars = prompt_capture.get_last_prompt_chars()
        try:
            prompt_capture.set_wire_body(pv["wire_body"])
            prompt_capture.set_message_parts(pv["message_parts"])
            prompt_capture.set_last_prompt_chars(pv["last_chars"])
            found = pv["manifest"].get_line(line_no, display_mode="human")
            header = pv["manifest"].get_line_header(line_no)
            return found, header
        finally:
            prompt_capture.set_wire_body(saved_body)
            prompt_capture.set_message_parts(saved_parts)
            prompt_capture.set_last_prompt_chars(saved_chars)

    def _flush_queued_message(self):
        """After a turn completes idle, send the next queued message (if any).

        Only natural turn end (run()'s AI_DONE branch without a tool round)
        flushes the queue: deliberate commands (/stop, /new) should not
        immediately re-trigger or redirect work the user asked to hold.
        Runs outside get_events, so starting a new request is safe there.
        """
        if not self.queued_messages or self.agent_streaming:
            return
        text, director_injected = self.queued_messages.pop(0)
        # Keep the origin-based labeling for queued Director injections
        # (see on_submit): they are rendered under the Director label.
        if director_injected:
            self.box.print_text_box(LineKind.DIRECTOR, text)
        else:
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
        # Start the stall watchdog for this request.
        self._ai_last_signal = time.monotonic()
        self._ai_stall_reported = False

    def _note_ai_signal(self):
        """Record socket activity (connect completion / headers / body bytes).

        Called from every path where the AI socket proves alive: connect
        completion in _ai_read_handler, header parse in _extract_body, and
        any body bytes in _ai_read_handler. Resets the one-shot diagnostic
        latch so a NEW stall after recovered activity is reported again.
        """
        self._ai_last_signal = time.monotonic()
        self._ai_stall_reported = False

    def _check_ai_stall(self):
        """Watchdog tick (run()'s loop, once per event-loop iteration).

        While a request is in flight (agent_streaming) and the socket has
        been SILENT for AI_STALL_SECONDS, render ONE diagnostic with the
        socket state — turning a silent "thinking..." hang into readable
        evidence. Never kills or retries anything: diagnosis only, the
        user stays in control (/stop interrupts; the request may still be
        legitimately slow — long prefills are real under round-robin).
        """
        if not self.agent_streaming or self._ai_last_signal is None:
            return
        if self._ai_stall_reported:
            return
        silent = time.monotonic() - self._ai_last_signal
        if silent < AI_STALL_SECONDS:
            return
        self._ai_stall_reported = True
        # Socket state for the diagnostic (best-effort; never raises).
        try:
            sock_state = "none"
            if self.ai_sock is not None:
                sock_state = self.ai_sock.getsockname() and "open" or "?"
                # Peer liveness probe without consuming data: SO_ERROR is
                # 0 while the connection is healthy; a dead peer shows up
                # here or at the next recv.
                err = self.ai_sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                sock_state += f", SO_ERROR={err}" if err else ", healthy"
        except OSError:
            sock_state = "probe failed"
        self.box.print_text_box(
            LineKind.DIAGNOSTICS,
            f"No data from the server for {int(silent)}s while waiting.\n"
            f"Request state: phase={self.ai_phase}, headers_parsed="
            f"{self.ai_headers_parsed}, body_bytes={len(self.ai_buffer)}, "
            f"socket: {sock_state}.\n"
            "The server may be queuing or prefilling (legitimate silence) — "
            "or the connection is stuck. /stop interrupts; waiting continues.")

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
        self.draw_status_with_presence("ready")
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

                # Send-resume safety net: a pending request means the fd MUST
                # be write-watched (phase stays "connecting" until fully sent),
                # so level-triggered select should resume partial sends by
                # itself. This nudge covers a missed writable cycle — a stuck
                # send once deadlocked the whole turn (2026-12-24 hang).
                if self.ai_pending_request and self.ai_sock is not None \
                        and self.agent_streaming \
                        and getattr(self, "_ai_connect_done", False):
                    drain_err = self._drain_ai_send()
                    if drain_err:
                        self.print_error(drain_err)
                        self._abort_ai_request(io_obj)
                    elif (self.ai_pending_request is None
                            and self.ai_phase == "connecting"):
                        self.ai_phase = "connected"
                        io_obj.contexts["ai"]["phase"] = "connected"

                # Stall watchdog: one tick per event-loop iteration (the loop
                # runs at least every 0.1s via get_events' timeout).
                self._check_ai_stall()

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

                        # Spawn the Director hook for this generation (deferred
                        # fork: state is synced here, so fd registration sticks).
                        # Fires on EVERY generation completion — including tool-
                        # call generations — per Michael's "spawn a script
                        # whenever llama-server completes message generation."
                        self._maybe_spawn_director()

                    elif event_type == "CLOSED" and fd_id in self.tool_workers:
                        # A tool worker's pipe hit EOF (it exited); finalize it.
                        self._on_tool_worker_closed(io_obj, fd_id)

                    elif event_type == "CLOSED" and fd_id in self.director_fd_roles:
                        # One Director pipe hit EOF; when both are closed
                        # this finalizes (diagnostics + decision logic).
                        self._on_director_fd_closed(io_obj, fd_id)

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
            # Session end: free the server-side prompt cache for this
            # agent's key (no-op when none was configured/sent; honest
            # INFO report on 404/failure — never blocks exit).
            self._delete_prompt_cache()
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
