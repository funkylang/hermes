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
"""

import atexit
import json
import os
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
from pyterm import CYAN_LIGHT, BLUE_LIGHT, WHITE, GREY  # noqa: E402
from pyterm.keys import Key                           # noqa: E402
import prompt_bridge as pb                            # noqa: E402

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
        # directly above it (see print_header_line). The editor's RETURN inserts
        # a newline natively — ALT-RETURN submits (intercepted in run()).
        self.editor = EditWindow(
            self.term, anchor_row=self.height - 1, max_height=EDIT_MAX_ROWS,
            grow="up")
        self._header_row = None          # last row the header rule was drawn on
        self.scanner = KeyScanner()

        self.exiting = False
        self.agent_streaming = False
        self._prev_stream_colour = None  # outer colour restored at stream end
        self.io_obj = None  # set in run() so on_submit can register the socket

        # ── AI backend setup ────────────────────────────────────────
        cfg = pb.load_frontend_config()
        model_cfg = cfg.get("model", {}) or {}
        self.model = model_cfg.get("default", "")
        self.base_url = (model_cfg.get("base_url") or "").rstrip("/")
        api_key = model_cfg.get("api_key") or ""
        key_env = model_cfg.get("key_env") or ""
        self.api_key = api_key or os.environ.get(key_env, "")

        ctx = pb.PromptContext(
            model=self.model,
            hermes_home=Path.home() / ".hermes",
            cwd=str(Path.cwd()),
            config=cfg,
            session_id="superhermes-session",
            valid_tool_names={"memory"},
        )
        self.system_prompt = pb.SessionPromptBuilder(ctx).system_prompt

        # AI socket state (one request at a time)
        self.ai_sock = None
        self.ai_phase = None          # "connecting" | "connected" | None
        self.ai_pending_request = None  # bytes to send when connected
        self.ai_buffer = b""          # accumulated raw body bytes (post-headers)
        self.ai_sse_line_buf = ""     # partial SSE line across recv boundaries
        self.ai_headers_parsed = False  # one-shot header-parse latch per request
        self.ai_is_chunked = False    # Transfer-Encoding: chunked?
        self.ai_content_length = None # Content-Length, or None

    # ── Rendering ────────────────────────────────────────────────────────

    def draw_header(self):
        self.term.clear_screen()
        self.output_win.activate()
        self._print_output("superhermes", WHITE)
        self._print_output(f"(model: {self.model})", GREY)

    def draw_status(self, text):
        self.term.put("", 1, self.height)
        self.term.clear_line()
        self.term.set_draw_colour(GREY)
        self.term.put(text.ljust(self.term.width), 1, self.height)
        self.term.reset_colours()

    # Composer-box header rule: white on dark blue, ─ fill (hermes INPUT kind).
    _HDR_SYMBOL = "\u2500"
    _HDR_FG = (255, 255, 255)
    _HDR_BG = (24, 43, 66)   # 182B42

    def print_header_line(self, title="Input"):
        """Draw the input-box header rule floating just above the composer band.

        Mirrors hermes' box-header style: {symbol*5} {title} {symbol fill}, with
        the background continuing to end of line. It tracks the editor's current
        top row, so it rises and falls as the composer grows and shrinks. When it
        moves, its previous row is cleared so no stale rule is left behind.
        """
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
        prefix = self._HDR_SYMBOL * 5
        label_part = f" {title} "
        fill_count = max(width - display_width(prefix) - display_width(label_part), 0)
        line = prefix + label_part + self._HDR_SYMBOL * fill_count

        fg = self._HDR_FG
        bg = self._HDR_BG
        seq = (f"\x1b[{row};1H"
               f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m"
               f"\x1b[48;2;{bg[0]};{bg[1]};{bg[2]}m")
        # Background to EOL, then full reset so following output is unaffected.
        self.term.write_raw(f"{seq}{line}\x1b[0K\x1b[0m")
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
        self.print_header_line()
        # The header draw was the last thing to move the real cursor; bring it
        # back to the input point (the model already agrees with this).
        crow, ccol = self.editor.cursor_position()
        self.term.write_raw(f"\x1b[{crow};{ccol}H")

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
        # Multi-line composer text: indent continuation lines so the message
        # block stays visually associated with its [You] marker.
        first, _, rest = text.partition("\n")
        display = "[You] " + first
        if rest:
            display += "\n" + "\n".join("      " + ln for ln in rest.split("\n"))
        self._print_output(display, CYAN_LIGHT)

    def print_agent_message(self, text):
        """Print a complete agent message (non-streamed response)."""
        self._print_output("[Agent] " + text, BLUE_LIGHT)

    # Streaming agent output: append tokens to current output line.
    def _stream_agent_token(self, delta_text):
        """Stream a token using word-safe wrapping."""
        win = self.output_win
        if not getattr(self, "_stream_started", False):
            # First token: keep the window on BLUE_LIGHT for the WHOLE stream.
            # Restoring it per-token would leave draw_colour=None when
            # finish_wrapped() flushes the held-back tail at stream end —
            # that text would render in the default colour instead of blue.
            self._prev_stream_colour = win.draw_colour
            win.draw_colour = BLUE_LIGHT
            win.print("[Agent] ")
            self._stream_started = True
        win.print_wrapped(delta_text)

    def _finish_agent_stream(self):
        """End the streaming response, flushing any remaining wrapped text."""
        # Flush a trailing partial SSE line before finishing (the server does not
        # always terminate the last SSE event with a newline).
        if self.ai_sse_line_buf.strip():
            self._process_sse_lines(self.ai_sse_line_buf + "\n")
        if getattr(self, "_stream_started", False):
            win = self.output_win
            # draw_colour is still BLUE_LIGHT here (set at stream start), so
            # the final flush continues in the stream's colour.
            win.finish_wrapped()
            win.draw_colour = getattr(self, "_prev_stream_colour", None)
        self._stream_started = False
        self.agent_streaming = False
        self.draw_status("ready")

    def print_error(self, text):
        self._print_output("[Error] " + text, (220, 60, 60))  # red

    def _print_output(self, text, colour):
        win = self.output_win
        prev = win.draw_colour
        win.draw_colour = colour
        try:
            win.println(text)
        finally:
            win.draw_colour = prev

    # ── AI backend ───────────────────────────────────────────────────────

    def start_ai_request(self, user_text):
        """Create non-blocking socket to AI server, queue request."""
        url = urlparse(self.base_url)
        host = url.hostname or "localhost"
        port = url.port or 80
        path = (url.path.rstrip("/") if url.path else "") + "/v1/chat/completions"

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_text},
        ]
        kwargs = pb.build_api_kwargs(
            "chat_completions", self.model, messages, base_url=self.base_url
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
            return events  # Still waiting for more data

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
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    self._stream_agent_token(delta)

        # Store only the partial remainder back in the buffer.
        self.ai_sse_line_buf = partial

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
                self.print_error(f"Server error: {status_line}")
                self._finish_agent_stream()
                try:
                    if self.ai_sock:
                        self.ai_sock.close()
                except OSError:
                    pass
                self.ai_sock = None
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
        self.print_user_message(text)
        if not self.agent_streaming:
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

                if changed:
                    self._render_composer()
        except KeyboardInterrupt:
            pass
        finally:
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
        self.term.write_raw(f"\x1b[{row};1H")


def main():
    Superhermes().run()


if __name__ == "__main__":
    main()
