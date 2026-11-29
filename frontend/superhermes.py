#!/usr/bin/env python3
"""superhermes.py — the per-agent TUI frontend (simple working version).

Architecture (one event loop, single-threaded):
  - pyterm.Terminal   terminal lifecycle + output rendering (position model)
  - pyterm.Window     output band: append-only scrollback-style message stream
  - pyterm.Editor     input line at the bottom of the screen
  - pyterm.KeyScanner raw stdin bytes -> symbolic keys (Funky-derived parser)
  - io_object         the event loop: get_events() multiplexes stdin and will
                      host the AI socket next

The AI backend is a placeholder (echo bot) for now. The socket/SSE client
from tests/real_server_test.py will be folded into this same loop later.

Run:  python3 frontend/superhermes.py     (from the hermes repo root, any TTY)
Quit: Ctrl-C or /quit
"""

import os
import sys

# pyterm lives in its own repo; import from there during development.
sys.path.insert(0, "/home/agents/workspace/pyterm/repo")
# frontend modules (io_object, later prompt_bridge).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from io_object import IoObject, get_events            # noqa: E402
from pyterm import Terminal, KeyScanner, Editor       # noqa: E402
from pyterm import CYAN_LIGHT, BLUE_LIGHT, WHITE, GREY  # noqa: E402
from pyterm.keys import Key                           # noqa: E402


class Superhermes:
    """The application: owns layout, event loop and (placeholder) backend."""

    def __init__(self):
        # Register cursor-exit handler BEFORE creating the Terminal so that,
        # under atexit's LIFO order, it runs LAST — after pyterm's cleanup
        # (which homes the cursor via its scroll-region reset). It reads
        # self.output_win/self.height at call time, so they'll exist by then.
        import atexit
        atexit.register(self._leave_cursor_after_content)

        self.term = Terminal()
        self.height = self.term.height

        # Layout bands: output stream / input line / status bar.
        self.output_win = self.term.window(1, self.height - 2)
        self.editor = Editor(self.term, top_row=self.height - 1,
                             submit_callback=self.on_submit)
        self.scanner = KeyScanner()

        self.messages = []
        self.exiting = False

    # ── Rendering ────────────────────────────────────────────────────────

    def draw_header(self):
        # The welcome line is a message in the stream (row 1 is the top of the
        # output band), so it scrolls away naturally like everything else.
        self.term.clear_screen()
        self.output_win.activate()
        self._print_output("superhermes", WHITE)
        self._print_output("(echo backend — type /quit to exit)", GREY)

    def draw_status(self, text):
        # Status bar: one physical row under the input line.
        self.term.put("", 1, self.height)
        self.term.clear_line()
        self.term.set_draw_colour(GREY)
        self.term.put(text.ljust(self.term.width), 1, self.height)
        self.term.reset_colours()

    def print_user_message(self, text):
        self._print_output("[You] " + text, CYAN_LIGHT)

    def print_agent_message(self, text):
        self._print_output("[Agent] " + text, BLUE_LIGHT)

    def _print_output(self, text, colour):
        # Window carries its own draw_colour: set it, write, restore to None.
        win = self.output_win
        prev = win.draw_colour
        win.draw_colour = colour
        try:
            win.println(text)
        finally:
            win.draw_colour = prev

    # ── Backend (placeholder — replaced by real server client later) ─────

    def agent_reply(self, text):
        """Placeholder backend: echoes. The real HTTP/SSE client folds into
        this same event loop as the next step."""
        return f"You said: {text}"

    # ── Input handling ───────────────────────────────────────────────────

    def on_submit(self, text):
        """Editor callback: user pressed RETURN with non-empty input."""
        if text == "/quit":
            self.exiting = True
            return
        self.messages.append(("user", text))
        self.print_user_message(text)
        reply = self.agent_reply(text)
        self.messages.append(("agent", reply))
        self.print_agent_message(reply)

    # ── Main loop ────────────────────────────────────────────────────────

    def run(self):
        # Leave conversation content on screen (no alternate screen); put the
        # shell prompt right after it instead of over the top of the chat.
        self.term.restore_cursor = False

        self.draw_header()
        self.term.enter()          # raw keyboard input mode
        self.draw_status("ready")
        self.editor.render()
        self.editor.focus()

        io_obj = IoObject()
        try:
            while not self.exiting:
                io_obj, events = get_events(io_obj, timeout=0.1)
                if io_obj is None:   # exit_program was requested
                    break

                changed = False
                for event_type, fd_id, data in events:
                    if event_type != "KEY":
                        continue    # socket events arrive here later
                    for key in self.scanner.feed(data):
                        if key == Key.CTRL_C:
                            self.exiting = True
                            break
                        # NB: handle_key must ALWAYS be called — never guard it
                        # behind `changed or ...` (short-circuit skips keys).
                        c, _s = self.editor.handle_key(key)
                        changed = changed or c

                if changed:
                    self.editor.render()
        except KeyboardInterrupt:
            pass
        finally:
            self.editor.blur()
            self.term.exit()        # restore termios

    def _leave_cursor_after_content(self):
        """atexit (runs last): clear the editor/status rows and place the
        cursor on the first empty row after the conversation, so the shell
        prompt continues after the chat instead of over its top."""
        # Defensive: if we crash before setup finishes there is nothing to do.
        if not getattr(self, "output_win", None):
            return
        # Erase the editor (height-1) and status (height) rows.
        for row in (self.height - 1, self.height):
            self.term.write_raw(f"\x1b[{row};1H\x1b[2K")
        # Place the cursor on the first empty row after the content.
        row = self.output_win.row
        if row >= self.height:      # band full — drop onto the input row
            row = self.height - 1
        self.term.write_raw(f"\x1b[{row};1H")


def main():
    Superhermes().run()


if __name__ == "__main__":
    main()
