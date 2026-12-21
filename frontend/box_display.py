"""hermes-style box rendering for the superhermes frontend, via pyterm.

Reproduces the visual layout of the hermes CLI's "agent-owns-display" box
system (LineKind + kind_infos palette in agent/conversation_loop.py) for a
standalone frontend that owns its own display surface through pyterm. The
frontend does not import that module: the rendering path differs (pyterm
window vs the CLI's ANSI printer), but the layout is identical — header
rule, per-line colours, symbols, labels.

Rendering primitives (per pyterm):
  - Text flows through the Window position model, so raw escapes and
    model-tracked writes cannot desynchronise.
  - ESC[0K (erase-to-end-of-line) extends each line's background colour
    across the terminal width without adding padding characters — matching
    hermes' erase_until_eol().
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto


# Logical text attributes (bitmask). Match hermes.
ITALIC = 1
BOLD = 2
UNDERLINE = 4


class LineKind(Enum):
    INPUT = auto()        # User input box (submitted message)
    REASONING = auto()    # Reasoning / thinking stream
    TOOL_CALL = auto()    # Tool invocation
    TOOL_RESULT = auto()  # Tool result
    RESPONSE = auto()     # Final agent response
    ERROR = auto()        # Errors and server failures
    PROCESS = auto()      # Background process notifications (owner workers)
    DIRECTOR = auto()     # Director operational events (reset directives,
                          #   mental-state alerts, AFK notices, doc pointers).
                          #   Never faked as INPUT/RESPONSE — keeps the stream
                          #   honest about who said what (design §2/Q1, C3).
    DIAGNOSTICS = auto()  # Director hook diagnostics (its stderr channel),
                          #   rendered under a "Diagnostics" header like the
                          #   CLI's input_hook diagnostics box. Never input.
    INFO = auto()         # Informational output requested by the user (e.g.
                          #   /pi prompt provenance) — mirrors core's INFO kind
                          #   (dark on cyan), never faked as model RESPONSE.


@dataclass(frozen=True)
class KindInfo:
    label: str
    symbol: str                # box-drawing character for the header rule
    text_colour: str           # hex without '#', e.g. "FFD700"
    background_colour: str     # hex without '#'
    text_attributes: int       # bitmask: ITALIC | BOLD | UNDERLINE


# Palette mirrors hermes' kind_infos (see conversation_loop.py). Index 0 is
# unused; each entry aligns with its LineKind.value.
kind_infos = [
    None,
    KindInfo("User", "─", "FFFFFF", "182B42", 0),                 # INPUT
    KindInfo("Reasoning", "─", "A5A196", "2A261D", ITALIC),       # REASONING
    KindInfo("Tool Call", "━", "FFD166", "2A2510", 0),            # TOOL_CALL
    KindInfo("Result", "┄", "7BC47F", "1B2A1B", 0),               # TOOL_RESULT
    KindInfo("Agent", "─", "DCA000", "1C1A14", 0),                # RESPONSE (label replaced by agent name)
    KindInfo("Error", "┄", "FF5252", "2A1515", 0),                # ERROR (hermes Failure styling)
    KindInfo("Process", "┆", "8AB4F8", "16222E", 0),              # PROCESS (bg-process events)
    KindInfo("Director", "═", "C792EA", "2A1D3A", 0),             # DIRECTOR (Director operational events)
    KindInfo("Diagnostics", "┅", "9C8A6E", "241F17", 0),          # DIAGNOSTICS (mirrors hermes core)
    KindInfo("Info", "─", "1A2530", "22D3EE", 0),                 # INFO (mirrors hermes core: dark on cyan)
]


def hex_to_rgb(hex_colour):
    """Hex 'RRGGBB' -> (r, g, b) tuple for pyterm colour APIs."""
    return tuple(int(hex_colour[i:i + 2], 16) for i in range(0, 6, 2))


def kind_to_sgr(info):
    """SGR prefix for a kind: foreground, background, then attribute flags."""
    fg = hex_to_rgb(info.text_colour)
    bg = hex_to_rgb(info.background_colour)
    codes = [f"38;2;{fg[0]};{fg[1]};{fg[2]}", f"48;2;{bg[0]};{bg[1]};{bg[2]}"]
    attrs = info.text_attributes
    if attrs & BOLD:
        codes.append("1")
    if attrs & ITALIC:
        codes.append("3")
    if attrs & UNDERLINE:
        codes.append("4")
    return "\x1b[" + ";".join(codes) + "m"


def wrap_box_lines(text, box_width):
    """Wrap one chunk of text to ``box_width`` cells.

    Mirrors hermes' line-wrapping algorithm for streaming boxes: soft break
    at the last space that fits; hard break when a single token overflows.
    Returns the list of physical lines (each fits within box_width).
    """
    from pyterm.terminal import char_width  # width helper from pyterm

    lines = []
    segment = text
    while segment:
        within_text = False
        width = 0
        last_space_position = 0

        for i, ch in enumerate(segment):
            if ch == " ":
                width += 1
                if within_text:
                    last_space_position = i
            elif ch == "\t":
                width += 8
            else:
                within_text = True
                width += char_width(ch)

            # Check after adding this char — does it exceed box_width?
            if width > box_width:
                if last_space_position:
                    # Soft break.
                    lines.append(segment[:last_space_position])
                    segment = segment[last_space_position + 1:]
                    break
                # Hard break.
                lines.append(segment[:i])
                segment = segment[i:]
                break
        else:
            # Text fits — no wrap needed.
            lines.append(segment)
            segment = ""

    return lines


class BoxPrinter:
    """Renders hermes-style boxes into a pyterm output window.

    Owns the box layout: header rules, colour-per-line, and word-safe
    streaming of model content. The application drives it: call
    print_header_line() to open a box, stream_text_token() to feed
    incremental model tokens, finish_stream() to close it; or use
    print_text_box() for a complete pre-assembled block (e.g., tool results).
    """

    def __init__(self, win, agent_name="Agent"):
        self.win = win
        self.term = win.term
        self.agent_name = agent_name
        # Streaming state.
        self._current_kind = None
        self._prev_colours = (None, None)

    # ------------------------------------------------------------------ #
    # Widths.
    # ------------------------------------------------------------------ #

    def box_width(self):
        """Current width for wrapping box content."""
        return self.term.width

    # ------------------------------------------------------------------ #
    # Colour / line primitives (internal).
    # ------------------------------------------------------------------ #

    def _apply_colours(self, info):
        self.win.draw_colour = hex_to_rgb(info.text_colour)
        self.win.clear_colour = hex_to_rgb(info.background_colour)

    def _emit_line(self, kind, text=""):
        """Emit one box line: colours applied, bg extended to EOL, newline.

        Writes through the Window position model so scrolling stays correct;
        ESC[0K paints the remainder of the row with the current background.
        """
        info = kind_infos[kind.value]
        if text == "":
            text = " "
        with self.term.lock:
            # Set the window colours, then activate so they are applied and
            # the cursor is placed at the window's tracked position.
            self._apply_colours(info)
            self.win.activate()
            # Write the line through the position model (autowrap-safe).
            self.term.print(text)
            # Erase-to-end-of-line: extends the background colour across the
            # full width without adding padding characters. Does not move the
            # cursor, so it is safe to layer between model writes.
            self.term.write_raw("\x1b[0K")
            # Advance one line (pyterm's own newline drives LF + CUP and
            # scrolls within the band when needed).
            self.term.println("")
            # Sync the window state with where the terminal actually is.
            self.win.row, self.win.col = self.term.row, self.term.col

    # ------------------------------------------------------------------ #
    # Public API: headers, complete boxes.
    # ------------------------------------------------------------------ #

    def print_header_line(self, kind, title=None, duration=None):
        """Render a section header rule for ``kind``.

        Layout: {symbol×5} {heading or title} {HH:MM}[ (X.Xs)] {symbol fill},
        background continuing to end of line. RESPONSE boxes carry the agent
        name as their heading by default.
        """
        info = kind_infos[kind.value]
        ts = datetime.now().strftime("%H:%M")
        if title is None and kind == LineKind.RESPONSE:
            heading = self.agent_name
        else:
            heading = title if title else info.label
        inner = f" {heading} {ts}"
        if duration is not None:
            inner += f" ({duration:.1f}s)"
        inner += " "

        from pyterm.terminal import display_width  # width helper from pyterm
        width = self.box_width()
        rule_tail_count = max(width - 5 - display_width(inner), 0)
        line = info.symbol * 5 + inner + info.symbol * rule_tail_count
        self._emit_line(kind, line)

    def print_text_line(self, kind, text=""):
        """Render one content line in the kind's colours (bg to end of line)."""
        self._emit_line(kind, text)

    def print_text_box(self, kind, text, duration=None):
        """Render a complete box: header rule + all wrapped content lines."""
        self.print_header_line(kind, duration=duration)
        width = max(self.box_width(), 20)
        # Strip trailing newlines: they would each render as an empty row.
        text = (text or "").rstrip("\n")
        for raw_line in text.split("\n"):
            if not raw_line:
                # Blank row (background only).
                self._emit_line(kind, "")
                continue
            for line in wrap_box_lines(raw_line, width):
                self.print_text_line(kind, line)

    # ------------------------------------------------------------------ #
    # Streaming (incremental model tokens).
    # ------------------------------------------------------------------ #

    def stream_start(self, kind):
        """Open a streaming box of ``kind``: draw its header, set its colours.

        Tokens then render in the box's colours via the window's streaming
        path (see stream_text_token). The previous window colours are saved so
        finish_stream() can restore them.
        """
        self._prev_colours = (self.win.draw_colour, self.win.clear_colour)
        info = kind_infos[kind.value]
        self.win.draw_colour = hex_to_rgb(info.text_colour)
        self.win.clear_colour = hex_to_rgb(info.background_colour)
        self._current_kind = kind
        self._deferred_nl = ""  # hold back a final stream newline (see below)
        self.print_header_line(kind)

    def stream_text_token(self, text):
        """Feed incremental model text; it streams live in the box's colours.

        Delegates to pyterm's word-safe streaming (Window.print_wrapped), so
        tokens appear as they arrive and words never split across display
        lines.

        A trailing newline is deferred by one token: a model that ends its
        stream with "\\n" would otherwise leave the cursor on an empty row,
        visible as a blank line at the box's end. The deferred newline is
        real content as soon as more text follows (a paragraph break), so it
        is flushed then; only at finish_stream() is a still-pending one
        dropped.
        """
        if self._current_kind is None or not text:
            return
        if text.endswith("\n"):
            # Hold back the final newline: only real content if more text
            # follows on a later token. (Earlier newlines in this chunk are
            # paragraph breaks and stream normally.)
            pending = self._deferred_nl + text[:-1]
            self._deferred_nl = "\n"
        else:
            pending = self._deferred_nl + text
            self._deferred_nl = ""
        if pending:
            self.win.print_wrapped(pending)

    def finish_stream(self):
        """Close the current streaming box: flush held text, restore colours.

        A still-deferred trailing newline is dropped on purpose — at stream
        end it terminates the last line rather than starting a blank one.
        """
        if self._current_kind is None:
            return
        self.win.finish_wrapped()
        self._deferred_nl = ""
        self._current_kind = None
        prev = getattr(self, "_prev_colours", (None, None))
        self.win.draw_colour, self.win.clear_colour = prev

    def active_stream_kind(self):
        """The kind of the open streaming box, or None."""
        return self._current_kind
