#!/usr/bin/env python3
"""chat_simple.py — Simple single-threaded chat program using io-object.

Uses the same layout as our earlier test programs:
- Output area: rows 1 through height-2 (message history)
- Input area: row height-1 (text input with ❯ prompt)
- Status bar: row height (program status)

Features:
- Raw terminal input (no echo, immediate key detection)
- RETURN to send message
- BACKSPACE to delete character
- Messages displayed in output area
- Clean shutdown via exit_program()

Run: python3 frontend/chat_simple.py
"""

from __future__ import annotations

import sys
import os
import termios
import tty

# Add frontend to path (chat_simple.py is now in tests/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from io_object import (
    IoObject,
    setup_terminal_io,
    get_events,
    write,
    exit_program,
)

# Terminal control codes
CLEAR_SCREEN = "\x1b[2J"
HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
CLEAR_LINE = "\x1b[2K"

# Get terminal dimensions (fallback to 80x24)
TERM_WIDTH = int(os.environ.get('COLUMNS', 80))
TERM_HEIGHT = int(os.environ.get('LINES', 24))


class ChatApp:
    """Chat application state and logic."""
    
    def __init__(self):
        # Input state
        self.input_text = ""
        
        # Message history (role, content) - most recent at end
        self.messages = []
        
        # Display scroll offset (how many lines back we're scrolled)
        self.scroll_offset = 0
        
    def handle_key(self, key: str) -> tuple[bool, bool]:
        """Handle a key press.
        
        Returns:
            (should_redraw, should_exit) - flags for what to do next
        """
        # Ctrl-C: exit
        if key == '\x03':
            return False, True
        
        # RETURN/ENTER: send message
        elif key in ('\r', '\n'):
            text = self.input_text.strip()
            if text:
                # Add user message to history
                self.messages.append(("user", text))
                
                # Simple echo response for demo (replace with real AI later)
                response = f"Echo: {text}"
                self.messages.append(("assistant", response))
                
                # Clear input
                self.input_text = ""
            
            return True, False  # Redraw UI
        
        # BACKSPACE: delete last character
        elif key in ('\x7f', '\x08'):
            if len(self.input_text) > 0:
                self.input_text = self.input_text[:-1]
            
            return True, False  # Redraw UI
        
        # Printable characters: add to input
        elif len(key) == 1 and key >= ' ':
            self.input_text += key
            
            return True, False  # Redraw UI
        
        else:
            # Ignore other keys (arrows, escape sequences, etc. for now)
            return False, False
    
    def get_input_line(self) -> str:
        """Get the text to display in the input area."""
        # Show cursor at end of input text
        return f"❯ {self.input_text}█"


def render_screen(app: ChatApp, io_obj: IoObject) -> IoObject:
    """Render the entire screen. Returns updated io object with write queued."""
    
    output = CLEAR_SCREEN
    
    # ── Output area (rows 1 through height-2) ─────────────────────────
    
    visible_lines = TERM_HEIGHT - 2  # Number of rows available for messages
    
    # Calculate which messages to show (most recent at bottom)
    total_messages = len(app.messages)
    if total_messages > visible_lines:
        # Show last N messages that fit on screen
        start_idx = total_messages - visible_lines
    else:
        start_idx = 0
    
    # Render each message line by line
    for i, (role, content) in enumerate(app.messages[start_idx:]):
        row_num = i + 1  # 1-indexed terminal row
        
        # Determine prefix and color
        if role == "user":
            prefix = "[You] "
            color_code = "\x1b[36m"      # Cyan
        else:
            prefix = "[AI] "
            color_code = "\x1b[95m"      # Bright Magenta
        
        reset_color = "\x1b[0m"
        
        # Move cursor to this row, column 1
        if i > 0:  # Not first line, need to position cursor
            output += f"\x1b[{row_num};1H"
        
        # Format the message (with simple wrapping for long lines)
        full_line = f"{color_code}{prefix}{reset_color}{content}"
        
        # Truncate or pad to terminal width
        display_width = len(prefix) + len(content)
        line_to_show = full_line[:TERM_WIDTH]
        
        output += line_to_show + "\r\n"
    
    # ── Input area (row height-1) ─────────────────────────────────────
    
    input_row = TERM_HEIGHT - 1
    
    # ALWAYS position cursor at input row
    output += f"\x1b[{input_row};1H"
    
    # Clear the input line and draw prompt + text + cursor
    input_display = app.get_input_line()
    output += CLEAR_LINE + input_display.ljust(TERM_WIDTH)[:TERM_WIDTH]
    
    # ── Status bar (row height) ────────────────────────────────────────
    
    # Position at status row
    output += f"\x1b[{TERM_HEIGHT};1H"
    
    status_text = "Chat | Ready"
    # Highlight the status bar (inverse video)
    output += CLEAR_LINE + "\x1b[7m" + status_text.ljust(TERM_WIDTH)[:TERM_WIDTH] + "\x1b[0m"
    
    return write(io_obj, "stdout", output)


def main():
    """Main chat application entry point."""
    
    # ── Setup terminal ─────────────────────────────────────────────────
    
    # Save original terminal state for restoration
    termios_state = termios.tcgetattr(0)
    
    # Set up raw mode (immediate key input, no echo)
    tty.setraw(0)
    
    # Create io object and register terminal fds
    io_obj = IoObject()
    io_obj = setup_terminal_io(io_obj, termios_state)
    
    # Hide cursor initially (we control it via the █ character)
    io_obj = write(io_obj, "stdout", HIDE_CURSOR)
    
    # Create chat application instance
    app = ChatApp()
    
    # ── Main event loop ────────────────────────────────────────────────
    
    try:
        # Initial screen render
        io_obj = render_screen(app, io_obj)
        
        while True:
            # Get events from the io object
            io_obj, events = get_events(io_obj, timeout=0.05)
            
            # Exit requested?
            if io_obj is None:
                break
            
            # Process keyboard events
            should_redraw = False
            should_exit = False
            
            for event_type, fd_id, data in events:
                if event_type == "KEY":
                    do_redraw, do_exit = app.handle_key(data)
                    should_redraw = should_redraw or do_redraw
                    should_exit = should_exit or do_exit
            
            # Request shutdown?
            if should_exit:
                io_obj = exit_program(io_obj, 0)
                
                # One more get_events to run finalizers and get None
                io_obj, _ = get_events(io_obj, timeout=0.01)
                break
            
            # Redraw if needed
            if should_redraw:
                io_obj = render_screen(app, io_obj)
    
    finally:
        # Show cursor before exiting (it might be hidden in the input area)
        try:
            sys.stderr.write(SHOW_CURSOR + "\n")
            sys.stderr.flush()
        except Exception:
            pass
        
        # Safety net for terminal restoration
        try:
            termios.tcsetattr(0, termios.TCSADRAIN, termios_state)
        except Exception:
            pass


if __name__ == "__main__":
    main()
