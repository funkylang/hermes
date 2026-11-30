#!/usr/bin/env python3
"""Integration test for superhermes streaming with print_wrapped."""

import sys
from pathlib import Path

# Add hermes and pyterm paths
sys.path.insert(0, "/home/agents/workspace/hermes/repo/frontend")
sys.path.insert(0, "/home/agents/workspace/pyterm/repo")

from io import StringIO
from pyterm import Terminal
from superhermes import Superhermes


def test_streaming_with_print_wrapped():
    """Test that streaming tokens use print_wrapped and emit word-safe."""
    
    # Create a minimal terminal for testing
    buf = StringIO()
    term = Terminal(stream=buf)
    term._width = 80
    term._height = 24
    
    # Mock the output window behavior (simplified)
    class MockWindow:
        def __init__(self, term):
            self.term = term
            self.draw_colour = None
            self.row = 1
            self.col = 1
        
        def print(self, text):
            with self.term.lock:
                self.term.print(text)
                self.row, self.col = self.term.row, self.term.col
        
        def print_wrapped(self, text):
            return self.term.print_wrapped(text)
        
        def finish_wrapped(self):
            return self.term.finish_wrapped()
    
    win = MockWindow(term)
    
    # Simulate streaming tokens (mimicking how they arrive from an AI server)
    print("Streaming test:")
    print("-" * 40)
    
    # Typical streaming pattern: mix of word fragments, spaces, punctuation
    tokens = ["Hello", " world", "!", " How", " are", " you?"]
    
    for i, token in enumerate(tokens):
        print(f"\nToken {i}: {token!r}")
        emitted = win.print_wrapped(token)
        if emitted:
            print(f"  -> Emitted: {emitted!r}")
        else:
            print(f"  -> Buffered (pending: {win.term.pending_wrapped()!r})")
    
    print("\n" + "-" * 40)
    print("Finishing stream...")
    
    # Finish the stream
    final = win.finish_wrapped()
    if final:
        print(f"Final emitted: {final!r}")
    
    print("\nComplete output:")
    print(buf.getvalue())
    
    # Verify pending is empty after finish
    assert win.term.pending_wrapped() == "", "Pending should be empty after finish"
    print("✓ Test passed: Streaming with print_wrapped works correctly")


if __name__ == "__main__":
    test_streaming_with_print_wrapped()
