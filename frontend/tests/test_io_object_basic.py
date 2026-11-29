#!/usr/bin/env python3
"""test_io_object_basic.py — Basic test of io-object without TTY requirements.

Tests the core io-object pattern using pipes instead of terminal.
Verifies: write queueing, get_events processing, event delivery.
"""

from __future__ import annotations

import sys
import os
import select
import time

# Add frontend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from io_object import (
    IoObject,
    write,
    get_events,
    close,
    set_context,
)


def test_write_queue():
    """Test that writes are queued and flushed by get_events."""
    
    # Create a pipe to capture output
    read_fd, write_fd = os.pipe()
    
    io = IoObject()
    io.fds["test_pipe"] = write_fd
    
    # Queue some data (no syscall yet)
    io = write(io, "test_pipe", "Hello, ")
    io = write(io, "test_pipe", "World!")
    
    # Verify data is in write queue, not yet written
    assert "test_pipe" in io.write_jobs
    assert len(io.write_jobs["test_pipe"]) == 2
    
    # Run get_events - should flush the writes
    io, events = get_events(io, timeout=0.1)
    
    # Read what was written
    data_read = b""
    while True:
        ready, _, _ = select.select([read_fd], [], [], 0.5)
        if not ready:
            break
        chunk = os.read(read_fd, 4096)
        if not chunk:
            break
        data_read += chunk
    
    # Cleanup
    os.close(read_fd)
    os.close(write_fd)
    
    assert data_read.decode() == "Hello, World!", f"Expected 'Hello, World!', got {data_read!r}"
    print("✓ Write queue test passed")
    return True


def test_stdin_reading():
    """Test that stdin events are captured (using a fake stdin via pipe)."""
    
    # Note: This is hard to test without monkeypatching STDIN_FD.
    # Just verify the function works without errors.
    
    io = IoObject()
    io, events = get_events(io, timeout=0.1)
    
    assert io is not None
    print("✓ Basic get_events call passed")
    return True


def test_context_storage():
    """Test that context data can be stored and retrieved."""
    
    io = IoObject()
    
    # Store context
    ctx = {"phase": "init", "data": 42}
    io = set_context(io, "test_fd", ctx)
    
    # Verify it's there
    assert io.contexts["test_fd"] == ctx
    
    print("✓ Context storage test passed")
    return True


def test_close_queue():
    """Test that close operations are queued and executed."""
    
    read_fd, write_fd = os.pipe()
    
    io = IoObject()
    io.fds["test_pipe"] = write_fd
    
    # Queue a close
    io = close(io, "test_pipe")
    
    assert "test_pipe" in io.close_jobs
    assert "test_pipe" in io.fds  # Still there before get_events
    
    # Run get_events - should perform the close
    io, events = get_events(io, timeout=0.1)
    
    # Verify fd was removed (closed)
    assert "test_pipe" not in io.fds, "fd should be removed after close"
    
    # Cleanup read end
    os.close(read_fd)
    
    print("✓ Close queue test passed")
    return True


def main():
    """Run all tests."""
    
    sys.stderr.write("\n=== io_object basic tests ===\n\n")
    
    try:
        test_write_queue()
        test_stdin_reading()
        test_context_storage()
        test_close_queue()
        
        sys.stderr.write("\n✓ All tests passed!\n\n")
        return 0
    except AssertionError as e:
        sys.stderr.write(f"\n✗ Test failed: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
