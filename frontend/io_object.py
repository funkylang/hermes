#!/usr/bin/env python3
"""io_object.py — Unified I/O object for the Superhermes frontend.

Implements the Funky io-object pattern in Python: all I/O state lives in one
explicit value, async functions take it as first arg and return updated version,
and syscalls happen ONLY inside get_events().

Design principles:
- Everything goes through the io object (stdin, stdout, sockets, pipes)
- Nothing blocks at call sites - work is buffered
- get_events() is the single point where select/read/write/close syscalls occur
- Application state is separate from I/O state
"""

from __future__ import annotations

import os
import select
import socket
import sys
import termios
import tty


# ── Standard file descriptor IDs (symbolic names) ──────────────────────────

STDIN = "stdin"          # Keyboard input
STDOUT = "stdout"        # Terminal output
STDERR = "stderr"        # Error messages


# ── Raw fd numbers ──────────────────────────────────────────────────────────

STDIN_FD = 0
STDOUT_FD = 1
STDERR_FD = 2


class IoObject:
    """Single value holding ALL I/O state.
    
    This is the Python equivalent of Funky's std_types::io.
    It tracks file descriptors, pending operations, handlers, and context data.
    """
    
    def __init__(self):
        # File descriptors: fd_id -> fd number or file object
        self.fds: dict[str, int] = {}
        
        # Read registrations: (fd_id, handler_fn) tuples
        self.read_jobs: list[tuple[str, callable]] = []
        
        # Write queues: fd_id -> [data_chunks] (buffered, flushed by get_events)
        self.write_jobs: dict[str, list[bytes]] = {}
        
        # Close requests: [fd_id]
        self.close_jobs: list[str] = []
        
        # Event handlers: (fd_id, event_type) -> handler_fn
        self.handlers: dict[tuple[str, str], callable] = {}
        
        # Per-fd context data (protocol state, buffers, etc.)
        self.contexts: dict[str, dict] = {}
        
        # Exit flag (set by exit_program)
        self.exit_code: int | None = None
        
        # Cleanup hooks for shutdown
        self.finalizers: list[callable] = []
    
    def get_read_handler(self, fd_id: str) -> callable | None:
        """Get the read handler for a specific fd."""
        for fid, handler in self.read_jobs:
            if fid == fd_id:
                return handler
        return None
    
    def __repr__(self):
        status = f"exit={self.exit_code}" if self.exit_code is not None else "active"
        return (f"<IoObject {status}, {len(self.fds)} fds, "
                f"{len(self.read_jobs)} reads, "
                f"{sum(len(v) for v in self.write_jobs.values())} writes>")


# ── Pure functions (buffer work, NO syscalls) ──────────────────────────────


def _clone(io: IoObject) -> IoObject:
    """Clone the io object (shallow copy of state)."""
    new_io = IoObject()
    new_io.fds = dict(io.fds)
    new_io.read_jobs = list(io.read_jobs)
    new_io.write_jobs = {k: list(v) for k, v in io.write_jobs.items()}
    new_io.close_jobs = list(io.close_jobs)
    new_io.handlers = dict(io.handlers)
    new_io.contexts = dict(io.contexts)
    new_io.exit_code = io.exit_code
    new_io.finalizers = list(io.finalizers)
    return new_io


def start_reading(io: IoObject, fd_id: str, handler: callable) -> IoObject:
    """Register an fd for read events. Buffers the job only (no syscall).
    
    The handler is called with (io, fd_id, data) when data is available.
    It should return a list of event tuples or None.
    """
    new_io = _clone(io)
    new_io.read_jobs.append((fd_id, handler))
    return new_io


def write(io: IoObject, fd_id: str, data: str | bytes) -> IoObject:
    """Queue data to write. No syscall - flushed in get_events().
    
    Data can be str (auto-encoded to UTF-8) or bytes.
    """
    new_io = _clone(io)
    if isinstance(data, str):
        data = data.encode('utf-8')
    
    if fd_id not in new_io.write_jobs:
        new_io.write_jobs[fd_id] = []
    new_io.write_jobs[fd_id].append(data)
    return new_io


def close(io: IoObject, fd_id: str) -> IoObject:
    """Queue a close operation. get_events performs the actual syscall."""
    new_io = _clone(io)
    new_io.close_jobs.append(fd_id)
    return new_io


def set_context(io: IoObject, fd_id: str, context: dict) -> IoObject:
    """Store context data on an fd (protocol state, buffers, etc.)."""
    new_io = _clone(io)
    new_io.contexts[fd_id] = context
    return new_io


def register_handler(io: IoObject, fd_id: str, event_type: str, 
                     handler_fn: callable) -> IoObject:
    """Register a handler for a specific event type on an fd."""
    new_io = _clone(io)
    new_io.handlers[(fd_id, event_type)] = handler_fn
    return new_io


def exit_program(io: IoObject, code: int = 0) -> IoObject:
    """Request clean shutdown. Next get_events will run finalizers and return None."""
    new_io = _clone(io)
    new_io.exit_code = code
    return new_io


# ── Terminal I/O setup ─────────────────────────────────────────────────────


def setup_terminal_io(io: IoObject, termios_state: list | None = None) -> IoObject:
    """Register terminal fds with the io object.
    
    Args:
        io: The io object to update
        termios_state: Saved terminal state (from termios.tcgetattr) for restoration
    
    Returns:
        Updated io object with stdout/stderr registered
    """
    new_io = _clone(io)
    
    # Register terminal fds
    new_io.fds[STDOUT] = STDOUT_FD
    new_io.fds[STDERR] = STDERR_FD
    
    # If we have saved termios state, register a finalizer to restore it
    if termios_state is not None:
        def _restore_terminal():
            try:
                tty.settermios(STDIN_FD, termios_state)
            except Exception as e:
                sys.stderr.write(f"\n[io] Terminal restore error: {e}\n")
        
        new_io.finalizers.append(_restore_terminal)
    
    return new_io


# ── get_events: THE ONLY place syscalls happen ─────────────────────────────


def get_events(io: IoObject, timeout: float = 0.05) -> tuple[IoObject | None, list]:
    """Run one event loop cycle.
    
    This is the ONLY function that performs syscalls:
    - select.select() to wait for fd readiness (stdin + all read-registered fds)
    - os.read() / os.recv() on ready fds
    - os.write() for pending write jobs  
    - os.close() for close jobs
    
    Args:
        io: The current io object state
        timeout: Max seconds to wait for events (0.05 = 50ms, prevents busy loop)
    
    Returns:
        (new_io, events) where:
        - new_io is None if exiting (finalizers ran), else updated io object
        - events is a list of tuples: (event_type, fd_id, data)
    
    Common event types:
        ("KEY", "stdin", key_data)       - keyboard input
        ("READ", fd_id, data_bytes)      - data available on an fd
        ("CLOSED", fd_id, None)          - peer closed connection
        ("CONNECT", fd_id, None)         - connection established
        ("CONNECT_FAILED", fd_id, error) - connection refused/failed
    """
    
    # Check exit flag (attempt_exit pattern from Funky)
    if io.exit_code is not None:
        _run_finalizers(io)
        return None, []
    
    new_io = _clone(io)
    events: list[tuple[str, str, any]] = []
    
    # ── Execute write jobs (drain queues) ──────────────────────────────
    
    for fd_id in list(new_io.write_jobs.keys()):
        chunks = new_io.write_jobs[fd_id]
        if not chunks:
            continue
        
        fd_num = new_io.fds.get(fd_id)
        if fd_num is None:
            # fd not registered - skip (or log error)
            new_io.write_jobs.pop(fd_id, None)
            continue
        
        # Concatenate all chunks for this fd
        data = b"".join(chunks)
        
        try:
            written = os.write(fd_num, data)
            # Remove written portion from queue
            if written < len(data):
                new_io.write_jobs[fd_id] = [data[written:]]
            else:
                new_io.write_jobs.pop(fd_id, None)
        except (BlockingIOError, OSError):
            # Keep in queue for next cycle
            pass
    
    # ── Execute close jobs ─────────────────────────────────────────────
    
    for fd_id in new_io.close_jobs:
        try:
            fd_num = new_io.fds.get(fd_id)
            if fd_num is not None:
                os.close(fd_num)
                del new_io.fds[fd_id]
        except OSError as e:
            # Log but continue (best-effort cleanup)
            pass
    new_io.close_jobs = []
    
    # ── Build select() fd list ─────────────────────────────────────────
    
    fds_to_check = [STDIN_FD]  # Always watch stdin
    
    # Fds to check for readability
    read_fds = list(fds_to_check)
    
    # Fds currently connecting (need to watch for writability)
    write_fds = []
    
    for fd_id, _handler in new_io.read_jobs:
        fd_num = new_io.fds.get(fd_id)
        if fd_num is None or fd_num == STDIN_FD:
            continue
        
        # Check if this fd is currently connecting
        ctx = new_io.contexts.get(fd_id, {})
        if ctx.get("phase") == "connecting":
            write_fds.append(fd_num)  # Watch writability for connect completion
        else:
            read_fds.append(fd_num)  # Watch readability for data
    
    # ── Wait for readiness ─────────────────────────────────────────────
    
    try:
        ready_read, ready_write, _ = select.select(read_fds, write_fds, [], timeout)
    except (select.error, OSError) as e:
        # EINTR - interrupted by signal, just continue
        import errno
        if hasattr(e, 'errno') and e.errno == errno.EINTR:
            return new_io, events
        raise
    
    # Combine ready lists for processing (write-ready during connect = connected)
    all_ready_read = set(ready_read) | set(ready_write)
    
    # ── Process terminal input (stdin) ─────────────────────────────────
    
    if STDIN_FD in all_ready_read:
        try:
            data = os.read(STDIN_FD, 1024).decode('utf-8', errors='replace')
            events.append(("KEY", "stdin", data))
        except OSError as e:
            # Handle EINTR and other read errors gracefully
            import errno
            if not (hasattr(e, 'errno') and e.errno == errno.EAGAIN):
                sys.stderr.write(f"[io] Stdin read error: {e}\n")
    
    # ── Process network/fd reads ───────────────────────────────────────
    
    for fd in all_ready_read:
        if fd == STDIN_FD:
            continue  # Already handled above
        
        # Find which fd_id this is
        fd_id = _find_fd_id(new_io, fd)
        if fd_id is None:
            continue
        
        handler = new_io.get_read_handler(fd_id)
        if not handler:
            continue
        
        # Get the socket object from context
        ctx = new_io.contexts.get(fd_id, {})
        sock = ctx.get("sock")
        
        try:
            # Special case: if this socket is connecting, check SO_ERROR first
            if sock is not None and ctx.get("phase") == "connecting":
                err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                if err == 0:
                    # Connected successfully! Call handler to finalize
                    handler_events = handler(new_io, fd_id, None)
                    if handler_events:
                        events.extend(handler_events)
                elif err != 0:
                    # Connection failed - call handler to emit error
                    handler_events = handler(new_io, fd_id, None)
                    if handler_events:
                        events.extend(handler_events)
                continue  # Don't try to recv yet
            
            # Normal case: socket is connected, try to read data
            
            if sock is not None:
                data = sock.recv(65536)
            else:
                data = os.read(fd, 65536)
            
            if data:
                handler_events = handler(new_io, fd_id, data)
                if handler_events:
                    events.extend(handler_events)
            else:
                # Empty data means connection closed by peer
                events.append(("CLOSED", fd_id, None))
                
        except (BlockingIOError, OSError):
            pass  # EWOULDBLOCK - shouldn't happen if select said ready
        except Exception as e:
            # Catch any other exceptions to prevent silent failures
            sys.stderr.write(f"[error] Unexpected exception: {type(e).__name__}: {e}\n")
            import traceback
            traceback.print_exc(file=sys.stderr)
    
    return new_io, events


def _run_finalizers(io: IoObject) -> None:
    """Run all cleanup hooks (terminal restore, etc.)."""
    for cleanup in io.finalizers:
        try:
            cleanup()
        except Exception as e:
            sys.stderr.write(f"[io] Finalizer error: {e}\n")


def _find_fd_id(io: IoObject, fd_num: int) -> str | None:
    """Reverse lookup: fd number -> fd_id."""
    for fid, fnum in io.fds.items():
        if fnum == fd_num:
            return fid
    return None
