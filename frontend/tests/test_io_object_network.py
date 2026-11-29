#!/usr/bin/env python3
"""test_io_object_network.py — Non-blocking TCP connection via io-object.

Demonstrates the event-driven connection pattern from Funky:
- Connect initiated at call site (no blocking)
- Connection completion reported as CONNECT/CONNECT_FAILED event
- Data sent/received through io object write/read jobs

Uses a simple echo server for testing.
"""

from __future__ import annotations

import sys
import os
import socket
import select
import threading
import time

# Add frontend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from io_object import (
    IoObject,
    write,
    get_events,
    close,
    start_reading,
)


def start_echo_server():
    """Start a simple echo server in a thread. Returns (server_sock, port)."""
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(('127.0.0.1', 0))  # Random available port
    server_port = server_sock.getsockname()[1]
    server_sock.listen(5)
    
    def serve():
        while True:
            try:
                conn, _addr = server_sock.accept()
                
                # Wait for some data with a timeout
                conn.settimeout(2.0)
                try:
                    data = conn.recv(4096)
                    if not data:
                        conn.close()
                        continue
                    
                    # Echo back with prefix to prove we got it
                    conn.sendall(b"ACK:" + data)
                    time.sleep(0.1)  # Give client time to read
                    conn.close()
                except socket.timeout:
                    conn.close()
            except (ConnectionResetError, OSError):
                break
    
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return server_sock, server_port


def on_connect_progress(io: IoObject, fd_id: str, data=None) -> list[tuple[str, str, any]]:
    """Handle connection progress (called when socket is ready during connecting)."""
    events = []
    ctx = io.contexts.get(fd_id, {})
    sock = ctx.get("sock")
    
    if sock is None:
        return events
    
    # Check connection status via SO_ERROR
    err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
    
    if err == 0:
        # Connected! Update state and emit CONNECT event
        io.contexts[fd_id]["phase"] = "connected"
        
        # Remove the progress handler (no longer needed)
        io.read_jobs = [(fid, h) for fid, h in io.read_jobs if fid != fd_id]
        
        events.append(("CONNECT", fd_id, None))
    else:
        # Connection failed - clean up
        sock.close()
        del io.fds[fd_id]
        del io.contexts[fd_id]
        events.append(("CONNECT_FAILED", fd_id, str(err)))
    
    return events


def on_data_received(io: IoObject, fd_id: str, data: bytes) -> list[tuple[str, str, any]]:
    """Handle received data."""
    events = []
    
    # Get or create context with buffer
    if fd_id not in io.contexts:
        io.contexts[fd_id] = {"buffer": b""}
    elif "buffer" not in io.contexts[fd_id]:
        io.contexts[fd_id]["buffer"] = b""
    
    # Accumulate in context buffer
    io.contexts[fd_id]["buffer"] += data
    
    # Emit DATA_RECEIVED event with the actual bytes
    events.append(("DATA_RECEIVED", fd_id, data))
    return events


def main():
    """Test non-blocking TCP connection and echo exchange."""
    
    print("\n=== io_object network test ===\n", file=sys.stderr)
    
    # Start echo server
    server_sock, port = start_echo_server()
    sys.stderr.write(f"[setup] Echo server started on port {port}\n")
    
    # Create io object
    io = IoObject()
    
    try:
        # ── Initiate non-blocking connection ───────────────────────────
        
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        
        # Register in io object
        io.fds["echo_server"] = sock.fileno()
        io.contexts["echo_server"] = {
            "sock": sock,
            "phase": "connecting"
        }
        
        # Try to connect (non-blocking)
        try:
            sock.connect(('127.0.0.1', port))
            # Connected immediately (unlikely on localhost but possible)
            io.contexts["echo_server"]["phase"] = "connected"
            io, _ = get_events(io, timeout=0.01)  # Just to run any pending work
        except BlockingIOError:
            # Connection in progress - register handler to be notified
            io = start_reading(io, "echo_server", on_connect_progress)
        
        sys.stderr.write("[connect] Attempting non-blocking connection...\n")
        
        # ── Wait for both CONNECT and DATA_RECEIVED events ─────────────
        # IMPORTANT: Process ALL event types in each loop, since multiple
        # events can arrive in a single get_events() call!
        
        connected = False
        response_received = False
        received_data = b""
        
        for _attempt in range(40):  # Max 2 seconds (50ms * 40)
            io, events = get_events(io, timeout=0.05)
            
            if io is None:
                break
            
            for event_type, fd_id, data in events:
                # Handle CONNECT - setup connection and send message
                if event_type == "CONNECT" and not connected:
                    sys.stderr.write("[connect] ✓ Connected!\n")
                    connected = True
                    
                    # Register handler for incoming data
                    io = start_reading(io, "echo_server", on_data_received)
                    
                    # Send test message through io object
                    io = write(io, "echo_server", b"Hello, server!")
                    sys.stderr.write("[send] Queued 15 bytes for echo server\n")
                
                # Handle CONNECT_FAILED - report error
                elif event_type == "CONNECT_FAILED":
                    sys.stderr.write(f"[connect] ✗ Failed: {data}\n")
                
                # Handle DATA_RECEIVED - process response
                elif event_type == "DATA_RECEIVED":
                    sys.stderr.write(f"[data] Received {len(data)} bytes\n")
                    
                    received_data += data
                    
                    # Check for complete echo response (starts with ACK:)
                    if received_data.startswith(b"ACK:"):
                        response_received = True
        
        # Verify results
        assert connected, "Connection should have succeeded within 2 seconds"
        assert response_received, "Should have received echo response within 2 seconds"
        
        # Verify the echoed content
        sys.stderr.write(f"[verify] Response was: {received_data.decode()}\n")
        assert b"Hello, server!" in received_data, "Should contain original message"
        
        # ── Clean up ───────────────────────────────────────────────────
        
        io = close(io, "echo_server")
        io, _ = get_events(io, timeout=0.05)  # Execute the close
        
        sys.stderr.write("\n✓ All network tests passed!\n\n")
        return 0
    
    finally:
        server_sock.close()


if __name__ == "__main__":
    sys.exit(main())
