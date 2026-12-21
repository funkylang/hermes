#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_director_integration.py — verify superhermes' Director-hook lifecycle
end-to-end WITHOUT a TTY.

superhermes imports cleanly headless (Terminal() is only built in __init__), so
we bind the REAL Superhermes director methods onto a minimal stub carrying just
the attributes they touch, plus a genuine IoObject. We then pump the real
get_events()/select() loop to prove: payload capture -> deferred spawn -> both
fds registered -> non-blocking drain per channel -> on close: diagnostics box
(stderr) + stdout routed through on_submit as user input (exit-0 gate). No
logic is re-implemented here; every method under test is superhermes' own.

The stub records on_submit calls instead of running the real submit path —
that boundary ("stdout was treated exactly like user input") is what this test
asserts; the submit path itself is ordinary superhermes behaviour.

Run:  .venv/bin/python frontend/tests/test_director_integration.py
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import superhermes                       # noqa: E402  (headless-safe import)
from io_object import IoObject, get_events   # noqa: E402
from box_display import LineKind          # noqa: E402

SH = superhermes.Superhermes


class _FakeBox:
    """Captures print_text_box instead of rendering to a terminal."""
    def __init__(self):
        self.rendered = []
    def print_text_box(self, kind, text, duration=None):
        self.rendered.append((kind, text))


class _Stub:
    """Minimal stand-in exposing only the attributes the director methods use."""
    def __init__(self, script):
        self.director_script = script
        self.pending_director_hook = None
        self.director_hooks = {}
        self.director_fd_roles = {}
        self._director_seq = 0
        self.io_obj = IoObject()
        self.box = _FakeBox()
        # Records what the director's stdout was routed to as user input.
        self.submitted = []
        # payload-capture inputs
        self.session_id = "test-session"
        self.messages = [{"role": "user", "content": "hi"}]
        self._assistant_buffer = "the response text"
        self._tool_calls_buf = []
    def on_submit(self, text, director_injected=False):
        # Boundary recorder: the real on_submit parses slash commands and
        # sends; here we only prove stdout ARRIVES as user input — with its
        # Director-origin flag intact.
        self.submitted.append((text, director_injected))
    # Bind the REAL superhermes methods (no re-implementation).
    def __getattr__(self, name):
        meth = getattr(SH, name)
        if callable(meth):
            bound = meth.__get__(self)
            object.__setattr__(self, name, bound)
            return bound
        raise AttributeError(name)


def _pump(io_obj, app, timeout=3.0):
    """Run the real get_events/select loop until all director children reaped."""
    deadline = time.time() + timeout
    while app.director_hooks and time.time() < deadline:
        io_obj, events = get_events(io_obj, timeout=0.05)
        if io_obj is None:
            break
        app.io_obj = io_obj          # sync, exactly as run() does
        for event_type, fd_id, data in events:
            if event_type == "CLOSED" and fd_id in app.director_fd_roles:
                app._on_director_fd_closed(io_obj, fd_id)
    return io_obj


def _make_stub_script(td, body):
    stub = os.path.join(td, "stub_director.sh")
    with open(stub, "w") as f:
        f.write("#!/bin/sh\n" + body)
    os.chmod(stub, os.stat(stub).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return stub


def test_lifecycle_stdout_becomes_user_input():
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td,
                                 'echo "continue working"\n'
                                 'echo "diagnostic line" >&2\n'
                                 'exit 0\n')
        app = _Stub(stub)

        # 1. Payload capture (what _finish_agent_stream triggers).
        app._capture_director_payload()
        ph = app.pending_director_hook
        assert ph is not None, "payload not captured"
        assert ph["content"] == "the response text", f"content wrong: {ph['content']!r}"
        assert "session_id=test-session" in ph["metadata_block"], ph["metadata_block"]
        assert "finish_reason=stop" in ph["metadata_block"], ph["metadata_block"]
        print("PASS: payload capture (content + metadata session_id/finish_reason)")

        # 2. Deferred spawn (what run()'s AI_DONE handler triggers): BOTH
        #    channel fds registered, one record per spawn.
        app._maybe_spawn_director()
        assert app.pending_director_hook is None, "payload not consumed"
        assert len(app.director_hooks) == 1, f"expected 1 hook, got {len(app.director_hooks)}"
        hook_id = next(iter(app.director_hooks))
        for role in ("out", "err"):
            fd_id = f"{hook_id}-{role}"
            assert fd_id in app.io_obj.fds, f"{role} fd not registered with io_obj"
            assert any(r[0] == fd_id for r in app.io_obj.read_jobs), \
                f"{role} read job not registered"
        assert len(app.director_fd_roles) == 2, "expected 2 role mappings"
        print(f"PASS: deferred spawn (both fds of {hook_id} registered, payload consumed)")

        # 3. Pump the real select loop: drain per channel -> close -> decide.
        _pump(app.io_obj, app)
        assert not app.director_hooks, "director hook not reaped/cleared"
        # stdout (exit 0 + non-empty) was routed as USER INPUT ...
        assert app.submitted == [("continue working", True)], \
            f"stdout not routed through on_submit with origin flag: {app.submitted!r}"
        # ... and stderr rendered under the Diagnostics header, never as input.
        kinds = [k for k, _t in app.box.rendered]
        texts = "\n".join(t for _k, t in app.box.rendered)
        assert LineKind.DIAGNOSTICS in kinds, f"no DIAGNOSTICS box: {app.box.rendered}"
        assert "diagnostic line" in texts, f"stderr missing: {texts!r}"
        assert "continue working" not in texts, \
            f"stdout leaked into a box instead of on_submit: {texts!r}"
        print("PASS: drain -> stdout as user input + Diagnostics box (stderr) -> reap")


def test_nonzero_exit_keeps_human_in_control():
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td,
                                 'echo "this must NOT become input"\n'
                                 'echo "hook failed" >&2\n'
                                 'exit 1\n')
        app = _Stub(stub)
        app._capture_director_payload()
        app._maybe_spawn_director()
        _pump(app.io_obj, app)
        assert not app.director_hooks, "director hook not reaped/cleared"
        # Non-zero exit: stdout is NEVER submitted (old input_hook contract).
        assert app.submitted == [], f"stdout submitted despite exit 1: {app.submitted!r}"
        # Diagnostics still render.
        texts = "\n".join(t for k, t in app.box.rendered if k == LineKind.DIAGNOSTICS)
        assert "hook failed" in texts, f"diagnostics missing: {texts!r}"
        print("PASS: non-zero exit -> no user input, diagnostics still shown")


def test_empty_stdout_keeps_human_in_control():
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'exit 0\n')   # silent success: prompt human
        app = _Stub(stub)
        app._capture_director_payload()
        app._maybe_spawn_director()
        _pump(app.io_obj, app)
        assert not app.director_hooks, "director hook not reaped/cleared"
        assert app.submitted == [], f"empty stdout submitted: {app.submitted!r}"
        assert not app.box.rendered, f"unexpected boxes: {app.box.rendered}"
        print("PASS: exit 0 + empty stdout -> nothing happens (human in control)")


def main():
    test_lifecycle_stdout_becomes_user_input()
    test_nonzero_exit_keeps_human_in_control()
    test_empty_stdout_keeps_human_in_control()
    print("\nAll director INTEGRATION tests passed (real superhermes methods).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())