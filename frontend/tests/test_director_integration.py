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


# ── Presence / AFK (annotation-3 rulings) ─────────────────────────────────

class _PresenceStub(_Stub):
    """_Stub extended with the presence state + the hooks on_submit touches.

    Unlike _Stub (which records on_submit calls to prove stdout routing), this
    stub binds the REAL superhermes on_submit so the presence commands are
    dispatched for real — only the I/O edges (send/persist/render) are stubbed.
    """
    def __init__(self, script):
        super().__init__(script)
        self.presence_mode = "present"
        self._presence_since = None
        self._presence_diag_shown = False
        self._status_phase = "ready"
        # on_submit's ordinary-text path needs these (presence test only).
        self.agent_streaming = False
        self.pending_tool_round = False
        self.queued_messages = []
        self.messages = []
        self._captured_msg_count = 0
        self.status_draws = []
        # Bind the REAL on_submit (the stub's recorder must not shadow it).
        object.__setattr__(self, "on_submit",
                           superhermes.Superhermes.on_submit.__get__(self))
    def draw_status(self, text):
        self.status_draws.append(text)
    def _persist_message(self, role, text):
        pass
    def start_ai_request(self, text):
        pass
    def _register_ai_socket(self):
        pass
    def print_user_message(self, text):
        pass


def test_afk_command_swallows_and_announces():
    """/afk: calls The Director with mode=afk; the word NEVER reaches the agent."""
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'echo "presence: afk"\nexit 0\n')
        app = _PresenceStub(stub)
        # Bind the real announce_presence (it calls run_presence_command).
        SH.announce_presence.__get__(app)   # exists via __getattr__
        app.on_submit("/afk")
        assert app.presence_mode == "afk", f"mode not set: {app.presence_mode}"
        assert app._presence_since is not None, "AFK since-timestamp missing"
        # Ruling (c): swallowed — never rendered as a user message, never queued.
        assert not app.submitted, f"/afk leaked to the agent: {app.submitted!r}"
        assert app.queued_messages == [], "/afk queued"
    print("PASS: /afk announces absence + swallows the word (invisible to agent)")


def test_back_command_announces_presence():
    """/back: optional sugar — calls The Director with mode=present."""
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'echo "presence: present"\nexit 0\n')
        app = _PresenceStub(stub)
        app.presence_mode = "afk"           # start AFK, then come back
        app.on_submit("/back")
        assert app.presence_mode == "present", f"mode not restored: {app.presence_mode}"
        assert app._presence_since is None, "AFK timestamp not cleared"
        assert not app.submitted, f"/back leaked to the agent: {app.submitted!r}"
    print("PASS: /back announces presence (sugar over any-text rule)")


def test_ordinary_text_announces_presence_alongside_sending():
    """Ruling (b): ANY ordinary text sets presence=present AND reaches the agent."""
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'echo "presence: present"\nexit 0\n')
        app = _PresenceStub(stub)
        app.presence_mode = "afk"
        sent = []
        app.start_ai_request = lambda text: sent.append(text)
        app.on_submit("hey, you there?")
        assert app.presence_mode == "present", f"text did not restore presence: {app.presence_mode}"
        assert sent == ["hey, you there?"], f"text did not reach the agent: {sent!r}"
    print("PASS: ordinary text -> presence=present silently + message still sent")


def test_director_injected_text_does_not_flip_presence():
    """The agent cannot fake presence: Director-injected text never flips it."""
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'exit 0\n')   # would fail the write anyway
        app = _PresenceStub(stub)
        app.presence_mode = "afk"
        writes = []
        # Intercept at the MODULE level (announce_presence calls
        # director_hook.run_presence_command as a global lookup), proving no
        # Director call is made for injected text.
        import director_hook as dh
        real = dh.run_presence_command
        dh.run_presence_command = lambda *a, **k: (writes.append(a), (0, ""))[1]
        try:
            app.on_submit("continue working", director_injected=True)
        finally:
            dh.run_presence_command = real
        assert writes == [], f"Director presence call made for injected text: {writes!r}"
        assert app.presence_mode == "afk", "injected text flipped presence"
    print("PASS: Director-injected text never flips presence (waterproofing)")


def test_presence_failure_is_fail_open_and_one_shot():
    """A failing Director write: one diagnostic, input still flows, no retry-storm."""
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'echo "write failed" >&2\nexit 3\n')
        app = _PresenceStub(stub)
        sent = []
        app.start_ai_request = lambda text: sent.append(text)
        app.on_submit("hello")            # presence write fails (exit 3)
        # One diagnostic rendered ...
        diag = [t for k, t in app.box.rendered if k == LineKind.DIAGNOSTICS]
        assert len(diag) == 1, f"expected exactly 1 diagnostic, got {len(diag)}: {app.box.rendered!r}"
        assert "presence write failed" in diag[0], diag[0]
        # ... the mode is NOT updated (write failed), and the text still flows.
        assert app.presence_mode == "present", "failed write changed tracked mode"
        assert sent == ["hello"], f"input blocked by failed presence write: {sent!r}"
        # Second failure in the same streak: NO second diagnostic (one-shot).
        app.on_submit("again")
        diag = [t for k, t in app.box.rendered if k == LineKind.DIAGNOSTICS]
        assert len(diag) == 1, f"diagnostic repeated on failure streak: {len(diag)}"
    print("PASS: presence write failure -> one diagnostic, input flows, no retry-storm")


def test_status_text_shows_presence():
    """R6 display: status line carries present/AFK (+ since) alongside phase."""
    with tempfile.TemporaryDirectory() as td:
        stub = _make_stub_script(td, 'exit 0\n')
        app = _PresenceStub(stub)
        app._status_phase = "ready"
        assert "user: present" in app.status_text(), app.status_text()
        app.presence_mode = "afk"
        import datetime
        app._presence_since = datetime.datetime(2026, 12, 22, 14, 5)
        txt = app.status_text()
        assert "user: AFK since 14:05" in txt, txt
        assert txt.startswith("ready"), txt
    print("PASS: status text shows phase + user presence (AFK since HH:MM)")


def test_no_director_configured_is_silent_noop():
    """Without a Director script there is no presence fact: stay silent."""
    with tempfile.TemporaryDirectory() as td:
        app = _PresenceStub("")          # director_script = ""
        app.on_submit("/afk")
        assert not app.box.rendered, f"unexpected diagnostic without Director: {app.box.rendered!r}"
        assert app.presence_mode == "present", "mode changed without a Director"
    print("PASS: no Director configured -> silent no-op (tracked default stands)")


def main():
    test_lifecycle_stdout_becomes_user_input()
    test_nonzero_exit_keeps_human_in_control()
    test_empty_stdout_keeps_human_in_control()
    test_afk_command_swallows_and_announces()
    test_back_command_announces_presence()
    test_ordinary_text_announces_presence_alongside_sending()
    test_director_injected_text_does_not_flip_presence()
    test_presence_failure_is_fail_open_and_one_shot()
    test_status_text_shows_presence()
    test_no_director_configured_is_silent_noop()
    print("\nAll director INTEGRATION tests passed (real superhermes methods).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())