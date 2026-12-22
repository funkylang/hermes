#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_command_guard.py — superhermes slash-command guard rail, headless.

Verifies the REAL on_submit() against a minimal stub (same pattern as
test_director_integration.py): known commands still dispatch, unknown "/..."
tokens render an ERROR box and are NEVER sent/persisted/queued (the failure
mode that let "/pi" reach the model as prose), path-like text is not treated
as a command, and plain text still submits normally.

Run:  .venv/bin/python frontend/tests/test_command_guard.py
"""

from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import superhermes                       # noqa: E402  (headless-safe import)
from box_display import LineKind          # noqa: E402

SH = superhermes.Superhermes


class _FakeBox:
    """Captures print_text_box instead of rendering to a terminal."""
    def __init__(self):
        self.rendered = []
    def print_text_box(self, kind, text, duration=None):
        self.rendered.append((kind, text))


class _Stub:
    """Only the attributes on_submit touches; side-effecting methods record."""
    def __init__(self):
        self.box = _FakeBox()
        self.exiting = False
        self.agent_streaming = False
        self.pending_tool_round = False
        self.queued_messages = []
        self.sent = []
        self.persisted = []
        self.user_printed = []
        # Presence state (annotation-3): on_submit's ordinary-text path calls
        # announce_presence, which needs these. director_script="" makes the
        # presence write a silent no-op (no Director configured) — these tests
        # are about command dispatch, not presence mechanics (which have their
        # own suite in test_director_integration.py).
        self.director_script = ""
        self.presence_mode = "present"
        self._presence_since = None
        self._presence_diag_shown = False
        self._status_phase = "ready"
    def start_ai_request(self, text):
        self.sent.append(text)
    def _persist_message(self, role, text):
        self.persisted.append((role, text))
    def print_user_message(self, text):
        self.user_printed.append(text)
    def _register_ai_socket(self):
        pass
    def draw_status(self, text):
        pass
    def draw_status_with_presence(self, phase_text):
        pass
    # Bind the REAL superhermes methods (no re-implementation).
    def __getattr__(self, name):
        meth = getattr(SH, name)
        if callable(meth):
            bound = meth.__get__(self)
            object.__setattr__(self, name, bound)
            return bound
        raise AttributeError(name)


def test_known_command_still_dispatches():
    app = _Stub()
    app.on_submit("/quit")
    assert app.exiting is True, "/quit did not set exiting"
    assert not app.box.rendered and not app.sent, "unexpected side effects"
    print("PASS: known command /quit still dispatches")


def test_help_lists_supported_commands():
    app = _Stub()
    app.on_submit("/help")
    assert len(app.box.rendered) == 1, app.box.rendered
    kind, text = app.box.rendered[0]
    assert kind == LineKind.PROCESS, f"help rendered as {kind}"
    for cmd in superhermes.SUPPORTED_COMMANDS:
        assert cmd in text, f"/help missing {cmd}: {text!r}"
    assert not app.sent and not app.persisted, "help leaked into the model path"
    print("PASS: /help lists every supported command")


def test_unknown_command_is_guarded():
    # "/model" exists in the CLI but is not ported to the TUI — the guard must
    # catch it instead of letting it reach the model as prose (the original
    # live failure that motivated the guard).
    app = _Stub()
    app.on_submit("/model")
    assert not app.sent, f"unknown command was SENT to the model: {app.sent}"
    assert not app.persisted, f"unknown command was persisted: {app.persisted}"
    assert not app.queued_messages, f"unknown command was queued: {app.queued_messages}"
    assert not app.user_printed, f"unknown command was shown as user input: {app.user_printed}"
    assert len(app.box.rendered) == 1, app.box.rendered
    kind, text = app.box.rendered[0]
    assert kind == LineKind.ERROR, f"guard rendered as {kind}, expected ERROR"
    assert "Unknown command /model" in text and "nothing was sent" in text, text
    assert "Type /help for the full list." in text, text
    # No close match for "/model" -> no did-you-mean noise.
    assert "Did you mean" not in text, text
    print("PASS: unknown command guarded (ERROR box, nothing sent/persisted/queued)")


def test_guard_fires_before_queuing():
    # Even mid-turn the guard rejects instead of queueing the token.
    app = _Stub()
    app.agent_streaming = True
    app.on_submit("/model")
    assert not app.queued_messages, f"guarded command was queued: {app.queued_messages}"
    assert app.box.rendered and app.box.rendered[0][0] == LineKind.ERROR
    print("PASS: guard fires before the in-flight queue path")


def test_did_you_mean_suggestion():
    app = _Stub()
    app.on_submit("/sto")           # near-miss of /stop (difflib cutoff 0.6)
    kind, text = app.box.rendered[0]
    assert kind == LineKind.ERROR and "Did you mean /stop?" in text, text
    assert not app.sent
    print("PASS: near-miss gets a did-you-mean hint")


def test_path_like_text_is_not_a_command():
    # cli._looks_like_slash_command semantics: a first word with a further
    # "/" is a path, not a command — it must still submit normally.
    app = _Stub()
    text = "/home/fortuna/notes.md summarise this"
    app.on_submit(text)
    assert app.sent == [text], f"path-like text not submitted: {app.sent}"
    assert app.persisted == [("user", text)], app.persisted
    assert not app.box.rendered, f"path-like text was guarded: {app.box.rendered}"
    print("PASS: path-like '/a/b.md ...' submits as normal text")


def test_plain_text_still_submits():
    app = _Stub()
    app.on_submit("hello there")
    assert app.sent == ["hello there"], app.sent
    assert app.persisted == [("user", "hello there")], app.persisted
    assert app.user_printed == ["hello there"]
    print("PASS: plain text submits normally")


def test_looks_like_slash_command_predicate():
    f = superhermes.looks_like_slash_command
    assert f("/help") is True
    assert f("/stop now") is True        # first word is a clean command token
    assert f("/Users/x/file.md") is False  # path: further "/" in first word
    assert f("hello /world") is False    # does not start with "/"
    assert f("") is False
    print("PASS: slash-command predicate mirrors cli.py semantics")


def test_director_injection_renders_director_label():
    # Director-injected text is NOT the human speaking: it renders under the
    # Director label, while persistence/sending stay exactly like user input.
    app = _Stub()
    app.on_submit("continue working", director_injected=True)
    assert app.box.rendered == [(LineKind.DIRECTOR, "continue working")], \
        app.box.rendered
    assert app.user_printed == [], "injection was labeled as user input"
    assert app.sent == ["continue working"], app.sent
    assert app.persisted == [("user", "continue working")], app.persisted
    print("PASS: Director injection renders under the Director label")


def test_queued_director_keeps_label_on_flush():
    # Mid-turn injections keep their origin through the queue: the tuple
    # (text, from_director) decides the label at flush time.
    app = _Stub()
    app.agent_streaming = True
    app.on_submit("director says on", director_injected=True)
    app.on_submit("human says hi")
    assert app.queued_messages == [("director says on", True),
                                   ("human says hi", False)], app.queued_messages
    app.agent_streaming = False
    app._flush_queued_message()
    assert app.box.rendered == [(LineKind.DIRECTOR, "director says on")], \
        app.box.rendered
    assert app.user_printed == [], "flush mislabeled the injection"
    assert app.sent == ["director says on"], app.sent
    # Second flush: the human message still renders as user input.
    app._flush_queued_message()
    assert app.user_printed == ["human says hi"], app.user_printed
    assert app.sent == ["director says on", "human says hi"], app.sent
    print("PASS: queued Director injection keeps its label after flush")


def main():
    test_known_command_still_dispatches()
    test_help_lists_supported_commands()
    test_unknown_command_is_guarded()
    test_guard_fires_before_queuing()
    test_did_you_mean_suggestion()
    test_path_like_text_is_not_a_command()
    test_plain_text_still_submits()
    test_looks_like_slash_command_predicate()
    test_director_injection_renders_director_label()
    test_queued_director_keeps_label_on_flush()
    print("\nAll command-guard tests passed (real superhermes on_submit).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())