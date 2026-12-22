#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_stall_watchdog.py — verify the AI-request stall watchdog, headless.

Binds the REAL Superhermes watchdog methods onto a minimal stub (same pattern
as test_director_integration.py). Covers:
  1. silence beyond AI_STALL_SECONDS -> ONE diagnostic with socket state;
     a second tick does NOT re-report (one-shot per stalled request);
  2. _note_ai_signal resets the latch (recovered activity -> a NEW stall is
     reported again);
  3. no request in flight / no signal recorded -> nothing happens;
  4. silence under the threshold -> nothing happens.

Run:  .venv/bin/python frontend/tests/test_stall_watchdog.py
"""

from __future__ import annotations

import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import superhermes                       # noqa: E402  (headless-safe import)
from box_display import LineKind          # noqa: E402

SH = superhermes.Superhermes


class _FakeBox:
    def __init__(self):
        self.rendered = []
    def print_text_box(self, kind, text, duration=None):
        self.rendered.append((kind, text))


class _Stub:
    """Only the attributes the watchdog methods touch."""
    def __init__(self):
        self.box = _FakeBox()
        self.agent_streaming = False
        self._ai_last_signal = None
        self._ai_stall_reported = False
        self.ai_phase = None
        self.ai_headers_parsed = False
        self.ai_buffer = b""
        self.ai_sock = None
    # Bind the REAL superhermes methods (no re-implementation).
    def __getattr__(self, name):
        meth = getattr(SH, name)
        if callable(meth):
            bound = meth.__get__(self)
            object.__setattr__(self, name, bound)
            return bound
        raise AttributeError(name)


def _simulate_silence(app, seconds):
    """Backdate the last-signal timestamp to simulate `seconds` of silence."""
    app._ai_last_signal = time.monotonic() - seconds


def test_stall_reports_once_with_state():
    app = _Stub()
    app.agent_streaming = True
    app.ai_phase = "connected"
    app.ai_headers_parsed = True
    app.ai_buffer = b"partial sse data"
    _simulate_silence(app, superhermes.AI_STALL_SECONDS + 5)

    app._check_ai_stall()
    assert len(app.box.rendered) == 1, f"expected 1 diagnostic: {app.box.rendered}"
    kind, text = app.box.rendered[0]
    assert kind == LineKind.DIAGNOSTICS, f"rendered as {kind}"
    assert "No data from the server" in text, text
    assert "phase=connected" in text, text
    assert "headers_parsed=True" in text, text
    assert f"body_bytes={len(app.ai_buffer)}" in text, text

    # Second tick: one-shot per stalled request — no re-report.
    _simulate_silence(app, superhermes.AI_STALL_SECONDS + 10)
    app._check_ai_stall()
    assert len(app.box.rendered) == 1, f"re-reported on second tick: {app.box.rendered}"
    print("PASS: stall -> one diagnostic with socket state, not re-reported")


def test_signal_resets_latch():
    app = _Stub()
    app.agent_streaming = True
    app.ai_phase = "connected"
    _simulate_silence(app, superhermes.AI_STALL_SECONDS + 5)
    app._check_ai_stall()
    assert len(app.box.rendered) == 1

    # Activity arrives: latch resets, timer restarts.
    app._note_ai_signal()
    assert app._ai_stall_reported is False, "latch not reset by signal"
    _simulate_silence(app, superhermes.AI_STALL_SECONDS + 5)
    app._check_ai_stall()
    assert len(app.box.rendered) == 2, f"new stall after recovery not reported: {app.box.rendered}"
    print("PASS: signal resets the latch (new stall reported again)")


def test_no_request_in_flight_is_silent():
    app = _Stub()
    app.agent_streaming = False          # no request
    app._ai_last_signal = time.monotonic() - 999
    app._check_ai_stall()
    assert not app.box.rendered, f"watchdog fired with no request: {app.box.rendered}"

    # Request in flight but watchdog never started (no signal recorded).
    app.agent_streaming = True
    app._ai_last_signal = None
    app._check_ai_stall()
    assert not app.box.rendered, f"watchdog fired without a started timer: {app.box.rendered}"
    print("PASS: no request / no timer -> silent")


def test_silence_under_threshold_is_silent():
    app = _Stub()
    app.agent_streaming = True
    app.ai_phase = "connecting"          # e.g. slow connect, still legitimate
    _simulate_silence(app, superhermes.AI_STALL_SECONDS - 5)
    app._check_ai_stall()
    assert not app.box.rendered, f"watchdog fired under threshold: {app.box.rendered}"
    print("PASS: silence under AI_STALL_SECONDS -> silent")


def test_socket_probe_is_best_effort():
    """A dead/probed socket must never raise out of the diagnostic path."""
    class _DeadSock:
        def getsockname(self):
            raise OSError("dead socket")
    app = _Stub()
    app.agent_streaming = True
    app.ai_phase = "connected"
    app.ai_sock = _DeadSock()
    _simulate_silence(app, superhermes.AI_STALL_SECONDS + 5)
    app._check_ai_stall()                # must not raise
    assert len(app.box.rendered) == 1, app.box.rendered
    assert "probe failed" in app.box.rendered[0][1], app.box.rendered[0][1]
    print("PASS: socket probe failure degrades gracefully")


def main():
    test_stall_reports_once_with_state()
    test_signal_resets_latch()
    test_no_request_in_flight_is_silent()
    test_silence_under_threshold_is_silent()
    test_socket_probe_is_best_effort()
    print("\nAll stall-watchdog tests passed (real superhermes methods).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())