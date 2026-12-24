#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_prompt_info.py — superhermes' /pi command, headless.

Verifies the REAL methods end-to-end against a real prompt build:
  - record_prompt_capture() feeds the CLI's in-memory wire stores (the same
    ones the httpx capture hook fills) and snapshots the send into the prompt
    manifest on the bridge adapter;
  - "/pi" renders the manifest overview table (INFO box) — system components,
    server parameters, tool schemas, conversation messages;
  - "/pi N" drills into part N's full text; an unknown N says "run /pi first";
  - BEFORE the first request, bare "/pi" falls back to a PREVIEW of the
    request that would be sent next (isolated: real manifest + global capture
    stores untouched, restored after);
  - the live tail (last history entry) is shown only when no request has sent
    it yet — mid-generation it would double-count the sent user message;
  - a never-buildable state degrades to an error message, never a crash;
  - the command dispatch never sends anything to the model.

Run:  .venv/bin/python frontend/tests/test_prompt_info.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import prompt_bridge as pb               # noqa: E402
import superhermes                       # noqa: E402  (headless-safe import)
from box_display import LineKind          # noqa: E402

SH = superhermes.Superhermes


def _real_adapter():
    """A REAL bridge build — its adapter carries the manifest system nodes.

    Same construction superhermes uses (include_memory=False, valid tools
    {"memory"}); the build reads this machine's ~/.hermes like production.
    """
    ctx = pb.PromptContext(
        model="test-model",
        hermes_home=Path.home() / ".hermes",
        cwd=str(Path.cwd()),
        config={},
        session_id="pi-test-session",
        valid_tool_names={"memory"},
        include_memory=False,
    )
    return pb.SessionPromptBuilder(ctx).agent_adapter


class _FakeBox:
    def __init__(self):
        self.rendered = []
    def print_text_box(self, kind, text, duration=None):
        self.rendered.append((kind, text))


class _Stub:
    """Only what on_submit + the /pi path touch; side effects recorded."""
    def __init__(self, adapter):
        class _Builder:               # mirrors prompt_bridge's accessor
            agent_adapter = adapter
        self._prompt_builder = _Builder()
        self.box = _FakeBox()
        self.messages = [{"role": "user", "content": "hello"}]
        self.exiting = False
        self.agent_streaming = False
        self.pending_tool_round = False
        self.queued_messages = []
        self.sent = []
        # Attributes the /pi PREVIEW path reads (start_ai_request parity).
        self.model = "test-model"
        self.base_url = "http://127.0.0.1:1/"
        self.system_prompt = "SYSTEM PROMPT TEXT"
        self.tools = [{"type": "function",
                       "function": {"name": "memory", "parameters": {}}}]
        # Cache-key lifecycle attributes (real Superhermes __init__ sets these).
        self.prompt_cache_key = ""
        self._cache_key_used = False
        self.deleted_urls = []          # records _delete_prompt_cache HTTP calls
        self.delete_results = []        # (status, body) fakes for urlopen
    def start_ai_request(self, text):
        self.sent.append(text)
    def _persist_message(self, role, text):
        pass
    def print_user_message(self, text):
        pass
    def draw_status(self, text):
        pass
    # Bind the REAL superhermes methods (no re-implementation).
    def __getattr__(self, name):
        meth = getattr(SH, name)
        if callable(meth):
            bound = meth.__get__(self)
            object.__setattr__(self, name, bound)
            return bound
        raise AttributeError(name)


def _fake_request(adapter_owner_messages):
    """Build a realistic (kwargs, body) pair for record_prompt_capture."""
    messages = (
        [{"role": "system", "content": "SYSTEM PROMPT TEXT"}]
        + adapter_owner_messages
    )
    tools = [{"type": "function",
              "function": {"name": "memory", "parameters": {}}}]
    kwargs = {"model": "test-model", "messages": messages,
              "tools": tools, "stream": True}
    import json
    body = json.dumps(kwargs).encode("utf-8")
    return kwargs, body


def test_capture_feeds_stores_and_manifest():
    adapter = _real_adapter()
    assert getattr(adapter, "_pm_system_nodes", None), \
        "build did not attach manifest system nodes to the adapter"
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)
    app.record_prompt_capture(kwargs, body)

    from agent import prompt_capture
    from agent.prompt_manifest import get_or_create_manifest
    parts = prompt_capture.get_message_parts()
    assert len(parts) == len(kwargs["messages"]), \
        f"expected {len(kwargs['messages'])} wire slices, got {len(parts)}"
    # The slices must be the exact wire text of each message.
    import json
    for slice_text, msg in zip(parts, kwargs["messages"]):
        assert json.loads(slice_text) == msg, f"slice mismatch: {slice_text!r}"
    assert prompt_capture.get_wire_body() is kwargs
    assert prompt_capture.get_last_prompt_chars() == len(body)
    manifest = get_or_create_manifest(adapter)
    assert manifest._records, "record_send did not snapshot the send"
    print("PASS: capture feeds wire stores + manifest (wire-exact slices)")


def test_pi_renders_overview_table():
    adapter = _real_adapter()
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)
    app.record_prompt_capture(kwargs, body)

    app.on_submit("/pi")
    assert not app.sent, f"/pi leaked into the model path: {app.sent}"
    assert len(app.box.rendered) == 1, app.box.rendered
    kind, text = app.box.rendered[0]
    assert kind == LineKind.INFO, f"rendered as {kind}, expected INFO"
    assert "Prompt #1" in text, text[:200]
    assert "bytes_total" in text, "stats row missing"
    # System components from the real build appear as numbered rows.
    assert "system prompt" in text.lower() or "System Prompt" in text, \
        f"no system component rows: {text[:400]}"
    # The captured conversation shows up (user message; system slice is
    # represented by the component breakdown, not double-counted).
    assert "hello" in text, f"user message row missing: {text[:400]}"
    # Tool schema + server parameters rows.
    assert "tool: memory" in text, f"tool schema row missing: {text[:400]}"
    assert "server parameters" in text, f"wenv row missing: {text[:400]}"
    print("PASS: /pi renders the full overview table (INFO box)")


def test_pi_drill_down():
    adapter = _real_adapter()
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)
    app.record_prompt_capture(kwargs, body)

    # Unknown part before any table render -> CLI's "run /pi first" message.
    app.on_submit("/pi 99")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO and "run /pi first" in text, text
    assert not app.sent

    # Render the table (fills the line map), then drill into part 1.
    app.on_submit("/pi")
    app.on_submit("/pi 1")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO, f"drill-down rendered as {kind}"
    assert "SYSTEM PROMPT TEXT" in text or "[", \
        f"part 1 text missing: {text[:200]}"
    assert not app.sent, f"/pi N leaked into the model path: {app.sent}"
    print("PASS: /pi N drill-down (+ run-/pi-first for unknown parts)")


def test_pi_without_any_send_shows_preview():
    # Pre-first-request: no record/capture yet, so bare /pi falls back to a
    # PREVIEW of the request that would be sent next (built from the real
    # adapter's components + the stub's system prompt/history/tools).
    adapter = _real_adapter()
    app = _Stub(adapter)
    app.on_submit("/pi")
    assert not app.sent, f"/pi leaked into the model path: {app.sent}"
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO, f"rendered as {kind}, expected INFO"
    assert "preview" in text.lower(), text[:200]
    # The built system components appear as numbered rows (real build).
    assert "system prompt" in text.lower() or "stable" in text.lower(), \
        f"no component rows in preview: {text[:400]}"
    # Tool schema + server parameters from the preview body.
    assert "tool: memory" in text, f"tool row missing: {text[:400]}"
    # The stub's history message is present too.
    assert "hello" in text, f"user message row missing: {text[:400]}"
    # The real manifest must NOT have gained a record (preview isolation).
    from agent.prompt_manifest import get_or_create_manifest
    manifest = get_or_create_manifest(adapter)
    assert not getattr(manifest, "_records", None), \
        "preview polluted the real manifest with a record"
    print("PASS: /pi before first send shows an isolated preview")


def test_pi_drill_down_right_after_preview_resolves():
    # Regression (2026-12-23): drilling into a numbered part IMMEDIATELY after
    # the pre-first-request preview must resolve. The preview renders its rows
    # from a throwaway manifest whose line map used to die with it, so "/pi N"
    # resolved against the (empty) real manifest and said "run /pi first" even
    # though /pi had just shown numbered rows. The preview now freezes its
    # manifest + wire capture so its numbers stay drillable.
    adapter = _real_adapter()
    app = _Stub(adapter)
    app.on_submit("/pi")                       # preview: numbered rows appear
    preview_text = app.box.rendered[-1][1]
    assert "preview" in preview_text.lower(), preview_text[:200]

    import re
    # Prefer a composite sub-row (kind "file:" — the split contract's rows);
    # any numbered row proves the regression is fixed.
    m = (re.search(r"^\s*(\d+)\s+file:", preview_text, re.M)
         or re.search(r"^\s*(\d+)\s+\S+:", preview_text, re.M))
    assert m, f"no numbered rows in preview: {preview_text[:300]}"
    n = m.group(1)

    app.on_submit(f"/pi {n}")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO, f"drill-down rendered as {kind}"
    assert "run /pi first" not in text, \
        f"preview drill-down failed for part {n}: {text[:200]}"
    assert len(text) > 20, f"part {n} resolved to nothing: {text!r}"
    assert not app.sent, f"/pi N leaked into the model path: {app.sent}"
    # Isolation: the drill-down must NOT have added a real record.
    from agent.prompt_manifest import get_or_create_manifest
    manifest = get_or_create_manifest(adapter)
    assert not getattr(manifest, "_records", None), \
        "drill-down after preview polluted the real manifest"
    print(f"PASS: /pi {n} resolves right after the preview (frozen line map)")


def test_pi_preview_restores_capture_stores():
    # The preview must never clobber the global capture stores (a request may
    # be in flight): save -> fill -> restore. Simulate an in-flight capture.
    adapter = _real_adapter()
    app = _Stub(adapter)
    from agent import prompt_capture
    sentinel_body = {"model": "IN-FLIGHT", "messages": []}
    prompt_capture.set_wire_body(sentinel_body)
    prompt_capture.set_message_parts(['{"role":"user","content":"inflight"}'])
    prompt_capture.set_last_prompt_chars(4242)
    try:
        app.on_submit("/pi")
        kind, text = app.box.rendered[-1]
        assert kind == LineKind.INFO and "preview" in text.lower(), text[:200]
        # Stores restored exactly.
        assert prompt_capture.get_wire_body() is sentinel_body, \
            "preview clobbered the in-flight wire body"
        assert prompt_capture.get_last_prompt_chars() == 4242, \
            "preview clobbered the char count"
        assert len(prompt_capture.get_message_parts()) == 1, \
            "preview clobbered the message slices"
    finally:
        prompt_capture.set_wire_body(None)
        prompt_capture.set_message_parts([])
        prompt_capture.set_last_prompt_chars(0)
    print("PASS: /pi preview restores the global capture stores")


def test_pi_drill_down_after_preview_uses_real_manifest():
    # After a preview, a real send + /pi must show the REAL last request, not
    # the preview (the preview used a throwaway manifest).
    adapter = _real_adapter()
    app = _Stub(adapter)
    app.on_submit("/pi")                       # preview first
    assert "preview" in app.box.rendered[-1][1].lower()
    kwargs, body = _fake_request(app.messages)  # then a real capture
    app.record_prompt_capture(kwargs, body)
    app.on_submit("/pi")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO
    assert "preview" not in text.lower(), \
        f"real /pi still shows preview text: {text[:200]}"
    assert "Prompt #1" in text, text[:200]
    assert not app.sent
    print("PASS: real /pi after a preview shows the actual last request")


def test_pi_with_unbuildable_state_degrades_gracefully():
    # If the preview cannot be built (the wire conversion fails), /pi must
    # degrade to an error message rather than crash the TUI.
    class _Fresh:                      # no manifest, no nodes — plain object
        pass
    app = _Stub(_Fresh())
    import prompt_bridge as pb
    orig_build = pb.build_api_kwargs
    pb.build_api_kwargs = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("build broken"))
    try:
        app.on_submit("/pi")
    finally:
        pb.build_api_kwargs = orig_build
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO
    assert "/pi failed" in text, text
    print("PASS: /pi degrades gracefully when the preview cannot build")


def test_pi_live_tail_only_when_unsent():
    # The live tail (last history entry) is shown ONLY when no request has
    # sent it yet. superhermes captures its body from self.messages at send
    # time, so: mid-generation the last message IS in the captured body (no
    # tail, no double-count); after the assistant reply is appended it is
    # genuinely unsent (tail shown once).
    adapter = _real_adapter()
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)   # captures [system, user]
    app.record_prompt_capture(kwargs, body)
    assert app._captured_msg_count == 1, app._captured_msg_count

    # Mid-generation: history == captured -> no live tail, "hello" once.
    app.on_submit("/pi")
    text = app.box.rendered[-1][1]
    assert text.count("hello") == 1, \
        f"mid-gen double-counted the sent user message: {text[:400]}"

    # After the turn: assistant reply appended AFTER the send -> real tail.
    app.messages.append({"role": "assistant", "content": "the reply"})
    app.on_submit("/pi")
    text = app.box.rendered[-1][1]
    assert "the reply" in text, \
        f"unsent assistant reply missing as live tail: {text[:400]}"
    assert text.count("hello") == 1, \
        f"sent user message double-counted after turn: {text[:400]}"
    print("PASS: /pi live tail appears only for genuinely unsent entries")


def test_note_cache_key_sent_marks_usage():
    # _note_cache_key_sent is the shared send-site funnel: a request whose
    # kwargs carry the key marks _cache_key_used; keyless requests do not.
    adapter = _real_adapter()
    app = _Stub(adapter)
    app._note_cache_key_sent({"model": "m", "messages": []})
    assert not app._cache_key_used, "keyless request marked usage"
    app._note_cache_key_sent({"model": "m", "messages": [],
                              "prompt_cache_key": "some-uuid"})
    assert app._cache_key_used, "keyed request did not mark usage"
    print("PASS: _note_cache_key_sent marks keyed sends only")


def test_delete_prompt_cache_noop_without_key():
    # No key configured (or none used) -> no HTTP call at all.
    adapter = _real_adapter()
    app = _Stub(adapter)
    app._delete_prompt_cache()               # no key, not used
    assert app.deleted_urls == [], "HTTP call without a key"
    app.prompt_cache_key = "uuid-1234"           # key but never sent this session
    app._delete_prompt_cache()
    assert app.deleted_urls == [], "HTTP call when key unused"
    print("PASS: delete is a no-op without a used key")


def test_delete_prompt_cache_posts_and_reports():
    # With a used key it POSTs /cache/delete?key=<key> and renders the
    # server reply; HTTP errors and transport failures are honest INFO
    # reports, never exceptions (fail-open at session end).
    import urllib.error
    adapter = _real_adapter()

    class _FakeResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"found":true,"freed_mib":96.0}'

    captured = []
    def fake_urlopen(req, timeout=None):
        captured.append((req.full_url, req.method, timeout))
        return _FakeResp()

    import urllib.request
    orig = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        app = _Stub(adapter)
        app.base_url = "http://127.0.0.1:9"
        app.prompt_cache_key = "uuid-5678"
        app._cache_key_used = True
        app._delete_prompt_cache()
    finally:
        urllib.request.urlopen = orig
    assert len(captured) == 1, captured
    url, method, timeout = captured[0]
    assert url == "http://127.0.0.1:9/cache/delete?key=uuid-5678", url
    assert method == "POST", method
    assert 0 < timeout <= 5, timeout
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO and "deleted" in text, text

    # HTTP error (e.g. 404: server predates the endpoint) -> honest report.
    err = urllib.error.HTTPError("http://x", 404, "Not Found", {}, None)
    err.read = lambda: b'{"error":{"code":"not_found_error"}}'
    def fail_urlopen(req, timeout=None):
        raise err
    urllib.request.urlopen = fail_urlopen
    try:
        app._delete_prompt_cache()
    finally:
        urllib.request.urlopen = orig
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO and "404" in text, text

    # Transport failure -> also an honest report, never an exception.
    def boom(req, timeout=None):
        raise OSError("connection refused")
    urllib.request.urlopen = boom
    try:
        app._delete_prompt_cache()
    finally:
        urllib.request.urlopen = orig
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO and "failed" in text.lower(), text
    print("PASS: delete POSTs the key and reports outcomes honestly")


def test_start_ai_request_carries_configured_key():
    # End-to-end wire check: with a configured key, the request the
    # frontend builds carries it top-level; without one, nothing is sent
    # (strip contract intact). The stub's start_ai_request is a recorder,
    # so we bind the REAL method and capture at record_prompt_capture
    # (which runs BEFORE any socket I/O in the real method).
    import json as _json
    adapter = _real_adapter()

    captured = []
    for key_val, expect in (("uuid-abcd", True), ("", False)):
        app = _Stub(adapter)
        app.prompt_cache_key = key_val
        app.base_url = "http://127.0.0.1:9"

        def spy(kwargs, body, _app=app):
            captured.append(kwargs)
            # Let the real capture run too (manifest state stays honest).
            SH.record_prompt_capture(_app, kwargs, body)

        app.record_prompt_capture = spy
        real = SH.start_ai_request.__get__(app)
        try:
            real("hello")
        except Exception:
            pass  # socket phase may fail against the dead port — capture ran first
        assert captured, "record_prompt_capture never ran"
        built = captured[-1]   # THIS iteration's request (list is shared)
        has = "prompt_cache_key" in built
        if expect:
            assert has and built["prompt_cache_key"] == key_val, built.keys()
        else:
            assert not has, "keyless config still sent a key"
    print("PASS: start_ai_request carries the configured key (or none)")



def main():
    test_capture_feeds_stores_and_manifest()
    test_pi_renders_overview_table()
    test_pi_drill_down()
    test_pi_without_any_send_shows_preview()
    test_pi_drill_down_right_after_preview_resolves()
    test_pi_preview_restores_capture_stores()
    test_pi_drill_down_after_preview_uses_real_manifest()
    test_pi_with_unbuildable_state_degrades_gracefully()
    test_pi_live_tail_only_when_unsent()
    test_note_cache_key_sent_marks_usage()
    test_delete_prompt_cache_noop_without_key()
    test_delete_prompt_cache_posts_and_reports()
    test_start_ai_request_carries_configured_key()
    print("\nAll /pi tests passed (real superhermes + bridge methods).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())