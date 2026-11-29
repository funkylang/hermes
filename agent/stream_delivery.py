"""Streaming / interim-message delivery for ``AIAgent``.

Single-writer stream ownership, delta/reasoning hook fan-out, and interim assistant text dedup.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import logging
import re
import threading
from typing import Any, Dict, List

from agent.memory_manager import sanitize_context
from agent.message_content import flatten_message_text
from agent.message_metadata import append_message  # tagged appends at the steering boundary
from agent.history_commentary import visible_commentary
from agent.conversation_loop import LineKind  # streaming phase → box kind mapping (agent-owns-display)

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")


class StreamDeliveryMixin:
    """Stream ownership, delta/reasoning hook fan-out and interim-text dedup (see module docstring)."""

    @staticmethod
    def _call_quietly(cb, *args) -> bool:
        """Call ``cb(*args)`` if set, swallowing errors; True when it ran without raising."""
        if cb is None:
            return False
        try:
            cb(*args)
            return True
        except Exception as e:
            import traceback
            print(f"\n[CALL_QUIETLY ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            return False

    def _deliver_to_stream_callbacks(self, text: str) -> bool:
        """Send ``text`` to the display + TTS delta callbacks; True if at least one accepted it."""
        results = [self._call_quietly(cb, text) for cb in (self.stream_delta_callback, self._stream_callback)]
        return any(results)

    def _enqueue_stream_hook(self, event: str, *, label: str | None = None, **fields: Any) -> None:
        """Best-effort plugin stream hook enqueue; never raises into the stream path."""
        try:
            from agent.plugin_stream_hooks import enqueue_plugin_stream_hook

            enqueue_plugin_stream_hook(event, **self._stream_hook_base_payload(), **fields)
        except Exception:
            logger.debug("%s plugin hook enqueue failed", label or event, exc_info=True)

    def _reset_stream_delivery_tracking(self) -> None:
        """Reset tracking for text delivered during the current model response.

        Flushes the think scrubber's benign tail first, routed through the context scrubber (a span
        straddling the boundary must still be caught), then the context scrubber's own tail.
        """
        # Flush any incomplete lines from uniform streaming buffers
        self.flush_stream_event()

        think_scrubber = getattr(self, "_stream_think_scrubber", None)
        ctx_scrubber = getattr(self, "_stream_context_scrubber", None)
        # Inline <think> text is forwarded to the reasoning pane only while no native reasoning delta
        # arrived for this model response (#89647).
        self._native_reasoning_streamed = False
        # Next stream re-reads plugins.stream_reasoning_deltas (config edits land per request).
        self._stream_reasoning_hooks_enabled = None

        def deliver(tail: str) -> None:
            if tail:
                self._deliver_to_stream_callbacks(tail)
                self._record_streamed_assistant_text(tail)

        # Flush any benign partial-tag tail held by the think scrubber first (#17924): an innocent '<' at
        # the end of the stream that turned out not to be a tag prefix should reach the UI. Then flush the
        # context scrubber. Order matters — the think scrubber's output feeds into the context scrubber's
        # state.
        # Suppress reasoning/thinking blocks via the stateful scrubber (#17924). Earlier versions ran
        # _strip_think_blocks per-delta here, which destroyed downstream state machines when a tag was split
        # across deltas (e.g. MiniMax-M2.7 sends '<think>' and its content as separate deltas — regex case 2
        # erased the first delta, so the CLI/gateway state machine never saw the open tag and leaked the
        # reasoning content as regular response text).
        if think_scrubber is not None:
            think_tail = think_scrubber.flush()
            deliver(ctx_scrubber.feed(think_tail) if think_tail and ctx_scrubber is not None else think_tail)
        if ctx_scrubber is not None:
            deliver(ctx_scrubber.flush())
        self._current_streamed_assistant_text = ""

    @property
    def _current_streamed_assistant_text(self) -> str:
        """Visible assistant text streamed so far this turn. Backed by a list of pieces: ``+=`` on a string
        attribute copies the whole reply on every delta (quadratic). Hot-path emptiness checks look at
        ``_streamed_assistant_text_parts`` so they do not join per token."""
        parts = getattr(self, "_streamed_assistant_text_parts", None)
        return "".join(parts) if parts else ""

    @_current_streamed_assistant_text.setter
    def _current_streamed_assistant_text(self, value: str) -> None:
        self._streamed_assistant_text_parts = [value] if value else []

    def _record_streamed_assistant_text(self, text: str) -> None:
        """Accumulate visible assistant text emitted through stream callbacks (superseded writers excluded)."""
        if isinstance(text, str) and text and not self._stream_writer_superseded():
            parts = getattr(self, "_streamed_assistant_text_parts", None)
            if parts is None:
                parts = self._streamed_assistant_text_parts = []
            parts.append(text)

    @staticmethod
    def _normalize_interim_visible_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else ""

    def _interim_visible_and_streamed(self, content: str) -> tuple[str, str]:
        """(visible content, streamed text), both think-stripped and whitespace-normalized."""
        normalize = self._normalize_interim_visible_text
        streamed = getattr(self, "_current_streamed_assistant_text", "") or ""
        return normalize(self._strip_think_blocks(content or "")), normalize(self._strip_think_blocks(streamed))

    def _interim_content_was_streamed(self, content: str) -> bool:
        # Prefix match, not equality: the final may be streamed text plus a trailing delta. The
        # reverse (streamed longer) is NOT matched — it could suppress a needed resend.
        visible, streamed = self._interim_visible_and_streamed(content)
        return bool(visible and streamed) and visible.startswith(streamed)

    def _interim_content_fully_streamed(self, content: str) -> bool:
        """Exact-match variant for the gateway interim path: a True verdict finalizes the bubble
        as-is, so a truncated prefix must fall through to a full-text resend (#88954)."""
        visible, streamed = self._interim_visible_and_streamed(content)
        return bool(visible) and visible == streamed

    def _extract_codex_interim_visible_parts(self, assistant_msg: Dict[str, Any]) -> List[str]:
        """Visible Codex commentary (``phase=commentary`` items), one string per message item.

        ``phase=analysis`` stays hidden (scratchpad); with ``display.show_commentary=false``
        commentary stays on the reasoning channel.
        """
        items = assistant_msg.get("codex_message_items") if getattr(self, "show_commentary", True) else None
        messages: List[str] = []
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            phase, content_parts = item.get("phase"), item.get("content")
            if not isinstance(phase, str) or phase.strip().lower() != "commentary" or not isinstance(content_parts, list):
                continue
            visible = "".join(
                part["text"] for part in content_parts
                if isinstance(part, dict) and part.get("type") == "output_text"
                and isinstance(part.get("text"), str) and part["text"].strip()
            ).strip()
            visible = self._visible_commentary(visible)
            if visible:
                messages.append(visible)
        return messages

    def _visible_commentary(self, text: str) -> str:
        """Think-stripped, redacted commentary text ("" when nothing visible remains)."""
        return visible_commentary(text, strip_thinking=getattr(self, "_strip_think_blocks"))

    def _extract_codex_interim_visible_text(self, assistant_msg: Dict[str, Any]) -> str:
        """All visible Codex commentary joined, for comparison/fallback."""
        return "\n\n".join(self._extract_codex_interim_visible_parts(assistant_msg)).strip()

    def _interim_assistant_visible_text(self, assistant_msg: Dict[str, Any]) -> str:
        """Assistant text eligible for interim delivery: structured Codex commentary first — a response can
        hold commentary AND a partial final answer while tools are pending, and treating content as
        progress leaks the answer early — else top-level content (may be a parts list)."""
        return (
            self._extract_codex_interim_visible_text(assistant_msg)
            or self._strip_think_blocks(flatten_message_text(assistant_msg.get("content"))).strip()
        )

    def _interim_text_was_delivered(self, text: str) -> bool:
        normalized = self._normalize_interim_visible_text(text)
        return bool(normalized) and normalized in getattr(self, "_delivered_interim_texts", set())

    def _record_delivered_interim_text(self, text: str) -> None:
        normalized = self._normalize_interim_visible_text(text)
        if normalized:
            if not isinstance(getattr(self, "_delivered_interim_texts", None), set):
                self._delivered_interim_texts = set()
            self._delivered_interim_texts.add(normalized)

    def _deliver_interim(self, visible: str, *, already_streamed: bool, record: List[str]) -> None:
        """Hand ``visible`` to ``interim_assistant_callback`` and mark ``record`` delivered; swallows callback errors."""
        cb = getattr(self, "interim_assistant_callback", None)
        if cb is None:
            return
        try:
            cb(visible, already_streamed=already_streamed)
            for part in record:
                self._record_delivered_interim_text(part)
        except Exception:
            logger.debug("interim_assistant_callback error", exc_info=True)

    def _fire_streamed_codex_commentary(self, text: str) -> None:
        """Deliver a completed live Codex commentary message immediately."""
        if getattr(self, "interim_assistant_callback", None) is None or not isinstance(text, str):
            return
        visible = self._visible_commentary(text)
        if not visible or visible == "(empty)" or self._interim_text_was_delivered(visible):
            return
        self._deliver_interim(visible, already_streamed=False, record=[visible])

    def _emit_interim_assistant_message(self, assistant_msg: Dict[str, Any]) -> None:
        """Surface a real mid-turn assistant commentary message to the UI layer. Does NOT set
        ``_response_was_previewed`` ("the final response was shown") — the CLI would then suppress a
        different final summary."""
        if not isinstance(assistant_msg, dict):
            return
        commentary_parts = self._extract_codex_interim_visible_parts(assistant_msg)
        # Dedup within this message and against earlier deliveries, first occurrence wins.
        pending: dict[str, str] = {}
        for part in commentary_parts:
            key = self._normalize_interim_visible_text(part)
            if key and key not in pending and not self._interim_text_was_delivered(part):
                pending[key] = part
        undelivered_parts = list(pending.values())
        visible = "\n\n".join(undelivered_parts).strip() if commentary_parts else self._interim_assistant_visible_text(assistant_msg)
        if not visible or visible == "(empty)" or self._interim_text_was_delivered(visible):
            return
        already_streamed = self._interim_content_fully_streamed(visible)
        self._enqueue_stream_hook("on_interim_message", text=visible, already_streamed=already_streamed)
        self._deliver_interim(visible, already_streamed=already_streamed, record=undelivered_parts or [visible])

    def _ensure_stream_writer_state(self) -> None:
        """Lazily create the single-writer guard fields (#65991).

        The fields are normally set unconditionally in ``agent_init`` (``_STREAM_STATE``), so every
        ``__init__``-built agent shares ONE lock from birth and the lazy path below is never taken by
        two threads. Only agents constructed via ``AIAgent.__new__`` (test doubles, legacy/partially-
        initialized instances) skip that path; claiming/checking the writer must not crash those, so
        initialize the fields on first use.
        """
        if getattr(self, "_stream_writer_lock", None) is None:
            self._stream_writer_lock = threading.Lock()
        if getattr(self, "_stream_writer_tls", None) is None:
            self._stream_writer_tls = threading.local()
        for attr in ("_stream_writer_token", "_stream_writer_dropped"):
            if not hasattr(self, attr):
                setattr(self, attr, 0)

    def _claim_stream_writer(self) -> int:
        """Claim exclusive ownership of the delta sink for this stream attempt; returns its writer token.

        Every attempt (each provider path, each retry) claims right before consuming; claiming bumps
        the shared token, so an earlier attempt still alive on another thread is superseded and its
        late chunks fenced out. Stored per-thread: a thread that never claimed can never be fenced.

        See #65991.
        """
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            self._stream_writer_token = token = self._stream_writer_token + 1
        self._stream_writer_tls.token = token
        return token

    def _stream_writer_is_current(self, token: int) -> bool:
        """True when ``token`` is still the active writer, so a stream loop can bail the instant it is superseded.

        active writer — i.e. no newer stream attempt has claimed the sink since (#65991).
        """
        return token == getattr(self, "_stream_writer_token", token)

    def _stream_writer_superseded(self) -> bool:
        """True when this thread claimed the sink but a newer attempt has since claimed it (never for a non-claimer).

        stream attempt has since claimed it — i.e. this thread is a stale writer whose chunks must be
        dropped (#65991).
        """
        token = getattr(getattr(self, "_stream_writer_tls", None), "token", None)
        return token is not None and token != getattr(self, "_stream_writer_token", token)

    def _note_dropped_stream_writer(self, where: str) -> None:
        """Record + log that a superseded stream's delta was discarded."""
        try:
            self._stream_writer_dropped = int(getattr(self, "_stream_writer_dropped", 0)) + 1
        except Exception:
            self._stream_writer_dropped = 1
        # Log sparsely (first drop, then powers of two) so a chatty superseded stream can't flood the log.
        _n = self._stream_writer_dropped
        if _n == 1 or (_n & (_n - 1)) == 0:
            logger.warning(
                "Dropped delta from a superseded stream writer at %s "
                "(discarded=%d this turn) — a stale stream tried to write into "
                "the turn after a retry superseded it.",
                where, _n,
            )

    def _stream_hook_base_payload(self) -> Dict[str, Any]:
        return {
            "turn_id": getattr(self, "_current_turn_id", "") or "",
            "iteration": int(getattr(self, "_api_call_count", 0) or 0),
            "session_id": self.session_id or "",
            "model": self.model or "",
            "provider": self.provider or "",
            "surface": self.platform or "cli",
        }

    def _emit_stream_start(self) -> None:
        self._enqueue_stream_hook("on_stream_start")

    def _emit_stream_end(self, *, final_text: str, finished: bool, error: str | None) -> None:
        self._enqueue_stream_hook("on_stream_end", final_text=final_text, finished=finished, error=error)
        # Flush remaining buffer content so lines without trailing newlines render immediately.
        # stream_end=True: this IS the genuine stream end — the FSE blocks may append wire rows.
        self.flush_stream_event(stream_end=True)

    # ── OUR MAIN STREAMING HOOK POINT ─────────────────────────────────────────────
    # handle_stream_event is the one display funnel all streaming phases pass through:
    # each provider splits its stream into the three lanes below, but every lane then
    # calls handle_stream_event with its LineKind (verified live 2026-10-19):
    #   _fire_stream_delta     -> LineKind.RESPONSE   (content tokens)
    #   _fire_reasoning_delta  -> LineKind.REASONING  (native + inline think recovery)
    #   _fire_tool_args_stream -> LineKind.TOOL_CALL  (raw argument fragments)
    # Unified stream display work belongs HERE, not in the per-frontend renderers. ──

    def handle_stream_event(self, kind, text=None, title=None) -> None:
        """Unified streaming display handler - manages box headers and content rendering.

        When called with just kind: draws header if phase changed (title optionally
        replaces the kind's fixed label on that first draw).
        When called with kind + text: buffers text and prints complete lines as they fill."""
        # Guard for test environments or non-CLI contexts where ACTIVE_CLI might not be set
        from agent.conversation_loop import ACTIVE_CLI
        if ACTIVE_CLI is None:
            return

        from agent.conversation_loop import (print_header_line, print_text_line, wrap_box_lines,
                                             print_text_box)  # lazy: import graph
        from hermes_cli.cli_render import _terminal_columns

        # Generation-start steering check (once per streamed attempt): the moment the model
        # starts emitting reasoning/response content, drain any user input that arrived while
        # this request was in flight (tool execution, server prefill). If found, interrupt NOW —
        # before the generation header draws or a line of off-track reasoning renders — and
        # re-prompt with the steering already in the transcript. The newline-boundary drain
        # below still handles input typed once generation is well underway.
        if (kind in (LineKind.REASONING, LineKind.RESPONSE)
                and text is not None and text
                and not getattr(self, "_gen_start_steering_checked", False)):
            self._gen_start_steering_checked = True
            with ACTIVE_CLI.lock:
                drained_input = ACTIVE_CLI.user_input
                if drained_input:
                    ACTIVE_CLI.user_input = ""
            if drained_input:
                # Show the steering text in an INPUT box, then close the stream and re-prompt.
                # The first (stray) generation token observed is intentionally not rendered or
                # accumulated: the model never saw this steering when it generated it.
                print_text_box(LineKind.INPUT, drained_input)
                append_message(
                    self._messages,
                    {"role": "user", "content": drained_input},
                    tag="GEN-USR"
                )
                self.do_close_current_stream = True
                self._steering_wait_completed = True
                return

        # Draw header when phase changes
        if kind != ACTIVE_CLI.header_kind:
            # Reasoning → anything else: flush now while reasoning content is still current,
            # capturing it into reasoning_text for later steering delivery.
            # Response → ToolCall: the stream buffer may hold a partial response line (no
            # trailing newline yet); flush it so it renders in its own box and cannot be
            # glued onto the first tool-argument line by the shared-buffer concat below.
            if ACTIVE_CLI.header_kind in (LineKind.REASONING, LineKind.RESPONSE):
                self.flush_stream_event()

            print_header_line(kind, title=title)

        # No text to render - just header handling
        if text is None or not text:
            return

        # Accumulate everything that flows through the funnel (all streaming phases):
        # the steering boundary delivers it as the interrupted assistant row's context.
        self.accumulated_text += text

        # Box width is needed by both paths below (steer-deferral handling and normal rendering).
        box_width = max(_terminal_columns(), 20)

        # Steering boundary: cheap local checks first (phase + newline); only when both hold
        # do we touch shared user_input - and there, atomically read+clear in one critical section.
        drained_input = ""
        if kind in (LineKind.REASONING, LineKind.RESPONSE) and "\n" in text:
            with ACTIVE_CLI.lock:
                drained_input = ACTIVE_CLI.user_input
                ACTIVE_CLI.user_input = ""

        # Steering delivery: a newline in reasoning or response is the boundary signal. The display funnel
        # sees it before any control path, so this is the single owner — render AND append the
        # wire rows here. handle_stream_event runs on the AIAgent (StreamDeliveryMixin), and
        # self._messages is the live turn list: prepare_iteration refreshes that reference every
        # iteration (and mid-turn rebuilds can't stale it), so during streaming it IS the exact
        # list the conversation loop will build the next request from. The stream itself still
        # stops gracefully at this same newline via _check_steering_wait_completion; its old
        # wire role is retired.
        if drained_input:
            # Cut everything from the first newline onward — the boundary line completes, the
            # rest never renders: the model's text about the pre-steer direction ends here.
            text = text.split("\n")[0]
            current_buf = self.stream_buffer + text
            # A completed line at the steering boundary: print it completely (no hold-back).
            for wrapped_line in wrap_box_lines(current_buf, box_width):
                print_text_line(kind, wrapped_line)

            self.stream_buffer = ""

            if kind == LineKind.REASONING:
                # Reasoning phase: pick this steering's placeholder variant HERE so the displayed box
                # and the persisted wire row carry identical text.

                append_message(
                    self._messages,
                    {"role": "assistant", "content": self.accumulated_text},
                    tag="HSE-REA"
                )
            elif kind == LineKind.RESPONSE:
                # Response phase: the streamed text becomes the assistant message's content directly.
                # An empty response phase (steer before any token arrived) still needs an assistant row:
                # use a sentinel so the prompt stays valid and the oddity is visible if it ever shows up.
                if not self.accumulated_text.strip():
                    self.accumulated_text = "*no content*"
                    print_text_box(LineKind.RESPONSE, self.accumulated_text)

                msg = {"role": "assistant", "content": self.accumulated_text}
                # Include reasoning content if we accumulated any during reasoning phase
                if self.reasoning_text.strip():
                    msg["reasoning_content"] = self.reasoning_text
                # Clear both accumulators - the steering boundary has delivered them to the wire now.
                # FSE (flush_stream_event) checks for non-empty accumulated_text, so this prevents
                # a double-append when the stream ends after a steering interruption.
                self.accumulated_text = ""
                self.reasoning_text = ""
                append_message(
                    self._messages,
                    msg,
                    tag="HSE-RES"
                )

            # Show the user's steering text in its own input box.
            print_text_box(LineKind.INPUT, drained_input)
            self.accumulated_text = ""
            append_message(
                self._messages,
                {"role": "user", "content": drained_input},
                tag="HSE-USR"
            )

            # Signal to stream loop: close current stream
            self.do_close_current_stream = True
            # Indicate unified steering mechanism is in use (messages already delivered)
            self._steering_wait_completed = True
        else:
            # Add new text to the shared stream buffer (one stream active at a time)
            current_buf = self.stream_buffer + text

            # If we have a newline, extract and print complete lines (word wrap if needed)
            while '\n' in current_buf:
                line, current_buf = current_buf.split('\n', 1)

                # For complete lines with newlines, always word wrap them
                wrapped_lines = wrap_box_lines(line, box_width)
                if not wrapped_lines and not line:
                    # Blank line - print a single space to maintain line height
                    print_text_line(kind, ' ')
                else:
                    for wrapped_line in wrapped_lines:
                        print_text_line(kind, wrapped_line)

            # For text without newlines (partial lines during streaming):
            # Only print when we have enough text to fill at least one line
            if current_buf and len(current_buf) >= box_width:
                # Wrap the entire buffer into physical lines
                wrapped_lines = wrap_box_lines(current_buf, box_width)

                # Print all but the last line (keep it in buffer for next time)
                if wrapped_lines:
                    for i, line in enumerate(wrapped_lines):
                        if i < len(wrapped_lines) - 1:
                            print_text_line(kind, line)

                    # Store only the last (partial) line in buffer for next time
                    current_buf = wrapped_lines[-1]

            # Store remaining text in buffer for next call
            self.stream_buffer = current_buf

    def flush_stream_event(self, stream_end: bool = False) -> None:
        """Flush any remaining incomplete line from the shared stream buffer.

        ``stream_end=True`` marks a genuine stream end (from _emit_stream_end): only
        then may the FSE blocks below append assistant wire rows. The mid-stream
        REASONING→RESPONSE transition flush shares this function for display and
        must not deliver rows there — it misfired as FSE-REA and consumed
        reasoning_text before stream end, stripping it from the FSE-AST row."""
        # Guard for test environments or non-CLI contexts where ACTIVE_CLI might not be set
        from agent.conversation_loop import ACTIVE_CLI, LineKind
        if ACTIVE_CLI is None:
            return

        from agent.conversation_loop import print_text_line, wrap_box_lines
        from hermes_cli.cli_render import _terminal_columns

        # DEBUG: trace flush_stream_event calls to find when reasoning gets captured
        print_text_line(LineKind.DEBUG,
                        f"[FLUSH_STREAM_EVENT] kind={ACTIVE_CLI.current_line_kind.value} "
                        f"accumulated={len(self.accumulated_text)} chars, "
                        f"reasoning_so_far={len(getattr(self, 'reasoning_text', '') or '')} chars")

        # Save accumulated_text as reasoning_text when leaving the reasoning phase
        if ACTIVE_CLI.current_line_kind == LineKind.REASONING:
            self.reasoning_text = self.accumulated_text
            self.accumulated_text = ""  # Clear accumulator so response-phase content doesn't mix in

        remaining = self.stream_buffer
        if not remaining:
            return

        box_width = max(_terminal_columns(), 20)
        for wrapped_line in wrap_box_lines(remaining, box_width):
            print_text_line(LineKind.CURRENT, wrapped_line)
        # Clear the buffer after flushing
        self.stream_buffer = ""

        # FSE: append the assistant wire row at stream end in RESPONSE phase.
        # This replaces the FIN-AST append in finish_text_response — we own both display and wire
        # from the stream funnel now (same pattern as steering via handle_stream_event).
        # Content comes directly from what we streamed: accumulated_text is the response,
        # reasoning_text is any reasoning captured when we left the REASONING phase.
        if stream_end and ACTIVE_CLI.current_line_kind == LineKind.RESPONSE and self.accumulated_text.strip():
            from agent.message_metadata import append_message

            msg = {"role": "assistant", "content": self.accumulated_text}

            # Include reasoning content if we accumulated any during reasoning phase
            captured_reasoning = self.reasoning_text
            if captured_reasoning.strip():
                msg["reasoning_content"] = captured_reasoning
                self.reasoning_text = ""

            append_message(
                self._messages,
                msg,
                tag="FSE-AST"
            )

            # Clear the accumulator — we've delivered it to the wire now
            self.accumulated_text = ""
        # FSE-REA: reasoning-only stream end. The model returned thinking but no response
        # tokens, so the funnel never entered RESPONSE phase and the block above never fired.
        # Without this the transcript gets an empty-content assistant row (EMP-TML/FIN-TAIL)
        # whose only payload is reasoning_content — invisible to downstream consumers.
        # Convert the captured reasoning into the row's content on the wire.
        # Gated on stream_end: the mid-stream REASONING→RESPONSE transition flush also
        # runs here while current_line_kind is still REASONING, but must not deliver rows.
        elif stream_end and ACTIVE_CLI.current_line_kind == LineKind.REASONING and self.reasoning_text.strip():
            from agent.message_metadata import append_message

            captured_reasoning = self.reasoning_text

            def preview_text(text: str, n: int = 120) -> str:
                text = text.replace("\n", "\\n")
                return text[:n] + ("…" if len(text) > n else "")

            print_text_line(
                LineKind.DEBUG,
                f"[FSE-REA] appending reasoning-only row kind="
                f"{ACTIVE_CLI.current_line_kind.value} "
                f"reasoning[{len(captured_reasoning)}]="
                f"{preview_text(captured_reasoning)!r}"
            )

            append_message(
                self._messages,
                {"role": "assistant", "content": captured_reasoning},
                tag="FSE-REA"
            )

            # Signal to the conversation loop that this response has been handled by
            # the stream funnel — the legacy recovery path should not fire again.
            self._stream_handled_final_response = True

            # Delivered to the wire — don't double-count it downstream (EMP-TML/FIN-TAIL).
            self.reasoning_text = ""

    def _fire_stream_delta(self, text: str) -> None:
        """Fire all registered stream delta callbacks (display + TTS)."""
        # A superseded stream must not interleave its tokens alongside the retry that replaced it.
        if self._stream_writer_superseded():
            # See #65991.
            self._note_dropped_stream_writer("_fire_stream_delta")
            return
        if isinstance(text, str):
            # Stateful scrubbers: per-delta regex stripping destroyed downstream state machines when a
            # tag was split across deltas; memory-context spans split across chunks must not leak to
            # the UI. Legacy callers lack the scrubber attributes and get the whole-string fallbacks.
            think_scrubber = getattr(self, "_stream_think_scrubber", None)
            # See #5719.
            scrubber = getattr(self, "_stream_context_scrubber", None)
            text = think_scrubber.feed(text) if think_scrubber is not None else self._strip_think_blocks(text)
            # Providers that inline reasoning (MiniMax-M3 <think>…</think>) send no reasoning delta, so the
            # live reasoning pane would stay empty; forward what the scrubber stripped instead (#89647).
            hidden = think_scrubber.last_hidden if think_scrubber is not None else ""
            if hidden and not getattr(self, "_native_reasoning_streamed", False):
                self._fire_reasoning_delta(hidden, inline=True)
            text = scrubber.feed(text) if scrubber is not None else sanitize_context(text)
            # Only strip leading newlines on the first delta — mid-stream "\n" is legitimate markdown.
            # Check the parts list, not the joined property (joining per token copies the whole reply).
            if not getattr(self, "_streamed_assistant_text_parts", None):
                text = text.lstrip("\n")
        if not text:
            return
        self.handle_stream_event(LineKind.RESPONSE, text)
        delivered = self._deliver_to_stream_callbacks(text)
        self._enqueue_stream_hook("on_stream_delta", delta=text, kind="text")
        if delivered:
            self._record_streamed_assistant_text(text)

    def _fire_reasoning_delta(self, text: str, *, inline: bool = False) -> None:
        """Fire reasoning callback if registered; superseded writers are fenced like content deltas.

        ``inline`` marks text recovered from ``<think>`` blocks in content; any other call is a native
        provider reasoning delta and stops inline forwarding for the rest of this model response."""
        if not inline:
            self._native_reasoning_streamed = True
        if self._stream_writer_superseded():
            # Single-writer guard (#65991): fence out a superseded stream's reasoning deltas the same way as
            # content deltas.
            self._note_dropped_stream_writer("_fire_reasoning_delta")
            return
        self.handle_stream_event(LineKind.REASONING, text)
        self._call_quietly(self.reasoning_callback, text)
        # Resolve the opt-in once per stream, not per token: each lookup took _CONFIG_LOCK and
        # serialized every streaming thread in the process behind a config cache hit.
        enabled = getattr(self, "_stream_reasoning_hooks_enabled", None)
        if enabled is None:
            try:
                from agent.plugin_stream_hooks import stream_reasoning_deltas_enabled

                enabled = stream_reasoning_deltas_enabled()
            except Exception:
                logger.debug("reasoning on_stream_delta plugin hook enqueue failed", exc_info=True)
                return
            self._stream_reasoning_hooks_enabled = enabled
        if enabled:
            self._enqueue_stream_hook("on_stream_delta", label="reasoning on_stream_delta", delta=text, kind="reasoning")

    def _fire_tool_gen_started(self, tool_name: str) -> None:
        """Notify the display layer that the model is generating tool call arguments (spinner for large payloads)."""
        self._call_quietly(self.tool_gen_callback, tool_name)

    def _fire_tool_args_stream(self, tool_name: str, text_chunk: str) -> None:
        """Notify display layer of each raw argument fragment as it streams in.

        Lets UI layers render the arguments being generated (live JSON stream), not just
        a frozen 'generating…' spinner. Called from the streaming loop per argument chunk;
        ``tool_name`` is best-effort (empty string until the provider sends the name)."""
        title = None
        if tool_name:
            # Per-tool header: "🔍 preparing session_search" replaces the fixed label.
            # Lazy imports: display pulls in heavy deps; streaming runs long after module load.
            from agent.display import tool_row_emoji
            from wcwidth import wcswidth
            emoji = tool_row_emoji(tool_name)
            # Text-presentation emoji (e.g. plain U+26A1) render 1 cell wide in many
            # terminals; pad to the common 2-cell width with hair spaces so the verb
            # aligns across tools. Hair space = invisible, never a visible gap.
            emoji = emoji + "\u200a" * max(0, 2 - wcswidth(emoji))
            title = f"{emoji} using {tool_name}"
        self.handle_stream_event(LineKind.TOOL_CALL, text_chunk, title=title)
        self._call_quietly(self.tool_args_stream_callback, tool_name, text_chunk)

    def _has_stream_consumers(self) -> bool:
        """Return True if any streaming consumer is registered."""
        try:
            from agent.plugin_stream_hooks import has_stream_observer_hooks

            if has_stream_observer_hooks():
                return True
        except Exception:
            logger.debug("plugin stream hook consumer check failed", exc_info=True)
        return self.stream_delta_callback is not None or getattr(self, "_stream_callback", None) is not None
