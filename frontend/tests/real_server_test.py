#!/usr/bin/env python3
"""real_server_test.py — Complete end-to-end test of the frontend architecture.

Proves the full pipeline against a REAL server, without any shortcuts:
no SDK clients, no I/O threads, no prompt cache keys, no frameworks.

  1. Loads provider settings from frontend/tests/agent-config.yaml
     (a copy of the agent's config — edit it to point at any server)
  2. Builds the system prompt via prompt_bridge (upstream logic, pure CPU)
  3. Adds "Who are you?" as the user message
  4. Opens a raw TCP socket and sends a hand-built HTTP/1.1 POST request
  5. Reads the SSE stream through select() in ONE thread, printing live
     as tokens arrive

Run from the repo root:
    .venv/bin/python frontend/tests/real_server_test.py
"""

from __future__ import annotations

import json
import os
import select
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

# ── paths / imports (prompt_bridge bootstraps the repo root itself) ──────

FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FRONTEND_DIR))
import prompt_bridge as pb  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parent / "agent-config.yaml"
USER_MESSAGE = "Who are you?"
TIMEOUT_SECONDS = 120.0


# ── 1. config ────────────────────────────────────────────────────────────


def load_provider_config() -> dict:
    """Read base_url/model/api_key handling from the test config file."""
    if not CONFIG_PATH.exists():
        example = CONFIG_PATH.with_name("agent-config.example.yaml")
        sys.exit(
            f"missing test config: {CONFIG_PATH}\n"
            f"Copy the template and fill it in:\n"
            f"  cp {example} {CONFIG_PATH}"
        )

    from ruamel.yaml import YAML  # ruamel is upstream's YAML lib, in the repo venv

    yaml = YAML(typ="safe", pure=True)
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.load(f) or {}

    model_cfg = cfg.get("model", {}) or {}
    base_url = (model_cfg.get("base_url") or "").rstrip("/")
    model = model_cfg.get("default", "")
    if not base_url or not model:
        sys.exit("test config must set model.base_url and model.default")

    # API key resolution (all optional — local servers usually need none):
    api_key = model_cfg.get("api_key") or ""
    if not api_key:
        key_env = model_cfg.get("key_env") or ""
        api_key = os.environ.get(key_env, "")

    return {
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "config": cfg,  # handed to the bridge for prompt building
    }


# ── 2. + 3. prompt and messages (pure CPU via upstream) ─────────────────


def build_messages(cfg: dict) -> list[dict]:
    """Full system prompt from upstream logic + our user message."""
    ctx = pb.PromptContext(
        model=cfg["model"],
        hermes_home=Path.home() / ".hermes",
        cwd=str(Path.cwd()),
        config=cfg["config"],
        session_id="real-server-test",
        valid_tool_names={"memory", "skill_view"},  # minimal TUI surface
    )
    system_prompt = pb.SessionPromptBuilder(ctx).system_prompt
    print(f"[prompt]   {len(system_prompt)} chars via prompt_bridge", file=sys.stderr)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": USER_MESSAGE},
    ]


# ── 4. HTTP request (hand-built, no library) ────────────────────────────


def build_http_request(cfg: dict, messages: list[dict]) -> str:
    """Serialize the bridge's kwargs into a raw HTTP/1.1 POST body."""
    # OpenAI-compatible payload (bridge strips prompt_cache_key).
    kwargs = pb.build_api_kwargs(
        "chat_completions", cfg["model"], messages, base_url=cfg["base_url"],
    )
    body = json.dumps(kwargs)

    url = urlparse(cfg["base_url"])
    host = url.hostname or "localhost"
    port = url.port or 80
    path = (url.path.rstrip("/") if url.path else "") + "/v1/chat/completions"

    lines = [
        f"POST {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        "Accept: text/event-stream, application/json",
        "Connection: close",
    ]
    if cfg["api_key"]:
        lines.append(f"Authorization: Bearer {cfg['api_key']}")
    lines.append(f"Content-Length: {len(body.encode())}")
    lines.append("")
    lines.append(body)
    return "\r\n".join(lines)


# ── 5. response parsing helpers ─────────────────────────────────────────


class ChunkedReader:
    """Minimal Transfer-Encoding: chunked decoder (feed bytes, get body bytes)."""

    def __init__(self):
        self.buf = b""
        self.body = b""

    def feed(self, data: bytes) -> bytes:
        self.buf += data
        while True:
            header_end = self.buf.find(b"\r\n")
            if header_end < 0:
                break
            size_token = self.buf[:header_end].split(b";")[0]
            try:
                size = int(size_token, 16)
            except ValueError:
                return self.body
            payload_end = header_end + 2 + size
            if len(self.buf) < payload_end + 2:
                break  # incomplete chunk — wait for more data
            self.body += self.buf[header_end + 2 : payload_end]
            self.buf = self.buf[payload_end + 2 :]
            if size == 0:
                return self.body
        return self.body


# ── main ────────────────────────────────────────────────────────────────


def main() -> int:
    print("=== real_server_test: single-threaded select() client ===", file=sys.stderr)

    # 1. config
    cfg = load_provider_config()
    url = urlparse(cfg["base_url"])
    host, port = url.hostname, url.port or 80
    print(f"[config]   {cfg['base_url']}  model={cfg['model']}  "
          f"auth={'yes' if cfg['api_key'] else 'no'}", file=sys.stderr)

    # 2+3. prompt + messages (pure CPU, upstream logic)
    print("[build]    constructing system prompt + user message ...", file=sys.stderr)
    messages = build_messages(cfg)

    # 4. raw HTTP request
    request = build_http_request(cfg, messages)
    print(f"[request]  {len(request)} bytes (system prompt included)", file=sys.stderr)

    # 5. connect and send
    print("[send]     connecting ...", file=sys.stderr)
    sock = socket.create_connection((host, port), timeout=10)
    try:
        sock.setblocking(False)
        sock.sendall(request.encode())
        print("[http]     request sent; awaiting response (SSE stream) ...", file=sys.stderr)

        # --- single-threaded read loop: select() on the socket only ---
        pending = b""          # unprocessed bytes (headers, then body)
        headers_done = False
        is_chunked = False
        chunker = ChunkedReader()
        full_body = b""        # raw body text (for non-streamed JSON fallback)
        sse_line_buf = ""      # incomplete SSE line carried across recv boundaries
        answer_parts: list[str] = []

        def process_round(data: bytes):
            """Feed one recv()'s bytes through header-split, dechunking, SSE parse."""
            nonlocal headers_done, is_chunked, pending, sse_line_buf, full_body
            pending += data

            if not headers_done:
                i = pending.find(b"\r\n\r\n")
                if i < 0:
                    return  # still need more header bytes
                raw_headers = pending[:i].decode("utf-8", errors="replace")
                data = pending[i + 4 :]   # body bytes in this round
                pending = b""             # consumed everything so far
                status_line, _, rest = raw_headers.partition("\r\n")
                print(f"[http]     {status_line}", file=sys.stderr)
                if "400" in status_line or "401" in status_line \
                        or "403" in status_line or "404" in status_line \
                        or "429" in status_line or "500" in status_line:
                    sys.exit(f"[http]     server rejected request ({status_line})")
                is_chunked = "chunked" in rest.lower()
                headers_done = True

            # Route this round's body bytes (dechunking when needed).
            body_bytes = chunker.feed(data) if is_chunked else data
            full_body += body_bytes

            # SSE text: buffer across rounds so a line split by recv boundaries
            # still assembles (a dropped fragment would fail JSON parse silently).
            sse_line_buf += body_bytes.decode("utf-8", errors="replace")
            last_nl = sse_line_buf.rfind("\n")
            if last_nl < 0:
                return  # no complete line yet
            complete, sse_line_buf = sse_line_buf[: last_nl + 1], sse_line_buf[last_nl + 1 :]

            for line in complete.split("\n"):
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload:
                    continue
                if payload == "[DONE]":
                    print("[sse]      [DONE]", file=sys.stderr)
                    continue
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                # OpenAI-compatible streaming shape (llama-server etc.).
                for choice in chunk.get("choices", []):
                    delta = (choice.get("delta") or {}).get("content")
                    if delta:
                        answer_parts.append(delta)
                        print(delta, end="", flush=True)

        while True:
            ready, _, _ = select.select([sock], [], [], TIMEOUT_SECONDS)
            if not ready:
                sys.exit(f"[timeout]   no data within {TIMEOUT_SECONDS}s")
            data = sock.recv(65536)
            if not data:
                break  # Connection: close — server finished
            process_round(data)

        # Flush any leftover partial line (server closed without trailing \n).
        if sse_line_buf.strip():
            for line in sse_line_buf.split("\n"):
                line = line.strip()
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload and payload != "[DONE]":
                        try:
                            chunk = json.loads(payload)
                            for choice in chunk.get("choices", []):
                                delta = (choice.get("delta") or {}).get("content")
                                if delta:
                                    answer_parts.append(delta)
                                    print(delta, end="", flush=True)
                        except json.JSONDecodeError:
                            pass
            sse_line_buf = ""
    finally:
        sock.close()

    # Non-streamed fallback: one JSON document instead of SSE deltas.
    if not "".join(answer_parts).strip():
        try:
            parsed = json.loads(full_body.decode("utf-8", errors="replace"))
            for choice in parsed.get("choices", []):
                msg = choice.get("delta") or choice.get("message") or {}
                if msg.get("content"):
                    answer_parts.append(msg["content"])
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

    # ── result ──
    print("\n=== ANSWER ===", file=sys.stderr)
    print("".join(answer_parts).strip() or "(empty)")
    return 0 if "".join(answer_parts).strip() else 1


if __name__ == "__main__":
    raise SystemExit(main())
