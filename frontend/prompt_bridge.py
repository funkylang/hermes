#!/usr/bin/env python3
"""prompt_bridge.py — Bridge to upstream Hermes prompt and wire-format code.

The per-agent frontend uses this module to:

  1. build the full multi-component system prompt (upstream logic, pure CPU),
  2. convert canonical OpenAI-style messages into protocol-native request
     payloads (OpenAI-compatible, Anthropic Messages, ...),
  3. do NONE of the HTTP I/O itself — that stays in the frontend's own
     single-threaded select()-based client.

We live in the same repo as upstream, so this module bootstraps sys.path from
its own file location (repo root = parent of frontend/). Everything imported
from agent.* is used as a library; the AIAgent class is never instantiated.

Concept doc: concepts/frontend-prompt-adapter-concept.txt
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _bootstrap() -> None:
    """Ensure the repo root is on sys.path so agent.* imports resolve."""
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


_bootstrap()


# ── Prompt context ───────────────────────────────────────────────────────


@dataclass
class PromptContext:
    """Plain configuration for the upstream prompt builder.

    The attribute contract was verified empirically (see concept doc): a strict
    adapter exposing exactly these fields plus the few private attrs below
    successfully drives agent.system_prompt.build_system_prompt().
    """

    model: str
    hermes_home: Path
    platform: str = "tui"
    provider: str = "custom"
    base_url: str | None = None
    api_mode: str = "chat_completions"
    context_length: int = 200_000
    cwd: str = ""
    config: dict = field(default_factory=dict)
    session_id: str = ""
    load_soul_identity: bool = True
    skip_context_files: bool = False
    include_memory: bool = True
    valid_tool_names: set[str] = field(default_factory=set)
    tool_use_enforcement: str = "auto"

    @classmethod
    def from_config(cls, model: str, session_id: str, **overrides) -> "PromptContext":
        """Build a context from the upstream-loaded config file (same source
        the CLI uses). Extra fields go through as overrides."""
        cfg = load_frontend_config()
        kwargs = dict(
            hermes_home=Path.home() / ".hermes",
            cwd=str(Path.cwd()),
            config=cfg,
            model=model,
            session_id=session_id,
            valid_tool_names=set(),  # frontend defines its own tool surface
        )
        kwargs.update(overrides)
        return cls(**kwargs)


# ── Strict adapter ───────────────────────────────────────────────────────


class PromptAgentAdapter:
    """Exposes a PromptContext as the agent-like object upstream expects.

    STRICT BY DESIGN: raises AttributeError for unknown attributes. Upstream
    uses hasattr(agent, "_cached_...") and getattr(agent, "x", default) as a
    lazy-initialization protocol; auto-filling junk defaults breaks it (caches
    get read back as None and the code iterates them). Verified empirically.
    """

    _CONTRACT_FIELDS = (
        "model",
        "platform",
        "provider",
        "base_url",
        "api_mode",
        "context_length",
        "hermes_home",
        "cwd",
        "config",
        "session_id",
        "is_subagent",
        "load_soul_identity",
        "skip_context_files",
        "valid_tool_names",
    )

    def __init__(self, ctx: PromptContext):
        # The context holds the contract fields; stored first thing so
        # __getattribute__ can resolve them (it is a plain dunder'd lookup).
        self.__dict__["_ctx"] = ctx
        # Private attrs upstream reads directly (no hasattr guard).
        self.__dict__["_tool_use_enforcement"] = ctx.tool_use_enforcement

        # Built-in memory store (MEMORY.md + USER.md from ~/.hermes/memories/).
        # Build it the same way agent_init does, so the TUI surfaces real memory.
        mem_store, mem_enabled, user_enabled = _build_builtin_memory_store(ctx.config)
        self.__dict__["_memory_store"] = mem_store
        self.__dict__["_memory_enabled"] = mem_enabled
        self.__dict__["_user_profile_enabled"] = user_enabled
        # External memory provider plugin (built-in TUI has none).
        self.__dict__["_memory_manager"] = None
        self.__dict__["pass_session_id"] = None
        self.__dict__["is_subagent"] = False

    def __getattribute__(self, name):
        # Python internals and our internal handle must bypass interception.
        if (name.startswith("__") and name.endswith("__")) or name == "_ctx":
            return object.__getattribute__(self, name)
        inst = object.__getattribute__(self, "__dict__")
        if name in type(self)._CONTRACT_FIELDS:
            return getattr(inst["_ctx"], name)
        # Values upstream wrote onto us (caches etc.) — must be honored.
        if name in inst:
            return inst[name]
        raise AttributeError(name)


def _build_builtin_memory_store(config: dict):
    """Return (store, memory_enabled, user_profile_enabled) for the frontend TUI.

    Mirrors agent/agent_init.py::_init_memory so the MEMORY section is populated
    from the same ~/.hermes/memories/MEMORY.md + USER.md the CLI uses. Never
    raises: memory is optional and must not break prompt building.
    """
    if not isinstance(config, dict):
        config = {}
    try:
        from contextlib import suppress

        from tools.memory_tool import (
            MemoryStore, get_builtin_memory_config, get_builtin_memory_store_flags,
        )
        agent_cfg = config.get("agent") or {}
        mem_config = get_builtin_memory_config(agent_cfg)
        mem_enabled, user_enabled = get_builtin_memory_store_flags(agent_cfg)
        if not (mem_enabled or user_enabled):
            return None, False, False
        store = MemoryStore(
            memory_char_limit=mem_config.get("memory_char_limit", 2200),
            user_char_limit=mem_config.get("user_char_limit", 1375),
            memory_enabled=mem_enabled,
            user_profile_enabled=user_enabled,
        )
        store.load_from_disk()
        return store, mem_enabled, user_enabled
    except Exception:
        # Memory is optional — don't break prompt building.
        return None, False, False


# ── Session-scoped builder ───────────────────────────────────────────────


class SessionPromptBuilder:
    """Owns ONE adapter for the lifetime of an AI session.

    build_system_prompt() caches its result on the adapter (upstream protocol,
    "never re-rendered mid-session"), so we hold the adapter across turns and
    expose the prompt once built.
    """

    def __init__(self, ctx: PromptContext):
        self._adapter = PromptAgentAdapter(ctx)
        from agent.system_prompt import build_system_prompt

        self._system_prompt = build_system_prompt(self._adapter)

    @property
    def system_prompt(self) -> str:
        return self._system_prompt


# ── Wire-format conversion ───────────────────────────────────────────────


def _strip_prompt_cache_key(kwargs: dict) -> None:
    """Remove any prompt_cache_key upstream added.

    Upstream's chat_completions transport auto-adds a content-addressed
    prompt_cache_key for api.openai.com; we never want that in frontend
    requests — it can interfere with arbitrary servers or tests.
    """
    kwargs.pop("prompt_cache_key", None)
    extra = kwargs.get("extra_body")
    if isinstance(extra, dict):
        extra.pop("prompt_cache_key", None)


def build_api_kwargs(
    api_mode: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    **params,
) -> dict:
    """Convert canonical OpenAI-style messages into protocol-native kwargs.

    Returns a plain JSON-serializable dict ready to be POSTed by the
    frontend's own HTTP layer. No I/O, no SDK clients created.
    Any prompt_cache_key added upstream is stripped.
    """
    from agent.transports import get_transport

    transport = get_transport(api_mode)
    if transport is None:
        raise ValueError(f"no upstream transport registered for api_mode={api_mode!r}")
    kwargs = transport.build_kwargs(model=model, messages=messages, tools=tools, **params)
    _strip_prompt_cache_key(kwargs)
    return kwargs


# ── Config ───────────────────────────────────────────────────────────────


def load_frontend_config() -> dict:
    """Load config exactly like upstream does (merged, env-expanded).

    Read-only handle: do NOT mutate the returned dict or its nested structures.
    """
    from hermes_cli.config import load_config_readonly

    return load_config_readonly()


# ── Standalone check ─────────────────────────────────────────────────────


def main() -> int:
    """Verify the bridge end-to-end: build a prompt, show structure summary."""
    ctx = PromptContext(
        model="prompt-bridge-check",
        hermes_home=Path.home() / ".hermes",
        cwd=str(Path.cwd()),
        session_id="bridge-self-check",
        valid_tool_names={"memory", "skill_view", "terminal"},
        config=load_frontend_config(),
    )
    builder = SessionPromptBuilder(ctx)
    prompt = builder.system_prompt
    print(f"[prompt_bridge] OK — system prompt: {len(prompt)} chars")

    checks = {
        "identity": "Fortuna Superhermes" in prompt or "Superhermes" in prompt,
        "memory_section": "MEMORY" in prompt,
        "skills_index": "skill_view" in prompt or "Skills" in prompt,
        "environment": "environment" in prompt.lower(),
    }
    for name, ok in checks.items():
        print(f"[prompt_bridge]   {'ok' if ok else 'MISSING'}  {name}")

    # Wire-format smoke check (no network).
    kw = build_api_kwargs(
        "chat_completions", "test-model", [{"role": "user", "content": "hi"}],
    )
    print(f"[prompt_bridge] chat_completions kwargs keys: {sorted(kw.keys())}")
    ak = build_api_kwargs("anthropic_messages", "test-model", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ])
    print(f"[prompt_bridge] anthropic kwargs keys: {sorted(ak.keys())}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
