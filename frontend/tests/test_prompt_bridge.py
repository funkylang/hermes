#!/usr/bin/env python3
"""test_prompt_bridge.py — Regression tests for the frontend prompt bridge.

Run from the repo root with the hermes venv:
    .venv/bin/python frontend/tests/test_prompt_bridge.py
(or via pytest, which discovers the test_* functions)

Three groups:
  1. contract probe  — fails if upstream starts requiring attributes our
                       PromptAgentAdapter doesn't provide (drift detection)
  2. end-to-end      — full prompt build via the bridge, component checks
  3. wire format     — transports produce valid protocol-native payloads
"""

from __future__ import annotations

import sys
from pathlib import Path

# Bridge lives in frontend/ — put it on the path so `import prompt_bridge`
# works no matter where we run from. prompt_bridge itself bootstraps repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _use_venv() -> None:
    """The bridge needs the repo's venv deps (ruamel.yaml etc.). Detect and fail loudly."""
    try:
        import ruamel.yaml  # noqa: F401
    except ImportError:
        sys.exit(
            "test_prompt_bridge: ruamel.yaml missing — run with the hermes repo venv:\n"
            f"  {REPO_ROOT}/.venv/bin/python frontend/tests/test_prompt_bridge.py"
        )


_use_venv()

import prompt_bridge as pb  # noqa: E402  (after sys.path setup)
from agent.system_prompt import build_system_prompt  # noqa: E402


# ── 1. Contract probe ────────────────────────────────────────────────────


def test_contract_still_matches_upstream() -> None:
    """Strict probe with exactly the adapter's contract; any new required attr
    upstream added will raise AttributeError and fail this test (drift signal).
    Fix = extend PromptAgentAdapter._CONTRACT_FIELDS / __init__ accordingly."""

    class StrictContractProbe:
        def __init__(self, ctx):
            self.__dict__["_ctx"] = ctx
            # same private attrs the adapter provides
            self.__dict__["_tool_use_enforcement"] = ctx.tool_use_enforcement
            self.__dict__["_memory_store"] = None
            self.__dict__["_memory_enabled"] = False
            self.__dict__["_user_profile_enabled"] = False
            self.__dict__["_memory_manager"] = None
            self.__dict__["pass_session_id"] = None
            self.__dict__["is_subagent"] = False

        def __getattribute__(self, name):
            if (name.startswith("__") and name.endswith("__")) or name == "_ctx":
                return object.__getattribute__(self, name)
            inst = object.__getattribute__(self, "__dict__")
            if name in pb.PromptAgentAdapter._CONTRACT_FIELDS:
                return getattr(inst["_ctx"], name)
            if name in inst:
                return inst[name]
            raise AttributeError(name)

    ctx = pb.PromptContext(
        model="contract-probe",
        hermes_home=Path.home() / ".hermes",
        cwd=str(REPO_ROOT),
        session_id="contract-probe-test",
        valid_tool_names={"memory", "skill_view"},
        config={},
    )
    try:
        build_system_prompt(StrictContractProbe(ctx))
    except AttributeError as e:
        attr = str(e).split("'")[-2] if "'" in str(e) else "?"
        raise AssertionError(
            f"UPSTREAM CONTRACT DRIFT: build_system_prompt now requires "
            f"'{attr}' which PromptAgentAdapter doesn't provide. "
            f"Extend the adapter (see concepts/frontend-prompt-adapter-concept.txt)."
        ) from e


# ── 2. End-to-end prompt build ───────────────────────────────────────────

def _get_expected_identity_markers(hermes_home: Path) -> tuple[str, ...]:
    """Determine what identity content should appear in the system prompt.
    
    Returns a tuple of strings where at least one must be present in the prompt
    for the identity check to pass. This makes the test work across different
    agent configurations (Fortuna, default Hermes, custom SOUL.md, etc.).
    """
    markers = []
    
    # 1. Check if SOUL.md exists and use its first meaningful content
    soul_path = hermes_home / "SOUL.md"
    if soul_path.exists():
        try:
            soul_content = soul_path.read_text(encoding="utf-8")
            # Get the first non-empty, non-comment line (first 50 chars for matching)
            lines = [l.strip() for l in soul_content.splitlines() 
                    if l.strip() and not l.strip().startswith("#")]
            if lines:
                markers.append(lines[0][:50])
        except Exception:
            pass
    
    # 2. Also check for the default fallback identity
    try:
        from agent.prompt_builder import DEFAULT_AGENT_IDENTITY
        markers.append(DEFAULT_AGENT_IDENTITY[:50])
    except ImportError:
        # If we can't import, use a generic marker that's in the known fallback
        markers.append("You are Hermes Agent")
    
    return tuple(markers) if markers else ("You are",)


_EXPECTED_COMPONENTS = {
    "identity": None,  # will be set dynamically in test function
    "memory_section": lambda p: "MEMORY (your personal notes)" in p
        or "MEMORY.md" in p,
    "skills_index": lambda p: "skill_view" in p or "available_skills" in p,
    "environment": lambda p: "environment" in p.lower() or "workspace" in p.lower(),
}


def test_build_system_prompt_end_to_end() -> None:
    ctx = pb.PromptContext(
        model="e2e-test-model",
        hermes_home=Path.home() / ".hermes",
        cwd=str(REPO_ROOT),
        session_id="e2e-test-session",
        valid_tool_names={"memory", "skill_view", "terminal"},
        config={},  # keep hermetic: config-loaded variant covered by bridge self-check
    )
    builder = pb.SessionPromptBuilder(ctx)
    prompt = builder.system_prompt

    assert len(prompt) > 5000, f"prompt suspiciously short: {len(prompt)} chars"
    
    # Build identity checker dynamically based on expected markers
    identity_markers = _get_expected_identity_markers(ctx.hermes_home)
    
    for name, check in _EXPECTED_COMPONENTS.items():
        if name == "identity":
            # At least one of the expected identity markers must be present
            assert any(marker in prompt for marker in identity_markers), (
                f"missing expected identity component. Looked for: {identity_markers}"
            )
        else:
            assert check(prompt), f"missing expected component: {name}"

    # Cache protocol: same adapter must serve the identical cached prompt.
    again = build_system_prompt(builder._adapter)
    assert again == prompt, "upstream cache protocol not honored on re-call"


# ── 3. Wire-format conversion ────────────────────────────────────────────

_CONVERSATION = [
    {"role": "system", "content": "You are Hermes."},
    {"role": "user", "content": "Read the file."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "x.txt"}'}},
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
]


def test_chat_completions_kwargs() -> None:
    kw = pb.build_api_kwargs("chat_completions", "test-model", _CONVERSATION)
    assert kw["model"] == "test-model"
    assert kw["messages"][0]["role"] == "system"
    # strict providers reject persistence sidecars — conversion must strip them
    for msg in kw["messages"]:
        for forbidden in ("api_content", "tool_name"):
            assert forbidden not in msg, f"internal field leaked: {forbidden}"


def test_anthropic_kwargs_and_tool_blocks() -> None:
    kw = pb.build_api_kwargs("anthropic_messages", "test-model", _CONVERSATION)
    # system prompt must be extracted into its own parameter
    assert kw.get("system"), "anthropic kwargs missing 'system' field"
    assert all(m["role"] != "system" for m in kw["messages"])
    # tool_call → tool_use block, tool result → tool_result block with same id
    roles = [(m["role"], [b["type"] if isinstance(b, dict) else None
                          for b in (m["content"] if isinstance(m["content"], list) else [])]
              ) for m in kw["messages"]]
    assert ("assistant", ["tool_use"]) in roles or \
        any("tool_use" in str(r[1]) for r in roles), f"no tool_use block: {roles}"
    assert any("tool_result" in str(r[1]) for r in roles), f"no tool_result block: {roles}"


def test_unknown_api_mode_raises() -> None:
    try:
        pb.build_api_kwargs("definitely_not_a_mode", "m", [])
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown api_mode")


def test_no_prompt_cache_key_leaks() -> None:
    """We never want a prompt_cache_key in frontend requests — it can interfere
    with arbitrary servers or tests. Verify upstream's auto-add is stripped."""
    # Force the condition upstream uses (api.openai.com triggers it)
    for api_mode, kwargs_in in [
        ("chat_completions", dict(base_url="https://api.openai.com/v1")),
        ("chat_completions", dict()),  # also without base_url
    ]:
        kw = pb.build_api_kwargs(
            api_mode, "gpt-4o", [{"role": "user", "content": "hi"}], **kwargs_in,
        )
        assert "prompt_cache_key" not in kw, (
            f"prompt_cache_key leaked (top-level) for {api_mode} {kwargs_in}"
        )
        extra = kw.get("extra_body")
        if isinstance(extra, dict):
            assert "prompt_cache_key" not in extra, (
                f"prompt_cache_key leaked (extra_body) for {api_mode} {kwargs_in}"
            )


def test_explicit_prompt_cache_key_is_sent_verbatim() -> None:
    """The per-agent identity key (config model.prompt_cache_key, UUID — see
    concepts/prompt-cache-key.txt) IS sent top-level verbatim when the
    caller supplies it; the strip only removes UPSTREAM's auto-added key.
    Also verifies a whitespace-only key is treated as absent."""
    key = "6f1e2c4a-9b3d-4e5f-a1c2-d8e7f0b9a123"
    kw = pb.build_api_kwargs(
        "chat_completions", "gpt-4o", [{"role": "user", "content": "hi"}],
        base_url="https://api.openai.com/v1",
        prompt_cache_key=key,
    )
    assert kw.get("prompt_cache_key") == key, (
        f"explicit key missing or wrong: {kw.get(chr(39)+chr(112)+chr(114)+chr(111)+chr(109)+chr(112)+chr(116)+chr(95)+chr(99)+chr(97)+chr(99)+chr(104)+chr(101)+chr(95)+chr(107)+chr(101)+chr(121)+chr(39))!r}"
    )
    # Whitespace-only -> treated as absent (contract: non-empty string).
    kw2 = pb.build_api_kwargs(
        "chat_completions", "gpt-4o", [{"role": "user", "content": "hi"}],
        prompt_cache_key="   ",
    )
    assert "prompt_cache_key" not in kw2, "whitespace-only key must not be sent"
# ── runner ───────────────────────────────────────────────────────────────

def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
