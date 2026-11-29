#!/usr/bin/env python3
"""test_real_prompt.py — Test if we can use real Hermes prompt building."""

import sys

# Add hermes repo to path
sys.path.insert(0, "/home/agents/workspace/hermes/repo")

try:
    # Try importing from prompt_builder
    from agent.prompt_builder import (
        DEFAULT_AGENT_IDENTITY,
        build_environment_hints,
        load_soul_md
    )
    
    print("✓ Successfully imported prompt_builder functions\n", file=sys.stderr)
    
    # Build a simple system prompt using real Hermes code
    parts = []
    
    # Add agent identity
    if DEFAULT_AGENT_IDENTITY:
        parts.append(f"[IDENTITY]\n{DEFAULT_AGENT_IDENTITY}")
        print(f"✓ Added identity ({len(DEFAULT_AGENT_IDENTITY)} chars)", file=sys.stderr)
    
    # Add SOUL.md content if it exists
    soul_md = load_soul_md()
    if soul_md:
        parts.append(f"\n[SOUL.md]\n{soul_md}")
        print(f"✓ Added SOUL.md ({len(soul_md)} chars)", file=sys.stderr)
    else:
        print("✗ No SOUL.md found", file=sys.stderr)
    
    # Add environment hints
    env_hints = build_environment_hints()
    if env_hints:
        parts.append(f"\n[ENVIRONMENT]\n{env_hints}")
        print(f"✓ Added environment hints ({len(env_hints)} chars)", file=sys.stderr)
    
    # Combine into system prompt
    system_prompt = "\n\n".join(parts)
    
    print(f"\n✓ Built complete system prompt ({len(system_prompt)} chars)\n", file=sys.stderr)
    print("First 500 chars:")
    print("-" * 40)
    print(system_prompt[:500])
    print("-" * 40)

except ImportError as e:
    print(f"\n✗ Import failed: {e}", file=sys.stderr)
    sys.exit(1)

