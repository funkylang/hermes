#!/usr/bin/env python3
"""test_simple_prompt.py — Simple test to load real SOUL.md file."""

import sys
from pathlib import Path

# Find the HERMES_HOME directory
hermes_home = Path.home() / ".hermes"
soul_md_path = hermes_home / "SOUL.md"

print(f"Looking for SOUL.md at: {soul_md_path}\n", file=sys.stderr)

if soul_md_path.exists():
    try:
        # Load SOUL.md directly
        with open(soul_md_path, 'r', encoding='utf-8') as f:
            soul_md_content = f.read()
        
        print(f"✓ Successfully loaded SOUL.md ({len(soul_md_content)} chars)", file=sys.stderr)
        print("\nFirst 300 chars of SOUL.md:")
        print("-" * 40)
        print(soul_md_content[:300])
        print("-" * 40)
        
    except Exception as e:
        print(f"\n✗ Failed to read SOUL.md: {e}", file=sys.stderr)
        sys.exit(1)

else:
    print(f"✗ SOUL.md not found at expected path", file=sys.stderr)
    # Try to use the default identity instead
    print("\nUsing DEFAULT_AGENT_IDENTITY_FALLBACK:", file=sys.stderr)
    fallback_identity = (
        "You are Hermes Agent, built by Nous Research. Be direct: match the length of "
        "your reply to the weight of the ask — a one-line question gets a one-line answer, "
        "and finished work gets a short report of what changed, what's verified, and what's left."
    )
    print(fallback_identity)
