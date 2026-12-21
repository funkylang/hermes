"""new_memory_tool.py - Tagged memory system for superhermes (Sisyphus test agent).

This is a self-contained implementation that doesn't modify core hermes.
Features:
- Four memory files: MEMORY.md, USER.md, RULES.md, HISTORY.md
- Tagged entries with unique topic tags per file
- Configurable limits per file
- Entry size limits: 512 chars (warn) / 1024 chars (reject) for non-history
- Grace rule: can add one complete entry when not already over limit
- HISTORY.md: free growth, ~8KiB tail injection, auto-timestamps

Usage in superhermes.py:
    from frontend.new_memory_tool import NewMemoryTool
    memory = NewMemoryTool()
    # Replace tool definition and handle dispatch
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Configuration ────────────────────────────────────────────────────────


@dataclass
class MemoryConfig:
    """Configuration for the tagged memory system."""
    # Base directory for memory files (defaults to ~/.hermes/memories)
    base_dir: str = field(default_factory=lambda: str(Path.home() / ".hermes" / "memories"))
    
    # Per-file total size limits in characters
    file_limits: Dict[str, int] = field(default_factory=lambda: {
        "MEMORY.md": 8000,      # Scratch pad - moderate
        "USER.md": 4000,        # User profile - smaller
        "RULES.md": 6000,       # Stable rules - larger
        "HISTORY.md": 1000000,  # Archive - effectively unlimited
    })
    
    # HISTORY.md injection window (last N characters shown in prompt)
    history_injection_bytes: int = 8192
    
    # Per-entry size limits for non-history files
    entry_soft_limit: int = 512    # Warn if entry exceeds this
    entry_hard_limit: int = 1024   # Reject if entry exceeds this
    
    # File targets (canonical names)
    MEMORY = "MEMORY.md"
    USER = "USER.md"
    RULES = "RULES.md"
    HISTORY = "HISTORY.md"


# ── Data structures ──────────────────────────────────────────────────────


@dataclass
class MemoryEntry:
    """A single tagged memory entry."""
    tag: str
    content: str
    timestamp: float  # Unix timestamp, auto-set for HISTORY
    
    def to_dict(self) -> dict:
        result = {
            "tag": self.tag,
            "content": self.content,
            "length": len(self.content),
        }
        if self.timestamp:
            result["timestamp"] = self.timestamp
            result["time"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.timestamp))
        return result


# ── Core memory store ────────────────────────────────────────────────────


class NewMemoryTool:
    """Tagged memory system with all four files and your specified behaviors."""
    
    # Environment variable that must be set for this tool to activate.
    ENABLE_ENV_VAR = "HERMES_USE_TAGGED_MEMORY"
    
    def __init__(self, config: MemoryConfig | None = None):
        # Check the enable flag - prevents accidental activation in non-superhermes sessions.
        if os.environ.get(self.ENABLE_ENV_VAR) != "1":
            raise RuntimeError(
                f"NewMemoryTool requires {self.ENABLE_ENV_VAR}=1 to be set. "
                f"This tool is intended for superhermes.py only."
            )
        
        self.config = config or MemoryConfig()
        os.makedirs(self.config.base_dir, exist_ok=True)
        
        # In-memory cache of entries per file (loaded from disk on startup)
        self._entries: Dict[str, List[MemoryEntry]] = {}
        
        # Load existing entries from disk
        self._load_all_files()
    
    def _file_path(self, filename: str) -> Path:
        """Get the path to a memory file."""
        return Path(self.config.base_dir) / filename
    
    def _parse_tagged_content(self, content: str) -> List[MemoryEntry]:
        """Parse tagged entries from file content.
        
        Format: @tag: content...
        Entries are separated by blank lines or the § delimiter.
        """
        if not content.strip():
            return []
        
        # Split on § (the existing delimiter) if present, otherwise on blank lines
        if "§" in content:
            raw_entries = [e.strip() for e in content.split("§") if e.strip()]
        else:
            # No § delimiters - treat each non-blank block as an entry
            blocks = content.split("\n\n")
            raw_entries = [b.strip() for b in blocks if b.strip()]
        
        entries = []
        for raw in raw_entries:
            # Check if it has a @tag prefix
            if raw.startswith("@"):
                # Format: @tag: content
                colon_pos = raw.find(":")
                if colon_pos != -1:
                    tag = raw[1:colon_pos].strip()
                    entry_content = raw[colon_pos+1:].strip()
                else:
                    # Tag without colon (just @tag)
                    tag = raw.lstrip("@").strip()
                    entry_content = ""
                
                entries.append(MemoryEntry(
                    tag=tag,
                    content=entry_content,
                    timestamp=0  # Only HISTORY entries get timestamps from file
                ))
            else:
                # No tag - skip it (or assign a default tag?)
                # For now, we'll just not import untagged entries
                pass
        
        return entries
    
    def _serialize_entries(self, entries: List[MemoryEntry], filename: str) -> str:
        """Serialize entries to file format."""
        if not entries:
            return ""
        
        parts = []
        for entry in entries:
            # HISTORY.md gets timestamps
            if filename == self.config.HISTORY and entry.timestamp:
                timestamp_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.timestamp))
                parts.append(f"@{entry.tag} [{timestamp_str}]: {entry.content}")
            else:
                parts.append(f"@{entry.tag}: {entry.content}")
        
        return "§".join(parts)
    
    def _load_file(self, filename: str) -> None:
        """Load entries from a single file into cache."""
        path = self._file_path(filename)
        if not path.exists():
            self._entries[filename] = []
            return
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            
            entries = self._parse_tagged_content(content)
            
            # For HISTORY.md, extract timestamps from the format
            if filename == self.config.HISTORY:
                for i, entry in enumerate(entries):
                    # Look for timestamp in brackets after tag
                    import re
                    match = re.search(r'@\S+ \[(.+?)\]:', content)
                    if match and i < len(matches := re.findall(r'@\S+ \[(.+?)\]:', content)):
                        try:
                            entry.timestamp = time.mktime(time.strptime(matches[i], "%Y-%m-%d %H:%M"))
                        except:
                            pass
            
            self._entries[filename] = entries
        except Exception as e:
            print(f"Warning: Failed to load {filename}: {e}")
            self._entries[filename] = []
    
    def _load_all_files(self) -> None:
        """Load all memory files."""
        for filename in [self.config.MEMORY, self.config.USER, self.config.RULES, self.config.HISTORY]:
            self._load_file(filename)
    
    def _save_file(self, filename: str) -> None:
        """Save entries from cache to file."""
        path = self._file_path(filename)
        content = self._serialize_entries(self._entries.get(filename, []), filename)
        
        # Atomic write for safety
        tmp_path = path.with_suffix(f".{time.time()}.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(content)
            os.rename(tmp_path, path)
        except Exception as e:
            print(f"Warning: Failed to save {filename}: {e}")
            if tmp_path.exists():
                tmp_path.unlink()
    
    # ── Public API (the tool interface) ────────────────────────────────
    
    def get_tool_schema(self) -> dict:
        """Return the tool schema for the model API."""
        return {
            "type": "function",
            "function": {
                "name": "memory",
                "description": (
                    "Manage tagged memory entries across four files. Each entry has a unique topic tag.\n\n"
                    "Files and their purposes:\n"
                    "- MEMORY.md: Scratch pad for current work state (churns often)\n"
                    "- USER.md: User profile and preferences (stable facts about the user)\n"
                    "- RULES.md: Personal working rules and conventions (rarely changes)\n"
                    "- HISTORY.md: Archive of completed work with timestamps (read-only tail in prompt)\n\n"
                    "Address entries by their @tag, not by content matching. This works even when you can't remember exact text.\n\n"
                    "When over the file limit: REMOVE obsolete entries by tag to free space; don't just compress existing ones.\n\n"
                    "Entry size limits (except HISTORY): ~512 chars recommended, max 1024 chars."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "replace", "remove", "list"],
                            "description": (
                                "Action to perform: "
                                "'add' = create new entry, "
                                "'replace' = update existing entry by tag, "
                                "'remove' = delete entry by tag, "
                                "'list' = show all entries in a file"
                            )
                        },
                        "file": {
                            "type": "string",
                            "enum": ["MEMORY", "USER", "RULES", "HISTORY"],
                            "description": "Which memory file to operate on (MEMORY=scratch pad, USER=profile, RULES=conventions, HISTORY=archive)"
                        },
                        "tag": {
                            "type": "string",
                            "description": (
                                "Unique topic tag for the entry (e.g., 'repo_gate', 'llama_server_config'). "
                                "Required for add/replace/remove. Tags are case-insensitive within a file."
                            )
                        },
                        "content": {
                            "type": "string",
                            "description": "The entry content text. Required for add/replace. Max 1024 chars (except HISTORY)."
                        }
                    },
                    "required": ["action", "file"]
                }
            }
        }
    
    def handle_call(self, args: dict) -> str:
        """Handle a tool call. Returns JSON string response."""
        action = args.get("action")
        filename_param = args.get("file")
        
        # Map parameter to actual filename
        file_map = {
            "MEMORY": self.config.MEMORY,
            "USER": self.config.USER,
            "RULES": self.config.RULES,
            "HISTORY": self.config.HISTORY,
        }
        filename = file_map.get(filename_param)
        
        if not filename:
            return json.dumps({
                "success": False,
                "error": f"Invalid file '{filename_param}'. Use MEMORY, USER, RULES, or HISTORY."
            })
        
        try:
            if action == "add":
                result = self.add_entry(filename, args.get("tag"), args.get("content"))
            elif action == "replace":
                result = self.replace_entry(filename, args.get("tag"), args.get("content"))
            elif action == "remove":
                result = self.remove_entry(filename, args.get("tag"))
            elif action == "list":
                result = self.list_entries(filename)
            else:
                result = {
                    "success": False,
                    "error": f"Unknown action '{action}'. Use add, replace, remove, or list."
                }
        except Exception as e:
            result = {
                "success": False,
                "error": f"Memory operation failed: {str(e)}"
            }
        
        return json.dumps(result, indent=2)
    
    def add_entry(self, filename: str, tag: Optional[str], content: Optional[str]) -> dict:
        """Add a new entry with a unique tag."""
        if not tag:
            return {"success": False, "error": "Tag is required for adding an entry."}
        
        if not content or not content.strip():
            return {"success": False, "error": "Content is required for adding an entry."}
        
        # Check entry size limits (except HISTORY)
        if filename != self.config.HISTORY:
            content_len = len(content)
            if content_len > self.config.entry_hard_limit:
                return {
                    "success": False,
                    "error": (
                        f"Entry rejected: {content_len} chars exceeds hard limit of "
                        f"{self.config.entry_hard_limit} chars. Split into smaller entries."
                    )
                }
        
        # Check if tag already exists in this file
        existing_entries = self._entries.get(filename, [])
        for entry in existing_entries:
            if entry.tag.lower() == tag.lower():
                return {
                    "success": False,
                    "error": (
                        f"Tag '{tag}' already exists in {filename}. "
                        f"Use action='replace' to update it, or choose a different tag."
                    )
                }
        
        # Check file limit and grace rule
        current_size = sum(len(e.content) for e in existing_entries)
        file_limit = self.config.file_limits.get(filename, 100000)
        
        is_over_limit_before = current_size >= file_limit
        will_exceed = current_size + len(content) > file_limit
        
        if is_over_limit_before:
            return {
                "success": False,
                "error": (
                    f"Cannot add: {filename} is already over its limit ({current_size:,}/{file_limit:,} chars). "
                    f"Remove obsolete entries first to free space."
                )
            }
        
        if will_exceed:
            # Grace rule: allow one more entry even if it slightly exceeds
            pass  # Continue - this is the grace case
        
        # Create timestamp for HISTORY entries
        timestamp = time.time() if filename == self.config.HISTORY else 0
        
        new_entry = MemoryEntry(tag=tag, content=content.strip(), timestamp=timestamp)
        
        # Add to cache
        existing_entries.append(new_entry)
        self._entries[filename] = existing_entries
        
        # Persist to disk
        self._save_file(filename)
        
        # Calculate usage for response
        new_size = sum(len(e.content) for e in self._entries.get(filename, []))
        
        warnings = []
        if filename != self.config.HISTORY and len(content) > self.config.entry_soft_limit:
            warnings.append(
                f"Warning: Entry is {len(content)} chars (exceeds recommended {self.config.entry_soft_limit} chars)."
            )
        
        response = {
            "success": True,
            "message": f"Entry @{tag} added to {filename}.",
            "file": filename_param_from_filename(filename, self.config),
            "usage": f"{new_size:,}/{file_limit:,} chars",
            "entry_count": len(self._entries.get(filename, [])),
        }
        
        if warnings:
            response["warnings"] = warnings
        
        return response
    
    def replace_entry(self, filename: str, tag: Optional[str], content: Optional[str]) -> dict:
        """Replace an existing entry by tag."""
        if not tag:
            return {"success": False, "error": "Tag is required to locate the entry."}
        
        if not content or not content.strip():
            return {"success": False, "error": "Content is required to replace an entry."}
        
        # Check entry size limits (except HISTORY)
        if filename != self.config.HISTORY:
            content_len = len(content)
            if content_len > self.config.entry_hard_limit:
                return {
                    "success": False,
                    "error": (
                        f"Entry rejected: {content_len} chars exceeds hard limit of "
                        f"{self.config.entry_hard_limit} chars. Split into smaller entries."
                    )
                }
        
        # Find the entry by tag
        existing_entries = self._entries.get(filename, [])
        target_entry = None
        for i, entry in enumerate(existing_entries):
            if entry.tag.lower() == tag.lower():
                target_entry = entry
                entry_index = i
                break
        
        if not target_entry:
            # List available tags for the error message
            available_tags = [e.tag for e in existing_entries][:10]
            return {
                "success": False,
                "error": (
                    f"No entry found with tag '{tag}'. "
                    f"Available tags: {', '.join(available_tags) if available_tags else '(none)'}"
                )
            }
        
        # Preserve timestamp for HISTORY entries when replacing
        timestamp = target_entry.timestamp if filename == self.config.HISTORY else 0
        
        new_entry = MemoryEntry(tag=target_entry.tag, content=content.strip(), timestamp=timestamp)
        
        # Replace in cache
        existing_entries[entry_index] = new_entry
        self._entries[filename] = existing_entries
        
        # Persist to disk
        self._save_file(filename)
        
        # Calculate usage for response
        new_size = sum(len(e.content) for e in self._entries.get(filename, []))
        file_limit = self.config.file_limits.get(filename, 100000)
        
        warnings = []
        if filename != self.config.HISTORY and len(content) > self.config.entry_soft_limit:
            warnings.append(
                f"Warning: Entry is {len(content)} chars (exceeds recommended {self.config.entry_soft_limit} chars)."
            )
        
        response = {
            "success": True,
            "message": f"Entry @{target_entry.tag} replaced in {filename}.",
            "file": filename_param_from_filename(filename, self.config),
            "usage": f"{new_size:,}/{file_limit:,} chars",
            "entry_count": len(self._entries.get(filename, [])),
        }
        
        if warnings:
            response["warnings"] = warnings
        
        return response
    
    def remove_entry(self, filename: str, tag: Optional[str]) -> dict:
        """Remove an entry by tag."""
        if not tag:
            return {"success": False, "error": "Tag is required to locate the entry."}
        
        existing_entries = self._entries.get(filename, [])
        entries_to_remove = [e for e in existing_entries if e.tag.lower() == tag.lower()]
        
        if not entries_to_remove:
            available_tags = [e.tag for e in existing_entries][:10]
            return {
                "success": False,
                "error": (
                    f"No entry found with tag '{tag}'. "
                    f"Available tags: {', '.join(available_tags) if available_tags else '(none)'}"
                )
            }
        
        removed_entry = entries_to_remove[0]
        
        # Remove from cache
        self._entries[filename] = [e for e in existing_entries if e.tag.lower() != tag.lower()]
        
        # Persist to disk
        self._save_file(filename)
        
        new_size = sum(len(e.content) for e in self._entries.get(filename, []))
        file_limit = self.config.file_limits.get(filename, 100000)
        
        return {
            "success": True,
            "message": f"Entry @{removed_entry.tag} removed from {filename}.",
            "file": filename_param_from_filename(filename, self.config),
            "usage": f"{new_size:,}/{file_limit:,} chars",
            "entry_count": len(self._entries.get(filename, [])),
        }
    
    def list_entries(self, filename: str) -> dict:
        """List all entries in a file."""
        if filename == self.config.HISTORY:
            # For HISTORY, only show the last ~8KB (the injection window)
            return self._list_history_tail()
        
        entries = self._entries.get(filename, [])
        file_limit = self.config.file_limits.get(filename, 100000)
        current_size = sum(len(e.content) for e in entries)
        
        entry_list = [
            {
                "tag": e.tag,
                "content_preview": e.content[:100] + ("..." if len(e.content) > 100 else ""),
                "length": len(e.content),
            }
            for e in entries
        ]
        
        return {
            "success": True,
            "file": filename_param_from_filename(filename, self.config),
            "usage": f"{current_size:,}/{file_limit:,} chars",
            "entry_count": len(entries),
            "entries": entry_list
        }
    
    def _list_history_tail(self) -> dict:
        """Return only the tail of HISTORY entries (last ~8KB)."""
        entries = self._entries.get(self.config.HISTORY, [])
        
        # Calculate which entries fit in the injection window
        injection_limit = self.config.history_injection_bytes
        selected_entries = []
        current_size = 0
        
        # Take from the end (most recent first)
        for entry in reversed(entries):
            entry_size = len(f"@{entry.tag}: {entry.content}")
            if current_size + entry_size > injection_limit and selected_entries:
                break
            selected_entries.append(entry)
            current_size += entry_size
        
        selected_entries.reverse()  # Restore chronological order
        
        total_history_size = sum(len(e.content) for e in entries)
        
        entry_list = []
        for e in selected_entries:
            timestamp_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(e.timestamp)) if e.timestamp else ""
            entry_list.append({
                "tag": e.tag,
                "timestamp": timestamp_str,
                "content": e.content[:200] + ("..." if len(e.content) > 200 else ""),
            })
        
        result = {
            "success": True,
            "file": "HISTORY",
            "usage": f"{total_history_size:,} chars total",
            "showing_tail": f"{current_size:,} chars (last {len(selected_entries)} entries)",
            "entry_count_total": len(entries),
            "entries": entry_list,
        }
        
        if current_size < total_history_size:
            result["note"] = (
                f"Showing only the last ~8KB of HISTORY.md. "
                f"To see older entries, use read_file on ~/.hermes/memories/HISTORY.md directly."
            )
        
        return result
    
    # ── System prompt generation ────────────────────────────────────────
    
    def generate_prompt_blocks(self) -> List[Tuple[str, str]]:
        """Generate the memory blocks for the system prompt.
        
        Returns a list of (block_text, filename_label) tuples in assembly order.
        """
        blocks = []
        
        # RULES.md (stable, injected first)
        if self._entries.get(self.config.RULES):
            rules_content = "\n".join(
                [f"@{e.tag}: {e.content}" for e in self._entries[self.config.RULES]]
            )
            blocks.append((rules_content, "~/.hermes/memories/RULES.md"))
        
        # HISTORY.md tail (last ~8KB)
        if self._entries.get(self.config.HISTORY):
            history_block = self._format_history_for_prompt()
            if history_block:
                blocks.append((history_block, "~/.hermes/memories/HISTORY.md (tail)"))
        
        # USER.md
        if self._entries.get(self.config.USER):
            user_content = "\n".join(
                [f"@{e.tag}: {e.content}" for e in self._entries[self.config.USER]]
            )
            blocks.append((user_content, "~/.hermes/memories/USER.md"))
        
        # MEMORY.md (scratch pad, injected last)
        if self._entries.get(self.config.MEMORY):
            memory_content = "\n".join(
                [f"@{e.tag}: {e.content}" for e in self._entries[self.config.MEMORY]]
            )
            blocks.append((memory_content, "~/.hermes/memories/MEMORY.md"))
        
        return blocks
    
    def _format_history_for_prompt(self) -> str:
        """Format HISTORY.md tail for prompt injection (~8KB window)."""
        entries = self._entries.get(self.config.HISTORY, [])
        
        if not entries:
            return ""
        
        injection_limit = self.config.history_injection_bytes
        selected_entries = []
        current_size = 0
        
        # Take from the end (most recent)
        for entry in reversed(entries):
            timestamp_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.timestamp)) if entry.timestamp else ""
            entry_text = f"@{entry.tag} [{timestamp_str}]: {entry.content}" if timestamp_str else f"@{entry.tag}: {entry.content}"
            entry_size = len(entry_text)
            
            if current_size + entry_size > injection_limit and selected_entries:
                break
            
            selected_entries.append(entry_text)
            current_size += entry_size
        
        # Reverse back to chronological order
        selected_entries.reverse()
        
        header = f"HISTORY (last ~{injection_limit//1024}KB)"
        separator = "═" * 46
        return f"{separator}\n{header}\n{separator}\n" + "\n".join(selected_entries)


# ── Helper functions ─────────────────────────────────────────────────────


def filename_param_from_filename(filename: str, config: MemoryConfig) -> str:
    """Map actual filename to parameter name (MEMORY.md -> MEMORY)."""
    for param, actual in [
        ("MEMORY", config.MEMORY),
        ("USER", config.USER),
        ("RULES", config.RULES),
        ("HISTORY", config.HISTORY),
    ]:
        if filename == actual:
            return param
    return filename


# ── Self-test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("NewMemoryTool self-test:")
    
    # Use a temp directory for testing
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config = MemoryConfig(base_dir=tmpdir)
        mem_tool = NewMemoryTool(config=config)
        
        print(f"\n1. Adding entries...")
        result = json.loads(mem_tool.handle_call({
            "action": "add",
            "file": "MEMORY",
            "tag": "test_task",
            "content": "Working on superhermes tagged memory implementation"
        }))
        print(f"   {json.dumps(result, indent=2)}")
        
        result = json.loads(mem_tool.handle_call({
            "action": "add",
            "file": "RULES",
            "tag": "repo_gate",
            "content": "NEVER push without explicit user approval."
        }))
        print(f"   {json.dumps(result, indent=2)}")
        
        print(f"\n2. Listing entries...")
        result = json.loads(mem_tool.handle_call({
            "action": "list",
            "file": "MEMORY"
        }))
        print(f"   {json.dumps(result, indent=2)}")
        
        print(f"\n3. Generating prompt blocks...")
        blocks = mem_tool.generate_prompt_blocks()
        for block_text, label in blocks:
            print(f"\n--- {label} ---")
            print(block_text[:200] + "..." if len(block_text) > 200 else block_text)
        
        print(f"\nTest complete. Temp files created in: {tmpdir}")
