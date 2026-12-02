"""End-to-end tests for the /restart command's relaunch arming path.

Drives ``HermesCLI.process_command("/restart ...")`` against a minimal stand-in
and verifies:

1. A confirmed /restart arms ``_pending_relaunch`` as ``(["--replay", "N+M"], True)``
   (explicit counts, inherited flags preserved) and returns False so the REPL exits.
2. The parsed counts match the argument syntax ('5', '+3', '2+5'; bare = 0+16 default).
3. A cancelled confirmation leaves ``_pending_relaunch`` untouched (None).
4. Inline-skip tokens (now/--yes/-y) bypass the modal, like /new and /reset.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch


def _make_cli_stub(modal_response=None):
    """Build a minimal HermesCLI-shaped object that can run ``process_command``
    for /restart without spinning up a real TUI."""
    from cli import HermesCLI

    self_ = SimpleNamespace(
        agent=None,
        _app=None,
        _prompt_text_input_modal=modal_response or (lambda **_kw: (_ for _ in ()).throw(
            AssertionError("modal must not be invoked when inline-skip token present"))),
        _pending_relaunch=None,
        console=SimpleNamespace(clear=lambda: None),
        compact=False,
        model="stub-model",
        session_id="stub-session",
        enabled_toolsets=[],
        _session_db=None,
    )
    self_._split_destructive_skip = HermesCLI._split_destructive_skip
    self_._normalize_slash_confirm_choice = HermesCLI._normalize_slash_confirm_choice.__get__(
        self_, type(self_))
    self_._confirm_destructive_slash = HermesCLI._confirm_destructive_slash.__get__(
        self_, type(self_))
    self_._slash_handler = HermesCLI._slash_handler
    self_._slash_metrics_surface = HermesCLI._slash_metrics_surface
    self_._cmd_restart = HermesCLI._cmd_restart.__get__(self_, type(self_))
    self_.process_command = HermesCLI.process_command.__get__(self_, type(self_))
    return self_


def _run(cmd: str, modal_response=None):
    """Run a /restart command through the dispatch and return ``(handled, cli_stub)``."""
    self_ = _make_cli_stub(modal_response)
    with patch(
        "cli.load_cli_config",
        return_value={"approvals": {"destructive_slash_confirm": True}},
    ):
        handled = self_.process_command(cmd)
    return handled, self_


def test_restart_now_arms_default_replay():
    """``/restart now`` skips the modal, arms --replay 0+16, and exits the REPL."""
    handled, self_ = _run("/restart now")
    assert not handled, "armed restart must return False so the process loop exits"
    assert self_._pending_relaunch == ["--replay", "0+16"], self_._pending_relaunch


def test_restart_yes_with_counts():
    """``/restart --yes 2+5`` arms exactly ['--replay', '2+5']."""
    handled, self_ = _run("/restart --yes 2+5")
    assert not handled
    assert self_._pending_relaunch == ["--replay", "2+5"], self_._pending_relaunch


def test_restart_bare_number_is_tail():
    """``/restart now 5`` treats the bare number as a tail count -> 0+5."""
    handled, self_ = _run("/restart now 5")
    assert not handled
    assert self_._pending_relaunch == ["--replay", "0+5"], self_._pending_relaunch


def test_restart_plus_tail_syntax():
    """``/restart -y +3`` -> 0+3."""
    handled, self_ = _run("/restart -y +3")
    assert not handled
    assert self_._pending_relaunch == ["--replay", "0+3"], self_._pending_relaunch


def test_restart_cancelled_leaves_relaunch_none():
    """A cancelled confirmation must not arm the relaunch."""

    def _cancel(**kw):
        # Third choice ("cancel") per _confirm_destructive_slash's modal.
        return "3"

    handled, self_ = _run("/restart", modal_response=_cancel)
    assert handled, "cancelled restart keeps the REPL alive"
    assert self_._pending_relaunch is None
