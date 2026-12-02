"""Tests for hermes_cli.relaunch — exec ``hermes <args>`` from PATH (simple contract)."""

import sys

import pytest

from hermes_cli import relaunch as relaunch_mod


class TestRelaunchPosix:
    def test_execvp_hermes_with_args(self, monkeypatch):
        """POSIX: os.execvp('hermes', ['hermes', *args]) — PATH resolves the launcher."""
        calls = []

        def fake_execvp(path, argv):
            calls.append((path, list(argv)))
            raise SystemExit(0)  # stand in for exec never returning

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(relaunch_mod.os, "execvp", fake_execvp)

        with pytest.raises(SystemExit):
            relaunch_mod.relaunch(["--replay", "2+5"])

        assert calls == [("hermes", ["hermes", "--replay", "2+5"])]

    def test_hermes_missing_from_path_errors_cleanly(self, monkeypatch):
        """No 'hermes' on PATH: readable error, exit 1 (never a silent traceback)."""

        def missing_execvp(path, argv):
            raise FileNotFoundError(2, "No such file or directory")

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(relaunch_mod.os, "execvp", missing_execvp)

        with pytest.raises(SystemExit) as exc:
            relaunch_mod.relaunch(["--replay", "2+5"])

        assert exc.value.code == 1


class TestRelaunchWindows:
    def test_windows_uses_subprocess_not_execvp(self, monkeypatch):
        """On Windows a console-script shim can't be exec'd — subprocess + which instead."""
        import subprocess as _subprocess

        captured = []

        def fake_run(argv, **kw):
            captured.append(list(argv))

            class _Result:
                returncode = 0

            return _Result()

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(relaunch_mod.shutil, "which",
                            lambda n: r"C:\bin\hermes.exe" if n == "hermes" else None)
        monkeypatch.setattr(_subprocess, "run", fake_run)

        def boom(*a, **kw):
            raise AssertionError("os.execvp must not be called on Windows")

        monkeypatch.setattr(relaunch_mod.os, "execvp", boom)

        with pytest.raises(SystemExit):
            relaunch_mod.relaunch(["--replay", "2+5"])

        assert captured == [[r"C:\bin\hermes.exe", "--replay", "2+5"]]

    def test_windows_propagates_child_exit_code(self, monkeypatch):
        import subprocess as _subprocess

        def fake_run(argv, **kw):
            class _Result:
                returncode = 42

            return _Result()

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(relaunch_mod.shutil, "which",
                            lambda n: r"C:\bin\hermes.exe" if n == "hermes" else None)
        monkeypatch.setattr(_subprocess, "run", fake_run)

        with pytest.raises(SystemExit) as exc:
            relaunch_mod.relaunch(["chat"])

        assert exc.value.code == 42
