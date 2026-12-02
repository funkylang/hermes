"""Unified self-relaunch for Hermes CLI.

Deliberately minimal (operator ruling 2026-12-02): exec the ``hermes`` command from PATH,
exactly as the user would type it — no argv[0] heuristics, no venv-shebang inspection, no
inherited-flag tables. The launchers that matter (tier scripts, per-agent wrappers) are the
ones on PATH.
"""

import os
import shutil
import sys
from typing import Sequence


def relaunch(extra_args: Sequence[str]) -> None:
    """Replace this process with ``hermes <extra_args>``, resolved through PATH.

    POSIX: ``os.execvp`` in place (same PID, no double-fork). Windows has no real exec —
    its console-script shims can't be exec'd directly, so run the child via ``shutil.which``
    + subprocess instead and exit with its return code.
    """
    if sys.platform == "win32":
        import subprocess

        path = shutil.which("hermes") or "hermes"
        try:
            result = subprocess.run([path, *extra_args])
            sys.exit(result.returncode)
        except KeyboardInterrupt:
            sys.exit(130)
        except OSError as exc:
            print(f"\nHermes relaunch failed: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        from hermes_cli.observability.shared_metrics_startup import mark_in_place_relaunch

        mark_in_place_relaunch()
        try:
            os.execvp("hermes", ["hermes", *extra_args])
        except OSError as exc:
            print(f"\nHermes relaunch failed: cannot find 'hermes' on PATH ({exc})", file=sys.stderr)
            sys.exit(1)
