"""CLI progress convention: TENET_JOB_ID enables prefixed JSON lines on stderr."""

import json
import os
import sys

PREFIX = "tenet-progress:"


def emit(step: int, total: int, message: str) -> None:
    """Emit measured progress inside an app job; otherwise do nothing."""
    if os.environ.get("TENET_JOB_ID"):
        try:
            print(PREFIX + json.dumps(dict(step=int(step), total=int(total), message=str(message))),
                  file=sys.stderr, flush=True)
        except (TypeError, ValueError, OverflowError, OSError):
            pass  # Reporting progress must not fail a command.
