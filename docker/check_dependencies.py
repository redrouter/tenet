"""Reject dependency errors introduced by installation, recording upstream defects."""

import json
import subprocess
import sys
from pathlib import Path


def errors():
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False
    )
    if result.returncode == 0:
        return set()
    if result.returncode != 1 or not result.stdout.strip() or result.stderr.strip():
        raise RuntimeError(f"pip check could not complete: {result.stderr}")
    return set(result.stdout.strip().splitlines())


def main():
    mode, filename = sys.argv[1:]
    path = Path(filename)
    current = errors()
    if mode == "record":
        path.write_text(json.dumps(sorted(current)))
        for error in sorted(current):
            print(f"Upstream dependency warning: {error}", file=sys.stderr)
    elif mode == "verify":
        introduced = current - set(json.loads(path.read_text()))
        if introduced:
            raise RuntimeError("New dependency errors: " + "; ".join(sorted(introduced)))
        for error in sorted(current):
            print(f"Unchanged upstream dependency warning: {error}", file=sys.stderr)
    else:
        raise ValueError("Expected record or verify")


if __name__ == "__main__":
    main()
