"""The one exception type raised by `tenet.format`."""

from typing import Any


class TenetFormatError(Exception):
    """A refusal. The CLI maps it by `code` (stable snake_case) and `exit_code`; `report` is the full report."""

    exit_code = 3

    def __init__(self, code: str, message: str, *, report: Any = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.report = code, message, report
