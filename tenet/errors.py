"""Shared error contract; CLI callers may also use duck-typed errors."""


class TenetError(Exception):
    """A failure with a stable machine-readable code and process exit status."""

    code = "failure"
    exit_code = 1

    def __init__(self, message: str, *, code: str | None = None, exit_code: int | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        if exit_code is not None:
            self.exit_code = exit_code
