"""Cheap static checks on generated code, run before it is evaluated.

A checker is a callable ``checker(code: str) -> str | None`` that returns a
report of the errors it found, or ``None`` when the code passes.
"""

import shutil
import subprocess
from typing import Callable

StaticChecker = Callable[[str], str | None]

# pyflakes rules that make the code fail at runtime, never mere style issues.
FATAL_RUFF_RULES = ("F821", "F822", "F823", "F704", "F706")


class StaticCheckError(Exception):
    """Raised when a candidate still fails the static check after repairs."""


def basic_check(code: str) -> str | None:
    """Compile ``code`` without running it; report a syntax error if any."""
    try:
        compile(code, "<solution>", "exec")
    except SyntaxError as e:
        location = f"line {e.lineno}: " if e.lineno else ""
        return f"SyntaxError: {location}{e.msg}"
    except ValueError as e:  # e.g. null bytes in the source
        return f"ValueError: {e}"
    return None


def _ruff_binary() -> str | None:
    try:
        from ruff.__main__ import find_ruff_bin

        return find_ruff_bin()
    except (ImportError, FileNotFoundError):
        return shutil.which("ruff")


def ruff_check(code: str) -> str | None:
    """:func:`basic_check`, then the fatal pyflakes rules of ruff."""
    report = basic_check(code)
    if report is not None:
        return report
    ruff = _ruff_binary()
    if ruff is None:
        raise ImportError(
            'static_check="ruff" requires ruff. Install it with: '
            'pip install "llamea[lint]" (or pip install ruff)'
        )
    result = subprocess.run(
        [
            ruff,
            "check",
            "--isolated",
            "--no-cache",
            "--select",
            ",".join(FATAL_RUFF_RULES),
            "--output-format",
            "concise",
            "--stdin-filename",
            "solution.py",
            "-",
        ],
        input=code,
        capture_output=True,
        text=True,
        # The code may hold any character; the locale's encoding (cp1252 on
        # Windows) cannot encode all of them.
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode == 0:
        return None
    if result.returncode != 1:
        raise RuntimeError(f"ruff failed: {result.stderr.strip()}")
    lines = [
        line for line in result.stdout.splitlines() if line.startswith("solution.py:")
    ]
    return "\n".join(lines) or result.stdout.strip()


def resolve_static_check(static_check) -> StaticChecker | None:
    """Turn the ``static_check`` argument of :class:`LLaMEA` into a checker."""
    if static_check is None:
        return None
    if callable(static_check):
        return static_check
    if static_check == "basic":
        return basic_check
    if static_check == "ruff":
        if _ruff_binary() is None:
            raise ImportError(
                'static_check="ruff" requires ruff. Install it with: '
                'pip install "llamea[lint]" (or pip install ruff)'
            )
        return ruff_check
    raise ValueError(
        f"Unknown static_check: {static_check!r}. Use None, 'basic', 'ruff' "
        "or a callable(code) -> str | None."
    )
