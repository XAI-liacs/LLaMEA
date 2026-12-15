"""Generated code may contain any character, whatever the locale's encoding.

Windows uses cp1252 by default, which cannot encode e.g. the subset sign
(U+2282). These tests run in a subprocess with an ASCII locale, which fails
in the same way on Linux.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def _run_in_ascii_locale(script: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
    }
    return subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
    )


def test_ruff_check_handles_non_ascii_code(tmp_path):
    result = _run_in_ascii_locale(
        """
        from llamea.static_check import ruff_check

        assert ruff_check("x = 'a \\u2282 b'\\n") is None
        report = ruff_check("def f():\\n    return '\\u2282' + missing\\n")
        assert "F821" in report and "missing" in report, report
        """,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_logger_writes_non_ascii_code(tmp_path):
    result = _run_in_ascii_locale(
        """
        from llamea.loggers import ExperimentLogger

        logger = ExperimentLogger("enc")
        logger.log_code(1, "Algo", "# A \\u2282 B\\nx = 1\\n")
        print(logger.dirname)
        """,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    dirname = Path(tmp_path, result.stdout.strip().splitlines()[-1])
    code = (dirname / "code" / "try-1-Algo.py").read_text(encoding="utf-8")
    assert "⊂" in code
