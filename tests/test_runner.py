"""Offline unit tests for qwen3_tts_ft.runner."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from qwen3_tts_ft import CommandExecutionError, CommandResult, CommandRunner, SubprocessRunner


def test_subprocess_runner_satisfies_protocol() -> None:
    runner = SubprocessRunner()
    assert isinstance(runner, CommandRunner)


def test_subprocess_runner_captures_success_stdout_and_stderr() -> None:
    runner = SubprocessRunner()
    result = runner.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('hello'); sys.stderr.write('warn')",
        ]
    )
    assert isinstance(result, CommandResult)
    assert result.returncode == 0
    assert result.stdout == "hello"
    assert result.stderr == "warn"
    assert result.args[0] == sys.executable


def test_subprocess_runner_raises_command_execution_error_on_nonzero_with_check_true() -> None:
    runner = SubprocessRunner()
    with pytest.raises(CommandExecutionError) as exc_info:
        runner.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.write('out'); sys.stderr.write('boom'); sys.exit(7)",
            ]
        )

    result = exc_info.value.result
    assert result.returncode == 7
    assert result.stdout == "out"
    assert result.stderr == "boom"
    assert "exit code 7" in str(exc_info.value)


def test_subprocess_runner_returns_nonzero_result_with_check_false() -> None:
    runner = SubprocessRunner()
    result = runner.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('partial'); sys.stderr.write('err'); sys.exit(3)",
        ],
        check=False,
    )
    assert result.returncode == 3
    assert result.stdout == "partial"
    assert result.stderr == "err"


def test_subprocess_runner_uses_shell_false_and_preserves_metacharacters() -> None:
    runner = SubprocessRunner()
    literal = "$(echo injected); $HOME && | cat"
    result = runner.run([sys.executable, "-c", "import sys; print(sys.argv[1])", literal])
    assert result.returncode == 0
    assert result.stdout.strip() == literal


def test_subprocess_runner_env_overlay_preserves_path_and_cwd(tmp_path: Path) -> None:
    runner = SubprocessRunner()
    result = runner.run(
        [
            sys.executable,
            "-c",
            (
                "import os; print(os.getcwd()); print(os.environ['CUSTOM_VAR']); "
                "print('PATH' in os.environ)"
            ),
        ],
        cwd=tmp_path,
        env={"CUSTOM_VAR": "custom_value"},
    )
    lines = result.stdout.strip().splitlines()
    assert Path(lines[0]).resolve() == tmp_path.resolve()
    assert lines[1] == "custom_value"
    assert lines[2] == "True"


@pytest.mark.parametrize(
    "bad_args",
    [
        "echo hello",
        b"echo hello",
        bytearray(b"echo hello"),
        [],
        (),
        [""],
        ["python3", 123],
        ["python3", b"bytes"],
    ],
)
def test_subprocess_runner_rejects_invalid_args(bad_args: object) -> None:
    runner = SubprocessRunner()
    with pytest.raises(ValueError):
        runner.run(bad_args)  # type: ignore[arg-type]
