"""Injectable subprocess command runner with fail-closed execution semantics."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class CommandResult:
    """Captured result from executing a subprocess command."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


class CommandExecutionError(RuntimeError):
    """Raised when an executed command returns a non-zero exit code under check=True."""

    def __init__(self, result: CommandResult, message: str | None = None) -> None:
        self.result = result
        if message is None:
            cmd_display = " ".join(result.args)
            detail = f"Command failed with exit code {result.returncode}: {cmd_display}"
            stderr_excerpt = result.stderr.strip()
            if stderr_excerpt:
                detail = f"{detail}\n{stderr_excerpt}"
            message = detail
        super().__init__(message)


@runtime_checkable
class CommandRunner(Protocol):
    """Protocol for executing external commands so callers remain testable offline."""

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        """Execute an argv sequence and return captured stdout/stderr/returncode."""


def _validate_args(args: Sequence[str]) -> tuple[str, ...]:
    if isinstance(args, (str, bytes, bytearray)) or not isinstance(args, Sequence):
        raise ValueError("args must be a non-empty sequence of strings, not a bare string/bytes")
    if len(args) == 0:
        raise ValueError("args must not be empty")
    argv: list[str] = []
    for index, item in enumerate(args):
        if not isinstance(item, str):
            raise ValueError(f"args[{index}] must be str, got {type(item).__name__}")
        argv.append(item)
    if not argv[0]:
        raise ValueError("args[0] (executable) must not be empty")
    return tuple(argv)


class SubprocessRunner:
    """Production CommandRunner backed by subprocess.run with shell=False."""

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        argv = _validate_args(args)
        merged_env: dict[str, str] | None = None
        if env is not None:
            merged_env = dict(os.environ)
            merged_env.update(env)

        completed = subprocess.run(
            argv,
            cwd=os.fspath(cwd) if cwd is not None else None,
            env=merged_env,
            shell=False,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        result = CommandResult(
            args=argv,
            returncode=int(completed.returncode),
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        if check and result.returncode != 0:
            raise CommandExecutionError(result)
        return result
