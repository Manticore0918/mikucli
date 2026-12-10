from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any


MAX_READ_LINES = 400
MAX_READ_CHARS = 16_000
INTERNAL_HIDDEN_DIRS = frozenset({".git", ".mikucli"})
DEFAULT_IGNORED_DIRS = frozenset({
    ".agents", ".mypy_cache", ".nox", ".pytest_cache", ".ruff_cache", ".tox", ".venv",
    "__pycache__", "build", "dist", "node_modules", "target", "venv",
})


def is_hidden_internal(path: Path, workspace_root: Path) -> bool:
    try:
        parts = path.relative_to(workspace_root).parts
    except ValueError:
        return False
    return not INTERNAL_HIDDEN_DIRS.isdisjoint(parts)


def is_ignored_traversal_dir(name: str) -> bool:
    return name in INTERNAL_HIDDEN_DIRS or name in DEFAULT_IGNORED_DIRS or name.endswith(".egg-info")


def iter_workspace_files(root: Path, workspace_root: Path) -> Iterator[str]:
    try:
        entries = sorted(root.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return
    for entry in entries:
        if entry.name in INTERNAL_HIDDEN_DIRS:
            continue
        if entry.is_symlink():
            try:
                target = entry.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if not target.is_relative_to(workspace_root) or is_hidden_internal(target, workspace_root):
                continue
            if target.is_file():
                yield entry.relative_to(workspace_root).as_posix()
        elif entry.is_dir():
            if not is_ignored_traversal_dir(entry.name):
                yield from iter_workspace_files(entry, workspace_root)
        elif entry.is_file():
            yield entry.relative_to(workspace_root).as_posix()


def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def validate_read_range(first: int, last: int, total_lines: int) -> str:
    if first < 1:
        return "start_line must be at least 1."
    if last < first:
        return "end_line must be greater than or equal to start_line."
    if total_lines == 0:
        return "cannot select a line range from an empty file."
    if first > total_lines:
        return f"start_line {first} is beyond the end of the file ({total_lines} lines)."
    if last > total_lines:
        return f"end_line {last} is beyond the end of the file ({total_lines} lines)."
    return ""


def large_file_message(path: str, *, total_lines: int, total_chars: int) -> str:
    return (
        "file is too large for an unbounded read.\n"
        f"Path: {path}\n"
        f"Lines: {total_lines}\n"
        f"Characters: {total_chars}\n"
        f"Maximum per read: {MAX_READ_LINES} lines and {MAX_READ_CHARS} characters.\n"
        "Use search_codebase to locate relevant passages when available, then call read_file again "
        "with 1-based inclusive start_line and end_line values that you choose."
    )


_ENV_ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=")


def extract_leading_env_assignments(command: str) -> tuple[str, dict[str, str]]:
    original = command.strip()
    env: dict[str, str] = {}
    idx = 0
    while match := _ENV_ASSIGNMENT.match(original, idx):
        idx = match.end()
        value: list[str] = []
        quote = None
        while idx < len(original):
            ch = original[idx]
            if quote is None:
                if ch.isspace():
                    break
                if ch in ";|&<>":
                    return original, {}
                if ch in "\"'":
                    quote = ch
                    idx += 1
                    continue
            elif ch == quote:
                quote = None
                idx += 1
                continue

            if ch == "\\" and quote != "'" and idx + 1 < len(original):
                following = original[idx + 1]
                if following in '\\"' or (quote is None and (following == "'" or following.isspace())):
                    ch = following
                    idx += 1
            value.append(ch)
            idx += 1

        if quote is not None or idx == len(original):
            return original, {}
        while idx < len(original) and original[idx].isspace():
            idx += 1
        if idx == len(original) or original[idx] in ";|&<>":
            return original, {}
        env[match.group(1)] = "".join(value)
    return original[idx:], env


def shell_env(workspace_root: Path, command_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    src_path = workspace_root / "src"
    if src_path.is_dir():
        _prepend_env_path(env, "PYTHONPATH", str(src_path))
    for name, value in command_env.items():
        if name == "PYTHONPATH":
            _prepend_env_path(env, name, _normalize_pythonpath(value, workspace_root))
        else:
            env[name] = value
    return env


def _prepend_env_path(env: dict[str, str], name: str, value: str) -> None:
    current = env.get(name)
    env[name] = value if not current else value + os.pathsep + current


def _normalize_pythonpath(value: str, workspace_root: Path) -> str:
    parts = value.split(os.pathsep)
    normalized: list[str] = []
    for part in parts:
        if not part:
            continue
        path = Path(part)
        normalized.append(str(path if path.is_absolute() else workspace_root / path))
    return os.pathsep.join(normalized)
