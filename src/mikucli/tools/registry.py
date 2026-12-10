from __future__ import annotations

import fnmatch
import os
import signal
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..codebase.embeddings import EmbeddingError
from ..codebase.formatting import format_search_results
from ..codebase.index import CodebaseIndexError
from ..diffing import unified_diff
from ..memory import LongTermMemory, MemoryStorageError
from ..sensitive_paths import DEFAULT_SENSITIVE_PATH_POLICY, SensitivePathMatch, SensitivePathPolicy
from ..workspace import Workspace, WorkspaceError
from .helpers import (
    INTERNAL_HIDDEN_DIRS,
    MAX_READ_CHARS,
    MAX_READ_LINES,
    extract_leading_env_assignments,
    is_hidden_internal,
    is_ignored_traversal_dir,
    large_file_message,
    optional_int,
    shell_env,
    validate_read_range,
)
from .models import ConfirmTool, ToolApprovalRequest, ToolError, ToolResult, ToolRiskLevel
from .policy import ToolPolicy
from .schemas import built_in_tool_schemas
from .process_output import collect_process_output
from ..run_control import check_active


class ToolRegistry:
    """Validate and dispatch the built-in tools available to an Agent Session."""

    def __init__(
        self,
        workspace: Workspace,
        confirm_tool: ConfirmTool | None = None,
        tool_policy: ToolPolicy | None = None,
        long_term_memory: LongTermMemory | None = None,
        codebase_service: Any | None = None,
        sensitive_path_policy: SensitivePathPolicy | None = None,
    ) -> None:
        self.workspace = workspace
        self.confirm_tool = confirm_tool
        self.tool_policy = tool_policy or ToolPolicy()
        self.long_term_memory = long_term_memory
        self.codebase_service = codebase_service
        self.sensitive_path_policy = sensitive_path_policy or DEFAULT_SENSITIVE_PATH_POLICY
        self._process_lock = threading.Lock()
        self._active_processes: set[subprocess.Popen[str]] = set()

    def schemas(self) -> list[dict[str, Any]]:
        return built_in_tool_schemas(
            include_memory=self.long_term_memory is not None,
            include_codebase=self.codebase_service is not None,
        )

    def read_only_tool_names(self) -> set[str]:
        names = {"list_files", "read_file"}
        if self.codebase_service is not None:
            names.add("search_codebase")
        return names

    def requires_approval(self, name: str, arguments: dict[str, Any] | None = None) -> bool:
        if self.tool_policy.risk_for(name) != ToolRiskLevel.LOW:
            return True
        if name != "read_file" or not arguments or "path" not in arguments:
            return False
        try:
            target = self.workspace.resolve(str(arguments["path"]))
            rel = self.workspace.relative(target)
        except WorkspaceError:
            return False
        return self.sensitive_path_policy.match(rel) is not None

    def invoke(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            if name == "list_files":
                return self.list_files(
                    path=str(arguments.get("path", ".")),
                    pattern=str(arguments.get("pattern", "*")),
                    max_results=int(arguments.get("max_results", 200)),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(arguments["path"]),
                    start_line=optional_int(arguments.get("start_line")),
                    end_line=optional_int(arguments.get("end_line")),
                )
            if name == "write_file":
                path = str(arguments["path"])
                content = str(arguments["content"])
                approval = self._write_file_approval_request(path, content)
                if not self._approve(approval):
                    return ToolResult(ok=False, content="file change denied by user.", diff=approval.details, denied=True)
                return self.write_file(path=path, content=content)
            if name == "run_shell":
                command = str(arguments["command"])
                reason = str(arguments["reason"])
                timeout_seconds = int(arguments.get("timeout_seconds", 30))
                if timeout_seconds <= 0 or timeout_seconds > 300:
                    return ToolResult(ok=False, content="timeout_seconds must be between 1 and 300.")
                approval = ToolApprovalRequest(
                    tool_name=name,
                    risk_level=self.tool_policy.risk_for(name),
                    workspace=str(self.workspace.root),
                    summary=f"Run shell command: {command}",
                    details=f"reason: {reason}\ncommand: {command}",
                )
                if not self._approve(approval):
                    return ToolResult(ok=False, content="command denied by user.", denied=True)
                return self.run_shell(command=command, reason=reason, timeout_seconds=timeout_seconds)
            if name == "save_long_term_memory":
                return self.save_long_term_memory(content=str(arguments["content"]))
            if name == "search_codebase":
                return self.search_codebase(
                    query=str(arguments["query"]),
                    limit=int(arguments.get("limit", 8)),
                )
        except KeyError as exc:
            raise ToolError(f"missing required argument: {exc.args[0]}") from exc
        except (ValueError, MemoryStorageError) as exc:
            return ToolResult(ok=False, content=str(exc))
        except WorkspaceError as exc:
            return ToolResult(ok=False, content=str(exc))
        raise ToolError(f"unknown tool: {name}")

    def list_files(self, path: str = ".", pattern: str = "*", max_results: int = 200) -> ToolResult:
        if max_results <= 0:
            return ToolResult(ok=False, content="max_results must be positive.")
        root = self.workspace.resolve(path)
        if not root.exists():
            return ToolResult(ok=False, content=f"path does not exist: {path}")
        if not root.is_dir():
            return ToolResult(ok=False, content=f"path is not a directory: {path}")
        workspace_root = self.workspace.root
        if is_hidden_internal(root, workspace_root):
            return ToolResult(ok=True, content="No files matched.")

        def _iter_files(directory: Path) -> Iterator[str]:
            try:
                entries = sorted(directory.iterdir(), key=lambda entry: entry.name)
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
                        yield from _iter_files(entry)
                elif entry.is_file():
                    yield entry.relative_to(workspace_root).as_posix()

        matches: list[str] = []
        for rel in _iter_files(root):
            if fnmatch.fnmatch(Path(rel).name, pattern) or fnmatch.fnmatch(rel, pattern):
                matches.append(rel)
                if len(matches) >= max_results:
                    break
        if not matches:
            return ToolResult(ok=True, content="No files matched.")
        return ToolResult(ok=True, content="\n".join(matches))

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> ToolResult:
        target = self.workspace.resolve(path)
        if not target.exists():
            return ToolResult(ok=False, content=f"file does not exist: {path}")
        if not target.is_file():
            return ToolResult(ok=False, content=f"path is not a file: {path}")
        rel = self.workspace.relative(target)
        sensitive_match = self.sensitive_path_policy.match(rel)
        if sensitive_match is not None:
            approval = self._read_file_approval_request(rel, sensitive_match)
            if not self._approve(approval):
                return ToolResult(ok=False, content="sensitive file read denied by user.", denied=True)
        content = target.read_text(encoding="utf-8")
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)
        if start_line is None and end_line is None:
            if total_lines <= MAX_READ_LINES and len(content) <= MAX_READ_CHARS:
                return ToolResult(ok=True, content=content)
            return ToolResult(
                ok=False,
                content=large_file_message(path, total_lines=total_lines, total_chars=len(content)),
            )
        first = start_line if start_line is not None else 1
        last = end_line if end_line is not None else min(total_lines, first + MAX_READ_LINES - 1)
        validation_error = validate_read_range(first, last, total_lines)
        if validation_error:
            return ToolResult(ok=False, content=validation_error)
        selected = "".join(lines[first - 1 : last])
        selected_line_count = last - first + 1
        if selected_line_count > MAX_READ_LINES or len(selected) > MAX_READ_CHARS:
            return ToolResult(
                ok=False,
                content=(
                    f"requested range {first}-{last} is too large "
                    f"({selected_line_count} lines, {len(selected)} characters). "
                    f"Choose a smaller range of at most {MAX_READ_LINES} lines and {MAX_READ_CHARS} characters."
                ),
            )
        return ToolResult(
            ok=True,
            content=f"File: {path}\nLines: {first}-{last} of {total_lines}\n---\n{selected}",
        )

    def write_file(self, path: str, content: str) -> ToolResult:
        check_active()
        target = self.workspace.resolve(path)
        before = target.read_text(encoding="utf-8") if target.exists() else ""
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel = self.workspace.relative(target)
        diff = unified_diff(rel, before, content)
        return ToolResult(ok=True, content=f"Wrote {rel}.", changed_paths=[rel], diff=diff)

    def run_shell(self, command: str, reason: str, timeout_seconds: int = 30) -> ToolResult:
        check_active()
        if timeout_seconds <= 0 or timeout_seconds > 300:
            return ToolResult(ok=False, content="timeout_seconds must be between 1 and 300.")
        command, command_env = extract_leading_env_assignments(command)
        env = shell_env(self.workspace.root, command_env)
        process_options: dict[str, Any]
        if os.name == "nt":
            process_options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        else:
            process_options = {"start_new_session": True}
        process = subprocess.Popen(
            command,
            cwd=self.workspace.root,
            env=env,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **process_options,
        )
        with self._process_lock:
            self._active_processes.add(process)
        try:
            stdout, stderr, failure = collect_process_output(process, self._terminate_process, timeout_seconds)
        finally:
            with self._process_lock:
                self._active_processes.discard(process)
        output = _shell_output(stdout, stderr)
        if failure:
            return ToolResult(ok=False, content=f"{failure}\n{output}")
        return ToolResult(ok=process.returncode == 0, content=output or f"exit code {process.returncode}")

    def stop_current_process(self) -> bool:
        """Terminate shell commands currently owned by this tool registry."""

        with self._process_lock:
            processes = [process for process in self._active_processes if process.poll() is None]
        for process in processes:
            self._terminate_process(process)
        return bool(processes)

    @staticmethod
    def _terminate_process(process: subprocess.Popen[str]) -> None:
        if os.name == "nt":
            _terminate_windows_process_tree(process.pid)
            process.wait()
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return

    def save_long_term_memory(self, content: str) -> ToolResult:
        if self.long_term_memory is None:
            return ToolResult(ok=False, content="long-term memory is not available.")
        result = self.long_term_memory.save(content)
        if result.saved:
            return ToolResult(
                ok=True,
                content=f"Saved long-term memory at {result.record.created_at}.",
                changed_paths=[self.workspace.relative(self.long_term_memory.path)],
            )
        return ToolResult(ok=True, content=f"Long-term memory already exists from {result.record.created_at}.")

    def search_codebase(self, query: str, limit: int = 8) -> ToolResult:
        if self.codebase_service is None:
            return ToolResult(ok=False, content="Codebase Retrieval is not available.")
        if not query.strip():
            return ToolResult(ok=False, content="query cannot be empty.")
        if limit <= 0 or limit > 20:
            return ToolResult(ok=False, content="limit must be between 1 and 20.")
        try:
            results = self.codebase_service.search(query.strip(), limit=limit)
        except (CodebaseIndexError, EmbeddingError) as exc:
            return ToolResult(ok=False, content=str(exc))
        results = [result for result in results if self.sensitive_path_policy.match(result.path) is None]
        return ToolResult(ok=True, content=format_search_results(results))

    def _read_file_approval_request(
        self,
        path: str,
        sensitive_match: SensitivePathMatch,
    ) -> ToolApprovalRequest:
        return ToolApprovalRequest(
            tool_name="read_file",
            risk_level=ToolRiskLevel.MEDIUM,
            workspace=str(self.workspace.root),
            summary=f"Read sensitive file: {path}",
            details=(
                f"Sensitive path policy match: {sensitive_match.reason}.\n"
                "No file contents have been read yet."
            ),
        )

    def _write_file_approval_request(self, path: str, content: str) -> ToolApprovalRequest:
        target = self.workspace.resolve(path)
        before = target.read_text(encoding="utf-8") if target.exists() else ""
        rel = self.workspace.relative(target)
        diff = unified_diff(rel, before, content)
        return ToolApprovalRequest(
            tool_name="write_file",
            risk_level=self.tool_policy.risk_for("write_file"),
            workspace=str(self.workspace.root),
            summary=f"Write file: {rel}",
            details=diff,
        )

    def _approve(self, request: ToolApprovalRequest) -> bool:
        if request.risk_level == ToolRiskLevel.LOW:
            return True
        if self.confirm_tool is None:
            return False
        return self.confirm_tool(request)


def _terminate_windows_process_tree(root_pid: int) -> None:
    """Kill a Windows shell and its descendants without relying on taskkill."""

    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    invalid_handle = ctypes.c_void_p(-1).value
    children: dict[int, list[int]] = {}
    if snapshot != invalid_handle:
        try:
            entry = ProcessEntry()
            entry.dwSize = ctypes.sizeof(entry)
            found = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while found:
                children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
                found = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)

    ordered: list[int] = []

    def collect(pid: int) -> None:
        for child_pid in children.get(pid, []):
            collect(child_pid)
        ordered.append(pid)

    collect(root_pid)
    for pid in ordered:
        handle = kernel32.OpenProcess(0x0001 | 0x00100000, False, pid)
        if not handle:
            continue
        try:
            kernel32.TerminateProcess(handle, 1)
            kernel32.WaitForSingleObject(handle, 1000)
        finally:
            kernel32.CloseHandle(handle)


def _shell_output(stdout: str, stderr: str) -> str:
    if stderr:
        return f"{stdout}\n[stderr]\n{stderr}".strip()
    return stdout
