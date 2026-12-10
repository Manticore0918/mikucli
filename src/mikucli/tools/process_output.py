from __future__ import annotations

import locale
import subprocess
import time
from collections.abc import Callable
from threading import Event, Lock, Thread
from typing import BinaryIO

from mikucli.run_control import check_active, current_budget


def collect_process_output(
    process: subprocess.Popen[bytes],
    terminate: Callable,
    timeout: float,
) -> tuple[str, str, str]:
    """Drain both pipes concurrently while bounding retained and generated output."""
    budget = current_budget()
    limit = (
        max(0, budget.limits.max_output_bytes - budget.output_bytes)
        if budget
        else 1_048_576
    )
    lock, exceeded = Lock(), Event()
    chunks: list[list[bytes]] = [[], []]
    received = 0

    def drain(stream: BinaryIO, index: int) -> None:
        nonlocal received
        try:
            while True:
                chunk = stream.read1(4096)
                if not chunk:
                    return
                with lock:
                    remaining = max(0, limit - received)
                    chunks[index].append(chunk[:remaining])
                    received += len(chunk)
                    if received > limit:
                        exceeded.set()
                        return
        finally:
            stream.close()

    readers = [
        Thread(target=drain, args=(stream, index), daemon=True)
        for index, stream in enumerate((process.stdout, process.stderr))
    ]
    for reader in readers:
        reader.start()
    deadline = time.monotonic() + timeout
    reason = ""
    try:
        while process.poll() is None or any(reader.is_alive() for reader in readers):
            check_active()
            if exceeded.is_set():
                reason = "command output exceeded the configured output limit"
                if budget:
                    budget.fail("output_limit", reason)
                break
            if time.monotonic() >= deadline:
                reason = f"command timed out after {timeout:g} seconds"
                break
            time.sleep(0.02)
        if exceeded.is_set() and not reason:
            reason = "command output exceeded the configured output limit"
            if budget:
                budget.fail("output_limit", reason)
    finally:
        if process.poll() is None or any(reader.is_alive() for reader in readers):
            terminate(process)
        process.wait(timeout=3)
        for reader in readers:
            reader.join(timeout=1)
    encoding = locale.getpreferredencoding(False)
    stdout, stderr = (
        b"".join(parts).decode(encoding, errors="replace") for parts in chunks
    )
    return stdout, stderr, reason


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
