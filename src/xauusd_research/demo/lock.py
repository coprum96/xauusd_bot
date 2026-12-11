"""Exclusive gold demo-run lock. Separate from any other bot lock path."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from xauusd_research.demo.errors import LockError


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        process_query = 0x1000
        still_active = 259
        handle = ctypes.windll.kernel32.OpenProcess(process_query, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and int(code.value) == still_active
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class GoldProcessLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._try_create():
            self._held = True
            return
        existing = self.path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        who = existing[0] if existing else "?"
        try:
            old_pid = int(who)
        except ValueError:
            old_pid = -1
        if old_pid > 0 and not _pid_alive(old_pid):
            try:
                self.path.unlink()
            except OSError as exc:
                raise LockError(f"could not remove stale gold lock {self.path}: {exc}") from exc
            if self._try_create():
                self._held = True
                return
        raise LockError(f"another gold demo-run holds {self.path} (pid {who})")

    def _try_create(self) -> bool:
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n{datetime.now(timezone.utc).isoformat()}\n")
        return True

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        try:
            if self.path.is_file():
                self.path.unlink()
        except OSError:
            pass
