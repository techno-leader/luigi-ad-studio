"""Spend ledger and budget guard: every paid call is estimated before it runs and recorded after.

The ledger is an append-only JSON-lines file per project. `reserve(usd)` refuses a call that would take the project
past its budget (minus a safety margin), so a loop bug can never run up a bill.

Reservations live next to the ledger (`<ledger>.reservations.json`) under a file lock, so every process and every
Ledger object on the same file sees the others' holds: two workers can never reserve more than the budget between
them. `settle` records the actual charge and drops the hold in one locked step. A hold left by a process that ended
stays counted (its provider call may have been charged) until `reconcile()` clears it after a person has checked.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


@contextlib.contextmanager
def _file_lock(path: Path):
    """An exclusive lock on `path` across processes (flock on macOS/Linux, msvcrt on Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True  # exists but not ours, or the platform cannot tell: keep the hold
    return True


class Ledger:
    def __init__(self, path: str | Path, budget_usd: float, margin_usd: float = 0.5):
        self.path = Path(path)
        self.budget = float(budget_usd)
        self.margin = float(margin_usd)
        self._lock = threading.Lock()
        self._mine: list[str] = []  # this object's open reservation ids, oldest first
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.holds_path = self.path.with_name(self.path.name + ".reservations.json")
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    # ---------------- reading
    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def spent(self) -> float:
        return round(sum(float(e.get("usd", 0)) for e in self.entries()), 4)

    def _holds(self) -> dict:
        try:
            d = json.loads(self.holds_path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write_holds(self, holds: dict) -> None:
        tmp = self.holds_path.with_name(self.holds_path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(holds, indent=1), encoding="utf-8")
        os.replace(tmp, self.holds_path)

    def reserved(self) -> float:
        return round(sum(float(h.get("usd", 0)) for h in self._holds().values()), 4)

    def reservations(self) -> list[dict]:
        """Open holds, each with its id, amount, item, process and whether that process is still running."""
        return [dict(h, id=k, alive=_alive(int(h.get("pid", 0)))) for k, h in self._holds().items()]

    def remaining(self) -> float:
        return round(self.budget - self.spent() - self.reserved(), 4)

    # ---------------- writing
    def reserve(self, usd: float, item: str = "") -> str:
        """Hold `usd` against the budget before a call starts; raise if it would not fit. Returns the hold's id."""
        with self._lock, _file_lock(self.lock_path):
            holds = self._holds()
            spent, held = self.spent(), sum(float(h.get("usd", 0)) for h in holds.values())
            if spent + held + usd > self.budget - self.margin:
                dead = [h for h in holds.values() if not _alive(int(h.get("pid", 0)))]
                extra = (f"; {len(dead)} hold(s) from ended processes (USD {sum(float(h['usd']) for h in dead):.2f}) stay counted "
                         f"until checked and cleared with Ledger.reconcile()") if dead else ""
                raise BudgetExceeded(
                    f"budget guard: spent {spent:.2f} + reserved {held:.2f} + {usd:.2f} for {item or 'next call'} "
                    f"would pass the USD {self.budget:.2f} budget (margin {self.margin:.2f}){extra}")
            rid = uuid.uuid4().hex[:12]
            holds[rid] = {"usd": round(float(usd), 4), "item": item, "pid": os.getpid(), "t": time.strftime("%Y-%m-%d %H:%M:%S")}
            self._write_holds(holds)
            self._mine.append(rid)
            return rid

    def _drop(self, holds: dict, ref) -> None:
        """Remove a hold by id, or (older callers) this object's oldest hold of that amount."""
        rid = ref if isinstance(ref, str) else next((r for r in self._mine if abs(float(holds.get(r, {}).get("usd", -1)) - float(ref)) < 1e-6), None)
        if rid is not None:
            holds.pop(rid, None)
            if rid in self._mine:
                self._mine.remove(rid)

    def release(self, ref) -> None:
        """Drop a hold (its id from reserve, or its amount) without recording a charge: the call did not run or cost nothing."""
        with self._lock, _file_lock(self.lock_path):
            holds = self._holds()
            self._drop(holds, ref)
            self._write_holds(holds)

    def _append(self, row: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def record(self, item: str, usd: float, provider: str = "", model: str = "", note: str = "") -> None:
        row = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "item": item, "usd": round(float(usd), 4), "provider": provider, "model": model, "note": note}
        with self._lock, _file_lock(self.lock_path):
            self._append(row)

    def settle(self, ref, item: str, usd: float, provider: str = "", model: str = "", note: str = "") -> None:
        """Record the actual charge and drop its hold in one locked step, so the spend is never briefly uncounted."""
        row = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "item": item, "usd": round(float(usd), 4), "provider": provider, "model": model, "note": note}
        with self._lock, _file_lock(self.lock_path):
            holds = self._holds()
            if usd > 0:
                self._append(row)
            self._drop(holds, ref)
            self._write_holds(holds)

    def reconcile(self, ids: list[str] | None = None) -> list[dict]:
        """Clear holds left by processes that ended (or the given ids), after a person has checked the provider for those
        calls and recorded any real charge. Returns what was cleared."""
        with self._lock, _file_lock(self.lock_path):
            holds = self._holds()
            gone = [k for k, h in holds.items() if (k in ids if ids is not None else not _alive(int(h.get("pid", 0))))]
            out = [dict(holds.pop(k), id=k) for k in gone]
            self._write_holds(holds)
            return out

    def by_provider(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self.entries():
            out[e.get("provider", "?")] = round(out.get(e.get("provider", "?"), 0.0) + float(e.get("usd", 0)), 4)
        return out
