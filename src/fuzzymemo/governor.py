from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
import warnings
import weakref
from pathlib import Path
from typing import Callable

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    psutil = None
    _HAS_PSUTIL = False

_logger = logging.getLogger("fuzzymemo")

_psutil_lock = threading.Lock()
_psutil_primed = False
_psutil_last_ts = -float("inf")
_psutil_last_cpu = 0.0
_warned_no_psutil = False


def default_cpu_percent() -> float:
    """Returns current host CPU utilization percentage (0.0 - 100.0+)."""
    global _psutil_primed, _psutil_last_ts, _psutil_last_cpu
    if _HAS_PSUTIL:
        with _psutil_lock:
            now = time.monotonic()
            if not _psutil_primed:
                psutil.cpu_percent(interval=None)
                _psutil_primed = True
                _psutil_last_ts = now
                _psutil_last_cpu = 0.0
                return 0.0
            if (now - _psutil_last_ts) >= 0.1:
                _psutil_last_cpu = float(psutil.cpu_percent(interval=None))
                _psutil_last_ts = now
            return _psutil_last_cpu
    if hasattr(os, "getloadavg"):
        load_1m = os.getloadavg()[0]
        cores = os.cpu_count() or 1
        return (load_1m / cores) * 100.0
    return 0.0


def default_ram_percent() -> float:
    """Returns current host RAM utilization percentage (0.0 - 100.0)."""
    if _HAS_PSUTIL:
        return float(psutil.virtual_memory().percent)
    return 0.0


def _validate_pct(name: str, value: float, allow_over_100: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    val = float(value)
    upper = float("inf") if allow_over_100 else 100.0
    if not math.isfinite(val) or val < 0.0 or val > upper:
        bound_desc = ">= 0" if allow_over_100 else "in [0, 100]"
        raise ValueError(f"{name} must be finite and {bound_desc}, got {value!r}.")
    return val


class CPUGovernor:
    """
    Monitors host CPU and RAM pressure with hysteresis, optional background
    daemon polling (zero hot-path syscalls), and multi-process shared state.
    States: "NORMAL" -> "ELEVATED" -> "CRITICAL" (brownout).
    """

    def __init__(
        self,
        elevated_pct: float = 70.0,
        critical_pct: float = 85.0,
        recovery_pct: float = 60.0,
        ram_critical_pct: float = 85.0,
        poll_interval: float = 1.0,
        cpu_provider: Callable[[], float] | None = None,
        ram_provider: Callable[[], float] | None = None,
        on_pressure_change: Callable[[str, str, float], None] | None = None,
        shared_state_path: str | Path | None = None,
        background: bool = False,
    ) -> None:
        rec = _validate_pct("recovery_pct", recovery_pct, allow_over_100=True)
        elev = _validate_pct("elevated_pct", elevated_pct, allow_over_100=True)
        crit = _validate_pct("critical_pct", critical_pct, allow_over_100=True)
        if not (0.0 <= rec <= elev <= crit):
            raise ValueError(
                "Thresholds must satisfy 0 <= recovery_pct <= elevated_pct <= critical_pct."
            )

        ram_crit = _validate_pct("ram_critical_pct", ram_critical_pct, allow_over_100=False)

        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)):
            raise ValueError(f"poll_interval must be a finite non-negative number, got {poll_interval!r}.")
        poll_iv = float(poll_interval)
        if not math.isfinite(poll_iv) or poll_iv < 0.0:
            raise ValueError(f"poll_interval must be a finite non-negative number, got {poll_interval!r}.")

        global _warned_no_psutil
        if not _HAS_PSUTIL and (cpu_provider is None or ram_provider is None) and not _warned_no_psutil:
            _warned_no_psutil = True
            warnings.warn(
                "psutil is not installed; CPUGovernor default metrics may report 0.0% "
                "(especially RAM and Windows CPU). Install 'fuzzymemo[monitor]' or pass custom providers.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.elevated_pct = elev
        self.critical_pct = crit
        self.recovery_pct = rec
        self.ram_critical_pct = ram_crit
        self.poll_interval = poll_iv
        self._cpu_provider = cpu_provider or default_cpu_percent
        self._ram_provider = ram_provider or default_ram_percent
        self._on_change = on_pressure_change
        self._shared_path = Path(shared_state_path) if shared_state_path else None
        self._instance_id = f"{os.getpid()}-{id(self)}"

        self.state: str = "NORMAL"
        self.last_cpu_pct: float = 0.0
        self.last_ram_pct: float = 0.0
        self.ram_pressure: bool = False
        self.transitions: int = 0
        self._last_poll: float = -float("inf")

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        if cpu_provider is None and _HAS_PSUTIL:
            default_cpu_percent()

        if background:
            self.start_background()

    def start_background(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            interval = max(0.05, self.poll_interval)
            stop_event = self._stop_event
            self_ref = weakref.ref(self)

            def _loop() -> None:
                while not stop_event.is_set():
                    gov = self_ref()
                    if gov is None:
                        break
                    try:
                        gov.poll(force=True)
                    except Exception as exc:
                        _logger.warning("fuzzymemo background governor poll failed: %s", exc)
                    del gov
                    stop_event.wait(interval)

            self._thread = threading.Thread(target=_loop, name="fuzzymemo-governor", daemon=True)
            self._thread.start()

    def stop_background(self) -> None:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _write_shared_payload(self, data: dict[str, object]) -> None:
        if self._shared_path is None:
            return
        payload = json.dumps(data, separators=(",", ":"))
        parent = self._shared_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".fuzzymemo_", suffix=".tmp", dir=str(parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, self._shared_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _sync_shared_state(self, local_state: str, local_ram_pressure: bool) -> tuple[str, bool]:
        if self._shared_path is None:
            return local_state, local_ram_pressure
        now = time.time()
        ttl = max(3.0, self.poll_interval * 3.0)
        try:
            data: dict[str, object] = {}
            if self._shared_path.exists():
                raw = self._shared_path.read_text(encoding="utf-8").strip()
                if raw.startswith("{"):
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        data = parsed
                else:
                    parts = raw.split(":")
                    if len(parts) >= 2 and parts[0] == "CRITICAL":
                        data = {
                            "cpu": {
                                "state": "CRITICAL",
                                "ts": float(parts[1]),
                                "owner": parts[2] if len(parts) >= 3 else None,
                            }
                        }

            cpu_entry = data.get("cpu") if isinstance(data.get("cpu"), dict) else None
            ram_entry = data.get("ram") if isinstance(data.get("ram"), dict) else None

            # Evaluate existing CPU signal from peers (and clear our own if recovered)
            peer_critical = False
            if cpu_entry is not None and cpu_entry.get("state") == "CRITICAL":
                ts = float(cpu_entry.get("ts", 0.0))
                owner = cpu_entry.get("owner")
                if owner == self._instance_id:
                    if local_state != "CRITICAL":
                        cpu_entry = None
                elif -1.0 <= (now - ts) <= ttl:
                    peer_critical = True
                else:
                    cpu_entry = None

            # Evaluate existing RAM signal from peers (and clear our own if recovered)
            peer_ram = False
            if ram_entry is not None and bool(ram_entry.get("pressure", False)):
                ts = float(ram_entry.get("ts", 0.0))
                owner = ram_entry.get("owner")
                if owner == self._instance_id:
                    if not local_ram_pressure:
                        ram_entry = None
                elif -1.0 <= (now - ts) <= ttl:
                    peer_ram = True
                else:
                    ram_entry = None

            # Update slots owned by this instance when locally triggered
            dirty = False
            if local_state == "CRITICAL":
                cpu_entry = {"state": "CRITICAL", "ts": now, "owner": self._instance_id}
                dirty = True
            elif data.get("cpu") is not None and cpu_entry is None:
                dirty = True

            if local_ram_pressure:
                ram_entry = {"pressure": True, "ts": now, "owner": self._instance_id}
                dirty = True
            elif data.get("ram") is not None and ram_entry is None:
                dirty = True

            if dirty:
                new_data: dict[str, object] = {}
                if cpu_entry is not None:
                    new_data["cpu"] = cpu_entry
                if ram_entry is not None:
                    new_data["ram"] = ram_entry
                if new_data:
                    self._write_shared_payload(new_data)
                else:
                    try:
                        self._shared_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            merged_state = "CRITICAL" if (local_state == "CRITICAL" or peer_critical) else local_state
            merged_ram = local_ram_pressure or peer_ram
            return merged_state, merged_ram
        except FileNotFoundError:
            pass
        except Exception as exc:
            _logger.warning("fuzzymemo shared_state_path sync failed (%s): %s", self._shared_path, exc)
        return local_state, local_ram_pressure

    def poll(self, force: bool = False) -> str:
        callback_args: tuple[str, str, float] | None = None
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_poll) < self.poll_interval:
                return self.state

            self._last_poll = now
            cpu = float(self._cpu_provider())
            ram = float(self._ram_provider())
            self.last_cpu_pct = cpu
            self.last_ram_pct = ram
            local_ram_pressure = ram >= self.ram_critical_pct

            old_state = self.state
            new_state = old_state

            if cpu >= self.critical_pct:
                new_state = "CRITICAL"
            elif cpu >= self.elevated_pct:
                if old_state == "NORMAL":
                    new_state = "ELEVATED"
            elif cpu <= self.recovery_pct:
                new_state = "NORMAL"
            else:
                if old_state == "CRITICAL":
                    new_state = "ELEVATED"

            new_state, shared_ram_pressure = self._sync_shared_state(new_state, local_ram_pressure)
            self.ram_pressure = shared_ram_pressure

            if new_state != old_state:
                self.state = new_state
                self.transitions += 1
                if self._on_change is not None:
                    callback_args = (old_state, new_state, cpu)

            result_state = self.state

        if callback_args is not None and self._on_change is not None:
            self._on_change(*callback_args)

        return result_state


SystemGovernor = CPUGovernor
