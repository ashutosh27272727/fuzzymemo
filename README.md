# fuzzymemo

**Adaptive 4-Layer Numeric Accelerator & Load-Shedding Governor for Python.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/fuzzymemo.svg)](https://pypi.org/project/fuzzymemo/)
[![CI](https://github.com/ashutosh27272727/fuzzymemo/actions/workflows/ci.yml/badge.svg)](https://github.com/ashutosh27272727/fuzzymemo/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](https://github.com/ashutosh27272727/fuzzymemo/blob/main/LICENSE)

Standard memoization (`functools.lru_cache`) fails on continuous floating-point streams because minor market or sensor jitter causes near-zero hit rates. Meanwhile, OS-level CPU throttling freezes or stalls overloaded VMs rather than degrading gracefully.

`fuzzymemo` solves both problems with a single `@auto_turbo` decorator: it auto-calibrates on your hardware, stacks quantized axial interpolation with runtime Numba JIT compilation, sheds CPU/RAM load gracefully during VM spikes, and exposes Prometheus and JSON telemetry out of the box.

---

## The 4-Layer Architecture

1. **Layer 1 — Adaptive Auto-Router (`turbo.py`)**
   Profiles your host CPU on the first call to compare compiled kernel latency against a warm cache lookup. If the kernel is already faster than 1.15× the lookup cost, it locks into `BYPASS` mode (zero lookup tax, zero approximation error). When caching wins, it monitors sliding-window hit rates—automatically bypassing random "chaos storms" and probing back when inputs re-cluster.
2. **Layer 2 — Fuzzy Memoizer v4 (`core.py`)**
   Compiles a fast-path wrapper at decoration time preserving keyword/default arguments with O(1) bounded LRU eviction, `NaN`/`Inf`/overflow safety bypasses, optional TTL, thread safety, and **axial linear interpolation** (D + 1 non-mutating neighbor lookups) to reduce quantization error by orders of magnitude.
3. **Layer 3 — Micro-Superoptimizer (`superopt.py`)**
   Races pure Python against compiled Numba `@njit` variants (`njit_strict`, `njit_fastmath`, `njit_fastmath_np`), validates numerical accuracy (scalars, tuples, complex, and array-like outputs) against the Python baseline, and locks in the fastest binary. Falls back cleanly to pure Python when Numba is not installed.
4. **Layer 4 — Background CPU & RAM Pressure Governor (`governor.py`)**
   Polls host utilization via `psutil` or `os.getloadavg()` in an optional thread-safe background daemon thread (zero hot-path syscalls) with hysteresis:
   * **`NORMAL` (< 70% CPU):** Tight tolerances with axial linear interpolation.
   * **`ELEVATED` (70%–85% CPU):** Flat nearest-bucket lookups (1 lookup vs. D + 1).
   * **`CRITICAL` (≥ 85% CPU, Brownout):** Widens tolerances by `critical_tolerance_mult` (default 3×) and doubles TTL to drive hit rates toward 99%+ and shed compute before the VM stalls.
   * **`RAM PRESSURE` (≥ 85% RAM):** Clears all non-compact tiers (`normal`, `elevated`, `critical`) and routes to a compact `maxsize // 4` tier (clamped to `<= maxsize`) to prevent OOM kills.

---

## Production Features

* **Live Drift Auditing:** Shadow-samples 1 out of every `drift_sample_rate` cached calls against the exact kernel; if error exceeds `max_error`, tolerances automatically halve (0.5×, bounded by a safe floor) and cache tiers rebuild cleanly.
* **Native `async`/`await` with Singleflight Coalescing:** Decorate `async def` coroutines directly with full `OrderedDict` LRU eviction, `ttl` expiration, drift auditing, chaos bypass, and cancellation-safe singleflight (`asyncio.shield` over isolated `Task`s so cancelling one caller never breaks coalesced waiters).
* **Multi-Process Shared VM State:** Point multiple Python services or workers at a shared `shared_state_path` for atomic JSON coordination of `CRITICAL` CPU and RAM pressure across the entire VM without self-latching after local recovery.
* **Zero-Dependency Observability & PEP 561 Typing:** Call `.prometheus_metrics()` (full `# HELP`/`# TYPE` headers and monotonic `*_total` counters) or `.json_status()` directly on any decorated function, backed by `ParamSpec`/`Protocol` type annotations (`FuzzyCachedFunction`, `AutoTurboFunction`).

---

## Verified Benchmarks

Measured on an 8-logical-CPU Windows 11 host (Python 3.11.9, Numba 0.68.1 + `psutil` 7.2.2, 29/29 unit tests passing):

| Workload | Blind Python | `@auto_turbo` | Speedup | Auto-Calibrated Strategy |
| :--- | ---: | ---: | ---: | :--- |
| **Live BTC/USDT Stream** (129 ticks) | `44.68 ms` | **`4.08 ms`** | **`11.0x`** | `njit_fastmath` + Fuzzy v4 (`CACHED`, Avg Err `$0.00113`) |
| **Robotics 3D IK** (20k frames) | `1.4376 s` | **`0.0996 s`** | **`14.4x`** | `njit_strict` (`BYPASS`, 0 error) |
| **Geo-Delivery Surge API** (20k reqs) | `1.1835 s` | **`0.1141 s`** | **`10.4x`** | `njit_fastmath_np` (`BYPASS`, 0 error) |
| **400-Step 3-Regime Stress** (30k ticks) | `3.4280 s` | **`0.3706 s`** | **`9.2x`** | `njit_strict` + Fuzzy v4 + Chaos Bypass (`89.9%` hit rate) |
| **40-Step 3-Regime Stream** (45k ticks) | `0.5632 s` | **`0.1269 s`** | **`4.4x`** | `njit_fastmath` (`BYPASS`, 0 error) |
| **Trivial Formula Guard** (20k calls) | `0.0040 s` | `0.0324 s` | `0.1x` | `python` (`BYPASS` guard — refused cache) |

**v1.0.0 Concurrency & Load-Shedding Verification:**
* **Async Singleflight (400 concurrent `asyncio.gather` calls):** Completed in `21.86 ms` with **`90.5%`** hit rate (`38` actual runs, `362` coalesced).
* **Live CPU Spike (`multiprocessing`, 8 workers):** Caught `100.0%` host CPU spike and transitioned `NORMAL -> ELEVATED -> CRITICAL -> ELEVATED -> NORMAL` (6 transitions, `100.0%` hit rate).
* **Live Drift Auditing:** Audited `24` shadow samples (`0.3662` max error) and auto-tightened tolerances `3` times when error crossed `max_error=0.25`.
* **Background RAM Governor (`45% -> 91%` RAM):** Switched to compact tier (`maxsize`: `256 -> 64`) and emitted full Prometheus & JSON telemetry.

---

## Installation

```bash
# Core zero-dependency package
pip install fuzzymemo

# Recommended: with Numba JIT superoptimizer and psutil CPU/RAM governor
pip install "fuzzymemo[jit,monitor]"
```

---

## Quickstart

### 1. Synchronous Compute Kernel (Full 4-Layer Stack)

```python
import math
from fuzzymemo import auto_turbo

@auto_turbo(
    tolerances=(0.25, None, 0.001, 0.005),  # None = exact match (e.g., strike)
    maxsize=4096,
    interpolate=True,
    use_superopt=True,
    enable_governor=True,
    background_governor=True,
    elevated_cpu_pct=70.0,
    critical_cpu_pct=85.0,
    ram_critical_pct=85.0,
    shared_state_path="/tmp/fuzzymemo_pressure.state",
    drift_sample_rate=500,
    max_error=0.01,
)
def price_option(spot, strike, t_expiry, vol):
    val = (spot - strike) * 0.01 + vol * math.sqrt(t_expiry)
    for _ in range(200):
        val = math.sin(val) + math.cos(val * 0.5)
    return val

result = price_option(59120.40, 59000.0, 0.082, 0.55)

# Inspect stats or export telemetry
print(price_option.turbo_info())
print(price_option.prometheus_metrics("price_option"))
print(price_option.json_status(event="heartbeat"))
```

### 2. Native Async with Singleflight Coalescing

```python
import asyncio
from fuzzymemo import auto_turbo

@auto_turbo(tolerances=(0.25, 0.01), maxsize=2048, ttl=30.0, background_governor=True)
async def fetch_and_score(price: float, vol: float) -> float:
    await asyncio.sleep(0.01)  # Simulated async work
    return price * vol * 0.15
```

---

## Documentation

* See **[INTEGRATION_GUIDE.md](https://github.com/ashutosh27272727/fuzzymemo/blob/main/INTEGRATION_GUIDE.md)** for full production wiring templates (FastAPI + `/metrics`, WebSockets, multi-tenant Linux VMs with `systemd`, and tuning playbooks).
* See **[fuzzy_memoizer_guide.tex](https://github.com/ashutosh27272727/fuzzymemo/blob/main/fuzzy_memoizer_guide.tex)** / **[fuzzy_memoizer_guide.pdf](https://github.com/ashutosh27272727/fuzzymemo/blob/main/fuzzy_memoizer_guide.pdf)** for the architectural whitepaper and detailed benchmark tables.

## License

MIT License — Copyright (c) 2026 Ashutosh. See [LICENSE](https://github.com/ashutosh27272727/fuzzymemo/blob/main/LICENSE) for details.
