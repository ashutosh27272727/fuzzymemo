# fuzzymemo v1.0.0 — Production Integration Guide

This guide covers how `fuzzymemo` executes at runtime and how to wire it into FastAPI services, async WebSockets, and multi-process VMs.

## 1. How the 4-Layer Engine Operates at Runtime

1. **Layer 1 — Adaptive Auto-Router (`turbo.py`)**: Profiles your host CPU on first call. If the compiled kernel is faster than `1.15x` a realistic interpolated cache hit, it locks into `BYPASS` mode (even under CPU/RAM pressure). Otherwise, it caches and automatically bypasses random chaos storms while probing for recovery.
2. **Layer 2 — Fuzzy Memoizer (`core.py`)**: Quantizes continuous float inputs into tolerance buckets, preserves keyword/default arguments, guards against `NaN`/`Inf`/scaling overflow, enforces an O(1) bounded LRU+TTL cap, and performs non-mutating axial linear interpolation (`D + 1` neighbor lookups).
3. **Layer 3 — Numba JIT Superoptimizer (`superopt.py`)**: Benchmarks pure Python against Numba `@njit` variants (`njit_strict`, `njit_fastmath`, `njit_fastmath_np`), verifies accuracy across scalars and compound/array outputs, and locks in the fastest backend.
4. **Layer 4 — Background CPU/RAM Governor (`governor.py`)**: Polls host CPU and RAM in a thread-safe daemon thread (zero hot-path syscalls) with hysteresis (`NORMAL -> ELEVATED -> CRITICAL -> RECOVERY`) and clears non-compact tiers under RAM pressure to switch to a compact `min(maxsize, max(1, maxsize // 4))` tier.

---

## 2. FastAPI + Prometheus `/metrics` Endpoint

```python
from contextlib import asynccontextmanager
import math
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fuzzymemo import auto_turbo

@auto_turbo(
    tolerances=(0.25, None, 0.001, 0.005),
    maxsize=4096,
    interpolate=True,
    use_superopt=True,
    enable_governor=True,
    background_governor=True,
    elevated_cpu_pct=70.0,
    critical_cpu_pct=85.0,
    ram_critical_pct=85.0,
    drift_sample_rate=500,
    max_error=0.01,
)
def price_option(spot: float, strike: float, t_expiry: float, vol: float) -> float:
    val = (spot - strike) * 0.01 + vol * math.sqrt(t_expiry)
    for _ in range(200):
        val = math.sin(val) + math.cos(val * 0.5)
    return val

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    price_option.stop_governor()

app = FastAPI(lifespan=lifespan)

@app.get('/price')
def get_price(spot: float, strike: float, t_expiry: float, vol: float):
    # Supports both positional and keyword arguments
    return {'price': price_option(spot=spot, strike=strike, t_expiry=t_expiry, vol=vol)}

@app.get('/metrics', response_class=PlainTextResponse)
def metrics():
    # Exports full # HELP / # TYPE Prometheus metrics with monotonic *_total counters
    return price_option.prometheus_metrics('price_option')
```

---

## 3. Async WebSocket Singleflight Coalescing

`async def` wrappers use nearest-bucket `OrderedDict` LRU+TTL caching (avoiding `D + 1` async fan-out) and isolate singleflight tasks with `asyncio.shield` so cancelling one caller does not fail coalesced waiters:

```python
import asyncio
import math
from fuzzymemo import auto_turbo

@auto_turbo(tolerances=(0.25, 0.01), maxsize=2048, ttl=30.0, background_governor=True)
async def score_tick(price: float, vol: float) -> float:
    await asyncio.sleep(0.002)
    return math.log1p(price) * vol * 100.0
```

---

## 4. Multi-Process Linux VMs (`systemd` / PM2)

```python
@auto_turbo(
    tolerances=(0.1, 0.1),
    enable_governor=True,
    background_governor=True,
    shared_state_path='/tmp/fuzzymemo_pressure.state',
)
def compute_signal(x: float, y: float) -> float:
    return (x * y) ** 0.5
```

> **Note:** Install `fuzzymemo[monitor]` (`psutil`) in production—especially on Windows where `os.getloadavg()` is unavailable—so `CPUGovernor` reads real host CPU and RAM utilization.

---

## 5. Production Tuning Playbook

| Parameter | Recommended Starting Value | Purpose |
| :--- | :--- | :--- |
| `tolerances` | Domain tick size (`None` for exact discrete args) | Controls quantization bucket width |
| `ttl` | `None` or domain freshness window in seconds | Bounds staleness for both sync and async caches |
| `drift_sample_rate` | `200`–`1000` | Shadow-audits 1 in N cached calls against exact kernel |
| `max_error` | Max acceptable absolute error | Auto-halves tolerances (`0.5x`) down to safe floor |
| `elevated_cpu_pct` | `70.0` | Drops axial interpolation to 1-lookup nearest bucket |
| `critical_cpu_pct` | `85.0` | Widens tolerances (`3x`) and doubles TTL |
| `ram_critical_pct` | `85.0` | Clears non-compact tiers and switches to compact tier |
