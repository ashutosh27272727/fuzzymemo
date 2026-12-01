from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, NamedTuple, Protocol, Sequence, TypeVar

try:
    from typing import ParamSpec
except ImportError:  # pragma: no cover
    from typing_extensions import ParamSpec  # type: ignore[assignment]

from .core import CacheStats, FuzzyCachedFunction, _validate_config, fuzzy_cache
from .governor import CPUGovernor, _validate_pct
from .observability import format_json_event, format_prometheus
from .superopt import _time_kernel, superoptimize

_P = ParamSpec("_P")
_R = TypeVar("_R")


class TurboStats(NamedTuple):
    mode: str
    pressure_state: str
    cpu_pct: float
    pressure_transitions: int
    winner_backend: str
    kernel_us: float
    cache_lookup_us: float
    cache_worthwhile: bool
    jit_speedup: float
    switches: int
    bypass_calls: int
    cache_stats: CacheStats
    ram_pct: float = 0.0
    ram_pressure: bool = False
    drift_samples: int = 0
    max_observed_error: float = 0.0
    drift_tightens: int = 0
    total_hits: int = 0
    total_misses: int = 0
    total_evictions: int = 0
    total_expirations: int = 0


class AutoTurboFunction(Protocol[_P, _R]):
    __name__: str
    __doc__: str | None

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R: ...
    def turbo_info(self) -> TurboStats: ...
    def cache_clear(self) -> None: ...
    def prometheus_metrics(self, name: str = ...) -> str: ...
    def json_status(self, event: str = ..., name: str = ...) -> str: ...
    def stop_governor(self) -> None: ...


def _scale_tolerances(
    tol_tuple: tuple[float | None, ...],
    mult: float,
    floors: tuple[float | None, ...] | None = None,
) -> tuple[float | None, ...]:
    scaled: list[float | None] = []
    for i, t in enumerate(tol_tuple):
        if t is None:
            scaled.append(None)
        else:
            val = t * mult
            if floors is not None and floors[i] is not None:
                val = max(floors[i], val)  # type: ignore[arg-type]
            scaled.append(val)
    return tuple(scaled)


def _validate_turbo_params(
    min_hit_rate: float,
    check_interval: int,
    cooldown_calls: int,
    min_kernel_us: float | None,
    critical_tolerance_mult: float,
    drift_sample_rate: int,
    max_error: float | None,
    elevated_cpu_pct: float,
    critical_cpu_pct: float,
    recovery_cpu_pct: float,
    ram_critical_pct: float,
    governor_poll_interval: float,
) -> None:
    if isinstance(min_hit_rate, bool) or not isinstance(min_hit_rate, (int, float)):
        raise ValueError(f"min_hit_rate must be a finite float in [0.0, 1.0], got {min_hit_rate!r}.")
    mhr = float(min_hit_rate)
    if not math.isfinite(mhr) or mhr < 0.0 or mhr > 1.0:
        raise ValueError(f"min_hit_rate must be in [0.0, 1.0], got {min_hit_rate!r}.")

    for name, val, minimum in (
        ("check_interval", check_interval, 1),
        ("cooldown_calls", cooldown_calls, 1),
        ("drift_sample_rate", drift_sample_rate, 0),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}.")

    if min_kernel_us is not None:
        if isinstance(min_kernel_us, bool) or not isinstance(min_kernel_us, (int, float)):
            raise ValueError(f"min_kernel_us must be a finite non-negative number or None, got {min_kernel_us!r}.")
        mku = float(min_kernel_us)
        if not math.isfinite(mku) or mku < 0.0:
            raise ValueError(f"min_kernel_us must be >= 0 or None, got {min_kernel_us!r}.")

    if isinstance(critical_tolerance_mult, bool) or not isinstance(critical_tolerance_mult, (int, float)):
        raise ValueError(f"critical_tolerance_mult must be a finite positive number, got {critical_tolerance_mult!r}.")
    ctm = float(critical_tolerance_mult)
    if not math.isfinite(ctm) or ctm <= 0.0:
        raise ValueError(f"critical_tolerance_mult must be finite and > 0, got {critical_tolerance_mult!r}.")

    if max_error is not None:
        if isinstance(max_error, bool) or not isinstance(max_error, (int, float)):
            raise ValueError(f"max_error must be a finite non-negative number or None, got {max_error!r}.")
        me = float(max_error)
        if not math.isfinite(me) or me < 0.0:
            raise ValueError(f"max_error must be >= 0 or None, got {max_error!r}.")

    rec = _validate_pct("recovery_cpu_pct", recovery_cpu_pct, allow_over_100=True)
    elev = _validate_pct("elevated_cpu_pct", elevated_cpu_pct, allow_over_100=True)
    crit = _validate_pct("critical_cpu_pct", critical_cpu_pct, allow_over_100=True)
    if not (0.0 <= rec <= elev <= crit):
        raise ValueError("Thresholds must satisfy 0 <= recovery_cpu_pct <= elevated_cpu_pct <= critical_cpu_pct.")
    _validate_pct("ram_critical_pct", ram_critical_pct, allow_over_100=False)

    if isinstance(governor_poll_interval, bool) or not isinstance(governor_poll_interval, (int, float)):
        raise ValueError(f"governor_poll_interval must be >= 0, got {governor_poll_interval!r}.")
    if not math.isfinite(float(governor_poll_interval)) or float(governor_poll_interval) < 0.0:
        raise ValueError(f"governor_poll_interval must be >= 0, got {governor_poll_interval!r}.")


def _make_arg_resolver(
    func: Callable[..., Any],
    n_tols: int,
) -> Callable[[tuple[Any, ...], dict[str, Any]], tuple[Any, ...]]:
    try:
        sig: inspect.Signature | None = inspect.signature(func)
    except (ValueError, TypeError):
        sig = None

    func_name = getattr(func, "__name__", "wrapped")

    def _resolve(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        if not kwargs and len(args) == n_tols:
            return args
        if sig is not None:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            if bound.kwargs:
                extra = ", ".join(bound.kwargs.keys())
                raise TypeError(f"{func_name}() keyword-only arguments ({extra}) cannot be mapped to positional tolerances.")
            pos_args = bound.args
        else:
            if kwargs:
                raise TypeError(f"{func_name}() does not accept keyword arguments without an inspectable signature.")
            pos_args = args

        if len(pos_args) != n_tols:
            raise TypeError(f"{func_name}() expected {n_tols} positional arguments matching tolerances, got {len(pos_args)}.")
        return pos_args

    return _resolve


def _fuzzy_inputs_finite(args: tuple[Any, ...], tols: tuple[float | None, ...]) -> bool:
    for v, t in zip(args, tols):
        if t is not None:
            try:
                if not math.isfinite(v * (1.0 / t)):
                    return False
            except Exception:
                return False
    return True


def auto_turbo(
    tolerances: float | int | None | Sequence[float | int | None],
    maxsize: int = 4096,
    interpolate: bool = True,
    ttl: float | None = None,
    thread_safe: bool = True,
    use_superopt: bool = True,
    allow_fastmath: bool = True,
    min_hit_rate: float = 0.30,
    check_interval: int = 200,
    cooldown_calls: int = 400,
    min_kernel_us: float | None = None,
    enable_governor: bool = True,
    elevated_cpu_pct: float = 70.0,
    critical_cpu_pct: float = 85.0,
    recovery_cpu_pct: float = 60.0,
    ram_critical_pct: float = 85.0,
    critical_tolerance_mult: float = 3.0,
    governor_poll_interval: float = 1.0,
    background_governor: bool = False,
    shared_state_path: str | Path | None = None,
    cpu_provider: Callable[[], float] | None = None,
    ram_provider: Callable[[], float] | None = None,
    on_pressure_change: Callable[[str, str, float], None] | None = None,
    drift_sample_rate: int = 0,
    max_error: float | None = None,
) -> Callable[[Callable[_P, _R]], AutoTurboFunction[_P, _R]]:
    """
    4-Layer Adaptive Accelerator (v1.0.0):
      1. Adaptive Auto-Router + Live Drift Auditing (shadow sampling)
      2. Fuzzy Memoizer v4 (sync + native async singleflight support)
      3. Micro-Superoptimizer (Numba JIT/SIMD race for sync kernels)
      4. Background CPU/RAM Pressure Governor + Multi-Process Coordination + Observability

    Note:
      For ``async def`` coroutines, caching uses singleflight nearest-bucket LRU+TTL
      coalescing (no D+1 axial interpolation fan-out and no Numba JIT).
    """
    base_tols = _validate_config(tolerances, maxsize, ttl)
    _validate_turbo_params(
        min_hit_rate=min_hit_rate,
        check_interval=check_interval,
        cooldown_calls=cooldown_calls,
        min_kernel_us=min_kernel_us,
        critical_tolerance_mult=critical_tolerance_mult,
        drift_sample_rate=drift_sample_rate,
        max_error=max_error,
        elevated_cpu_pct=elevated_cpu_pct,
        critical_cpu_pct=critical_cpu_pct,
        recovery_cpu_pct=recovery_cpu_pct,
        ram_critical_pct=ram_critical_pct,
        governor_poll_interval=governor_poll_interval,
    )
    tol_floors = tuple(None if t is None else min(1e-12, t * 1e-6) for t in base_tols)
    ram_maxsize = min(maxsize, max(1, maxsize // 4))
    n_tols = len(base_tols)

    def decorator(func: Callable[_P, _R]) -> AutoTurboFunction[_P, _R]:
        is_async = inspect.iscoroutinefunction(func)
        resolve_args = _make_arg_resolver(func, n_tols)
        init_lock = threading.Lock()
        state_lock: Any = threading.Lock() if thread_safe else contextlib.nullcontext()
        initialized = False

        current_tols = base_tols
        mode = "CACHED"
        winner_backend = "async_python" if is_async else "python"
        kernel_us = 0.0
        cache_lookup_us = 0.0
        cache_worthwhile = True
        jit_speedup = 1.0
        switches = 0
        bypass_calls = 0

        # Drift auditing telemetry
        drift_counter = 0
        drift_samples = 0
        max_observed_error = 0.0
        drift_tightens = 0

        governor = (
            CPUGovernor(
                elevated_pct=elevated_cpu_pct,
                critical_pct=critical_cpu_pct,
                recovery_pct=recovery_cpu_pct,
                ram_critical_pct=ram_critical_pct,
                poll_interval=governor_poll_interval,
                cpu_provider=cpu_provider,
                ram_provider=ram_provider,
                on_pressure_change=on_pressure_change,
                shared_state_path=shared_state_path,
                background=background_governor,
            )
            if enable_governor
            else None
        )

        # --- ASYNC COROUTINE PATH (WITH SINGLEFLIGHT COALESCING, LRU, TTL, ROUTER & DRIFT) ---
        if is_async:
            async_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
            inflight: dict[tuple[Any, ...], asyncio.Task[Any]] = {}
            a_hits = 0
            a_misses = 0
            a_evictions = 0
            a_expirations = 0
            a_window_calls = 0
            a_prev_hits = 0
            a_prev_misses = 0
            a_bypass_since_switch = 0

            def _quantize_key(args: tuple[Any, ...], tols: tuple[float | None, ...]) -> tuple[Any, ...] | None:
                key: list[Any] = []
                for v, t in zip(args, tols):
                    if t is None:
                        key.append(v)
                    else:
                        if isinstance(v, bool) or not isinstance(v, (int, float)):
                            return None
                        scaled = v * (1.0 / t)
                        if not math.isfinite(scaled):
                            return None
                        key.append(int(scaled + (0.5 if scaled >= 0.0 else -0.5)))
                return tuple(key)

            def _evict_async_to_cap(cap: int, now: float) -> None:
                nonlocal a_evictions, a_expirations
                while len(async_cache) > cap:
                    if ttl is not None:
                        oldest_k, oldest_v = next(iter(async_cache.items()))
                        if now >= oldest_v[1]:
                            del async_cache[oldest_k]
                            a_expirations += 1
                            continue
                    async_cache.popitem(last=False)
                    a_evictions += 1

            def _active_cap() -> int:
                return ram_maxsize if (governor is not None and governor.ram_pressure) else maxsize

            def _consume_task_exc(task: asyncio.Task[Any]) -> None:
                if not task.cancelled():
                    task.exception()

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                nonlocal a_hits, a_misses, a_evictions, a_expirations, bypass_calls
                nonlocal mode, switches, a_window_calls, a_prev_hits, a_prev_misses, a_bypass_since_switch
                nonlocal current_tols, drift_counter, drift_samples, max_observed_error, drift_tightens

                pos_args = resolve_args(args, kwargs)

                if governor is not None and not background_governor:
                    governor.poll()

                is_critical = governor is not None and governor.state == "CRITICAL"
                is_ram_pressure = governor is not None and governor.ram_pressure
                cap = ram_maxsize if is_ram_pressure else maxsize

                if is_ram_pressure:
                    _evict_async_to_cap(cap, time.monotonic())

                if mode == "BYPASS" and not is_critical and not is_ram_pressure:
                    bypass_calls += 1
                    a_bypass_since_switch += 1
                    if a_bypass_since_switch >= cooldown_calls:
                        a_prev_hits, a_prev_misses = a_hits, a_misses
                        a_window_calls = 0
                        mode = "CACHED"
                        switches += 1
                    return await func(*pos_args)

                active_tols = (
                    _scale_tolerances(current_tols, critical_tolerance_mult)
                    if (is_critical or is_ram_pressure)
                    else current_tols
                )

                key = _quantize_key(pos_args, active_tols)
                if key is None:
                    bypass_calls += 1
                    return await func(*pos_args)

                now = time.monotonic()
                if key in async_cache:
                    entry = async_cache[key]
                    if ttl is None:
                        async_cache.move_to_end(key)
                        a_hits += 1
                        out = entry
                    elif now < entry[1]:
                        async_cache.move_to_end(key)
                        a_hits += 1
                        out = entry[0]
                    else:
                        del async_cache[key]
                        a_expirations += 1
                        out = None
                        key_hit = False
                    if ttl is None or now < entry[1]:
                        key_hit = True
                else:
                    key_hit = False
                    out = None

                if not key_hit:
                    existing_task = inflight.get(key)
                    if existing_task is not None:
                        a_hits += 1
                        out = await asyncio.shield(existing_task)
                    else:
                        a_misses += 1
                        effective_ttl = (float(ttl) * 2.0 if is_critical else float(ttl)) if ttl is not None else None

                        async def _run_and_cache(k: tuple[Any, ...], call_args: tuple[Any, ...], eff_ttl: float | None) -> Any:
                            try:
                                result = await func(*call_args)
                                cur_cap = _active_cap()
                                store_now = time.monotonic()
                                if k in async_cache:
                                    async_cache[k] = result if eff_ttl is None else (result, store_now + eff_ttl)
                                    async_cache.move_to_end(k)
                                else:
                                    _evict_async_to_cap(max(0, cur_cap - 1), store_now)
                                    async_cache[k] = result if eff_ttl is None else (result, store_now + eff_ttl)
                                return result
                            finally:
                                inflight.pop(k, None)

                        loop = asyncio.get_running_loop()
                        task = loop.create_task(_run_and_cache(key, pos_args, effective_ttl))
                        task.add_done_callback(_consume_task_exc)
                        inflight[key] = task
                        out = await asyncio.shield(task)

                if not is_critical and not is_ram_pressure:
                    if drift_sample_rate > 0:
                        drift_counter += 1
                        if drift_counter >= drift_sample_rate:
                            drift_counter = 0
                            exact = await func(*pos_args)
                            if (
                                isinstance(out, (int, float))
                                and not isinstance(out, bool)
                                and isinstance(exact, (int, float))
                                and not isinstance(exact, bool)
                            ):
                                err = abs(out - exact)
                                drift_samples += 1
                                if err > max_observed_error:
                                    max_observed_error = err
                                if max_error is not None and err > max_error:
                                    tightened = _scale_tolerances(current_tols, 0.5, floors=tol_floors)
                                    if tightened != current_tols:
                                        current_tols = tightened
                                        async_cache.clear()
                                        a_prev_hits, a_prev_misses = a_hits, a_misses
                                        a_window_calls = 0
                                        drift_tightens += 1

                    a_window_calls += 1
                    if a_window_calls >= check_interval:
                        dh = max(0, a_hits - a_prev_hits)
                        dm = max(0, a_misses - a_prev_misses)
                        a_prev_hits, a_prev_misses = a_hits, a_misses
                        a_window_calls = 0
                        total = dh + dm
                        if total > 0 and (dh / total) < min_hit_rate:
                            mode = "BYPASS"
                            a_bypass_since_switch = 0
                            switches += 1

                return out

            def async_info() -> TurboStats:
                total = a_hits + a_misses
                hr = (a_hits / total * 100.0) if total else 0.0
                cap = _active_cap()
                cs = CacheStats(a_hits, a_misses, a_evictions, a_expirations, bypass_calls, len(async_cache), cap, hr)
                return TurboStats(
                    mode=mode,
                    pressure_state=governor.state if governor else "DISABLED",
                    cpu_pct=governor.last_cpu_pct if governor else 0.0,
                    pressure_transitions=governor.transitions if governor else 0,
                    winner_backend=winner_backend,
                    kernel_us=0.0,
                    cache_lookup_us=0.0,
                    cache_worthwhile=True,
                    jit_speedup=1.0,
                    switches=switches,
                    bypass_calls=bypass_calls,
                    cache_stats=cs,
                    ram_pct=governor.last_ram_pct if governor else 0.0,
                    ram_pressure=governor.ram_pressure if governor else False,
                    drift_samples=drift_samples,
                    max_observed_error=max_observed_error,
                    drift_tightens=drift_tightens,
                    total_hits=a_hits,
                    total_misses=a_misses,
                    total_evictions=a_evictions,
                    total_expirations=a_expirations,
                )

            def async_clear() -> None:
                nonlocal a_hits, a_misses, a_evictions, a_expirations, bypass_calls
                nonlocal a_window_calls, a_prev_hits, a_prev_misses
                async_cache.clear()
                a_hits = 0
                a_misses = 0
                a_evictions = 0
                a_expirations = 0
                bypass_calls = 0
                a_window_calls = 0
                a_prev_hits = 0
                a_prev_misses = 0

            async_wrapper.turbo_info = async_info
            async_wrapper.cache_clear = async_clear
            async_wrapper.prometheus_metrics = lambda name=func.__name__: format_prometheus(name, async_info())
            async_wrapper.json_status = lambda event="status", name=func.__name__: format_json_event(name, event, async_info())
            async_wrapper.stop_governor = lambda: governor.stop_background() if governor else None
            return async_wrapper  # type: ignore[return-value]

        # --- SYNC FAST PATH ---
        raw_kernel: Callable[..., Any] = func
        normal_cache: FuzzyCachedFunction[..., Any]
        elevated_cache: FuzzyCachedFunction[..., Any]
        critical_cache: FuzzyCachedFunction[..., Any]
        ram_safe_cache: FuzzyCachedFunction[..., Any]

        retired_hits = 0
        retired_misses = 0
        retired_evictions = 0
        retired_expirations = 0

        def _retire_tier_stats(*tiers: FuzzyCachedFunction[..., Any]) -> None:
            nonlocal retired_hits, retired_misses, retired_evictions, retired_expirations
            for tier in tiers:
                cs = tier.cache_info()
                retired_hits += cs.hits
                retired_misses += cs.misses
                retired_evictions += cs.evictions
                retired_expirations += cs.expirations

        def _build_tiers(kernel: Callable[..., Any], tols: tuple[float | None, ...], retire_existing: bool = False) -> None:
            nonlocal normal_cache, elevated_cache, critical_cache, ram_safe_cache
            if retire_existing:
                _retire_tier_stats(normal_cache, elevated_cache, critical_cache, ram_safe_cache)
            wide = _scale_tolerances(tols, critical_tolerance_mult)
            normal_cache = fuzzy_cache(
                tolerances=tols, maxsize=maxsize, interpolate=interpolate, ttl=ttl, thread_safe=thread_safe
            )(kernel)
            elevated_cache = fuzzy_cache(
                tolerances=tols, maxsize=maxsize, interpolate=False, ttl=ttl, thread_safe=thread_safe
            )(kernel)
            critical_cache = fuzzy_cache(
                tolerances=wide,
                maxsize=maxsize,
                interpolate=False,
                ttl=(ttl * 2.0 if ttl is not None else None),
                thread_safe=thread_safe,
            )(kernel)
            ram_safe_cache = fuzzy_cache(
                tolerances=wide,
                maxsize=ram_maxsize,
                interpolate=False,
                ttl=ttl,
                thread_safe=thread_safe,
            )(kernel)

        _build_tiers(raw_kernel, current_tols, retire_existing=False)

        window_calls = 0
        prev_hits = 0
        prev_misses = 0
        prev_tier: Any = normal_cache
        bypass_since_switch = 0

        def _active_cache() -> FuzzyCachedFunction[..., Any]:
            if governor is None:
                return normal_cache
            if governor.ram_pressure:
                return ram_safe_cache
            st = governor.state
            if st == "CRITICAL":
                return critical_cache
            if st == "ELEVATED":
                return elevated_cache
            return normal_cache

        def _lazy_init(sample_args: tuple[Any, ...]) -> None:
            nonlocal initialized, raw_kernel, winner_backend
            nonlocal kernel_us, cache_lookup_us, cache_worthwhile, jit_speedup, mode

            with init_lock:
                if initialized:
                    return

                if use_superopt:
                    res = superoptimize(func, sample_args, allow_fastmath=allow_fastmath)
                    raw_kernel = res.kernel
                    winner_backend = res.winner_name
                    kernel_us = res.median_us
                    jit_speedup = res.speedup_vs_python
                    _build_tiers(raw_kernel, current_tols, retire_existing=False)
                else:
                    kernel_us = _time_kernel(raw_kernel, sample_args, iters=50) * 1e6

                # Probe cache hit latency using slightly offset args when possible so interpolation
                # exercises realistic neighbor lookups instead of sitting purely on grid nodes.
                probe_args = tuple(
                    (v + 0.37 * t) if (t is not None and isinstance(v, (int, float)) and math.isfinite(v + 0.37 * t)) else v
                    for v, t in zip(sample_args, current_tols)
                )
                try:
                    normal_cache(*probe_args)
                    cache_lookup_us = _time_kernel(normal_cache, probe_args, iters=50) * 1e6
                except Exception:
                    normal_cache.cache_clear()
                    normal_cache(*sample_args)
                    cache_lookup_us = _time_kernel(normal_cache, sample_args, iters=50) * 1e6
                normal_cache.cache_clear()

                threshold_us = (cache_lookup_us * 1.15) if min_kernel_us is None else min_kernel_us
                if kernel_us < threshold_us:
                    cache_worthwhile = False
                    mode = "BYPASS"
                else:
                    cache_worthwhile = True
                    mode = "CACHED"

                initialized = True

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal mode, switches, bypass_calls, window_calls, prev_hits, prev_misses, prev_tier, bypass_since_switch
            nonlocal current_tols, drift_counter, drift_samples, max_observed_error, drift_tightens

            pos_args = resolve_args(args, kwargs)

            if not initialized:
                if not _fuzzy_inputs_finite(pos_args, current_tols):
                    with state_lock:
                        bypass_calls += 1
                    return raw_kernel(*pos_args)
                _lazy_init(pos_args)

            if governor is not None:
                if not background_governor:
                    governor.poll()
                if not cache_worthwhile:
                    with state_lock:
                        bypass_calls += 1
                    return raw_kernel(*pos_args)
                if governor.ram_pressure:
                    for tier in (normal_cache, elevated_cache, critical_cache):
                        if tier.cache_info().currsize > 0:
                            with state_lock:
                                if tier.cache_info().currsize > 0:
                                    _retire_tier_stats(tier)
                                    tier.cache_clear()

            with state_lock:
                cur_mode = mode
                cache_fn = _active_cache()

            if cur_mode == "CACHED":
                out = cache_fn(*pos_args)

                # Live Drift Auditing (shadow sampling)
                if drift_sample_rate > 0:
                    should_sample = False
                    with state_lock:
                        drift_counter += 1
                        if drift_counter >= drift_sample_rate:
                            drift_counter = 0
                            should_sample = True
                    if should_sample:
                        exact = raw_kernel(*pos_args)
                        if (
                            isinstance(out, (int, float))
                            and not isinstance(out, bool)
                            and isinstance(exact, (int, float))
                            and not isinstance(exact, bool)
                        ):
                            err = abs(out - exact)
                            with state_lock:
                                drift_samples += 1
                                if err > max_observed_error:
                                    max_observed_error = err
                                if max_error is not None and err > max_error:
                                    tightened = _scale_tolerances(current_tols, 0.5, floors=tol_floors)
                                    if tightened != current_tols:
                                        current_tols = tightened
                                        _build_tiers(raw_kernel, current_tols, retire_existing=True)
                                        cache_fn = _active_cache()
                                        prev_tier = cache_fn
                                        prev_hits = 0
                                        prev_misses = 0
                                        window_calls = 0
                                        drift_tightens += 1

                with state_lock:
                    if prev_tier is not cache_fn:
                        info = cache_fn.cache_info()
                        prev_tier = cache_fn
                        prev_hits, prev_misses = info.hits, info.misses
                        window_calls = 0
                    window_calls += 1
                    if window_calls >= check_interval:
                        info = cache_fn.cache_info()
                        dh = max(0, info.hits - prev_hits)
                        dm = max(0, info.misses - prev_misses)
                        prev_hits, prev_misses = info.hits, info.misses
                        window_calls = 0
                        total = dh + dm
                        if total > 0 and (dh / total) < min_hit_rate:
                            mode = "BYPASS"
                            bypass_since_switch = 0
                            switches += 1
                return out

            with state_lock:
                bypass_calls += 1
                if cache_worthwhile:
                    bypass_since_switch += 1
                    if bypass_since_switch >= cooldown_calls:
                        active = _active_cache()
                        info = active.cache_info()
                        prev_tier = active
                        prev_hits, prev_misses = info.hits, info.misses
                        window_calls = 0
                        mode = "CACHED"
                        switches += 1
            return raw_kernel(*pos_args)

        def turbo_info() -> TurboStats:
            with state_lock:
                active = _active_cache()
                cs = active.cache_info()
                all_tiers = (normal_cache, elevated_cache, critical_cache, ram_safe_cache)
                t_hits = retired_hits
                t_misses = retired_misses
                t_evict = retired_evictions
                t_exp = retired_expirations
                for t in all_tiers:
                    tcs = cs if t is active else t.cache_info()
                    t_hits += tcs.hits
                    t_misses += tcs.misses
                    t_evict += tcs.evictions
                    t_exp += tcs.expirations
                return TurboStats(
                    mode=mode,
                    pressure_state=governor.state if governor is not None else "DISABLED",
                    cpu_pct=governor.last_cpu_pct if governor is not None else 0.0,
                    pressure_transitions=governor.transitions if governor is not None else 0,
                    winner_backend=winner_backend,
                    kernel_us=kernel_us,
                    cache_lookup_us=cache_lookup_us,
                    cache_worthwhile=cache_worthwhile,
                    jit_speedup=jit_speedup,
                    switches=switches,
                    bypass_calls=bypass_calls,
                    cache_stats=cs,
                    ram_pct=governor.last_ram_pct if governor is not None else 0.0,
                    ram_pressure=governor.ram_pressure if governor is not None else False,
                    drift_samples=drift_samples,
                    max_observed_error=max_observed_error,
                    drift_tightens=drift_tightens,
                    total_hits=t_hits,
                    total_misses=t_misses,
                    total_evictions=t_evict,
                    total_expirations=t_exp,
                )

        def cache_clear() -> None:
            nonlocal prev_hits, prev_misses, prev_tier, window_calls, bypass_calls
            nonlocal retired_hits, retired_misses, retired_evictions, retired_expirations
            with state_lock:
                normal_cache.cache_clear()
                elevated_cache.cache_clear()
                critical_cache.cache_clear()
                ram_safe_cache.cache_clear()
                retired_hits = 0
                retired_misses = 0
                retired_evictions = 0
                retired_expirations = 0
                prev_hits = 0
                prev_misses = 0
                prev_tier = _active_cache()
                window_calls = 0
                bypass_calls = 0

        wrapper.turbo_info = turbo_info
        wrapper.cache_clear = cache_clear
        wrapper.prometheus_metrics = lambda name=func.__name__: format_prometheus(name, turbo_info())
        wrapper.json_status = lambda event="status", name=func.__name__: format_json_event(name, event, turbo_info())
        wrapper.stop_governor = lambda: governor.stop_background() if governor else None
        return wrapper  # type: ignore[return-value]

    return decorator
