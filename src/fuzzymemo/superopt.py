from __future__ import annotations

import cmath
import math
import statistics
import time
from typing import Any, Callable, NamedTuple

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    njit = None
    _HAS_NUMBA = False


class SuperoptResult(NamedTuple):
    kernel: Callable[..., Any]
    winner_name: str
    median_us: float
    speedup_vs_python: float


def _time_kernel(fn: Callable[..., Any], sample_args: tuple[Any, ...], iters: int = 50) -> float:
    fn(*sample_args)
    batches = min(5, max(1, iters))
    per_batch = max(1, iters // batches)
    samples: list[float] = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(per_batch):
            fn(*sample_args)
        samples.append((time.perf_counter() - t0) / per_batch)
    return statistics.median(samples)


def _values_close(a: Any, b: Any, rtol: float, atol: float = 1e-9) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and (a is b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af = float(a)
        bf = float(b)
        if math.isnan(af) and math.isnan(bf):
            return True
        return math.isclose(af, bf, rel_tol=rtol, abs_tol=atol)
    if isinstance(a, complex) and isinstance(b, complex):
        if (cmath.isnan(a) and cmath.isnan(b)):
            return True
        return cmath.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            return False
        return all(_values_close(x, y, rtol, atol) for x, y in zip(a, b))
    if hasattr(a, "tolist") and hasattr(b, "tolist"):
        try:
            return _values_close(a.tolist(), b.tolist(), rtol, atol)
        except Exception:
            return False
    try:
        return bool(a == b)
    except Exception:
        return False


def superoptimize(
    func: Callable[..., Any],
    sample_args: tuple[Any, ...],
    allow_fastmath: bool = True,
    rtol: float = 1e-5,
    bench_iters: int = 50,
) -> SuperoptResult:
    """
    Races pure Python against compiled Numba @njit variants on the local CPU,
    validates accuracy against the Python baseline, and returns the fastest kernel.
    """
    baseline_val = func(*sample_args)
    base_time = _time_kernel(func, sample_args, iters=bench_iters)

    best_kernel = func
    best_name = "python"
    best_time = base_time

    if not _HAS_NUMBA:
        return SuperoptResult(best_kernel, best_name, best_time * 1e6, 1.0)

    candidates: list[tuple[str, dict[str, Any]]] = [
        ("njit_strict", {"fastmath": False, "nogil": True}),
    ]
    if allow_fastmath:
        candidates.append(("njit_fastmath", {"fastmath": True, "nogil": True}))
        candidates.append(("njit_fastmath_np", {"fastmath": True, "error_model": "numpy", "nogil": True}))

    for name, kwargs in candidates:
        try:
            compiled = njit(**kwargs)(func)
            test_val = compiled(*sample_args)
            if not _values_close(test_val, baseline_val, rtol=rtol, atol=1e-9):
                continue
            t = _time_kernel(compiled, sample_args, iters=bench_iters)
            if t < best_time:
                best_time = t
                best_kernel = compiled
                best_name = name
        except Exception:
            continue

    speedup = base_time / max(1e-12, best_time)
    return SuperoptResult(best_kernel, best_name, best_time * 1e6, speedup)
