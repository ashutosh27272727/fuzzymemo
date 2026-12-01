from __future__ import annotations

import functools
import inspect
import math
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, NamedTuple, Protocol, Sequence, TypeVar

try:
    from typing import ParamSpec
except ImportError:  # pragma: no cover
    from typing_extensions import ParamSpec  # type: ignore[assignment]

_P = ParamSpec("_P")
_R = TypeVar("_R")


class CacheStats(NamedTuple):
    hits: int
    misses: int
    evictions: int
    expirations: int
    bypasses: int
    currsize: int
    maxsize: int
    hit_rate: float


class FuzzyCachedFunction(Protocol[_P, _R]):
    __name__: str
    __doc__: str | None
    generated_code: str

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R: ...
    def cache_info(self) -> CacheStats: ...
    def cache_clear(self) -> None: ...


def _validate_config(
    tolerances: float | int | None | Sequence[float | int | None],
    maxsize: int,
    ttl: float | None,
) -> tuple[float | None, ...]:
    if isinstance(tolerances, (str, bytes, dict, set, frozenset)):
        raise ValueError(f"tolerances must be a number, None, or sequence of numbers/None, got {type(tolerances).__name__}.")

    if tolerances is None or (isinstance(tolerances, (int, float)) and not isinstance(tolerances, bool)):
        tol_tuple: tuple[float | None, ...] = (None if tolerances is None else float(tolerances),)
    elif isinstance(tolerances, bool):
        raise ValueError(f"Tolerance must be a finite positive number or None, got {tolerances!r}.")
    else:
        raw_tols: list[float | None] = []
        try:
            items = list(tolerances)
        except TypeError as exc:
            raise ValueError(f"tolerances must be a number, None, or sequence of numbers/None, got {tolerances!r}.") from exc
        for i, t in enumerate(items):
            if t is None:
                raw_tols.append(None)
            elif isinstance(t, bool) or not isinstance(t, (int, float)):
                raise ValueError(f"Tolerance at index {i} must be a finite positive number or None, got {t!r}.")
            else:
                raw_tols.append(float(t))
        tol_tuple = tuple(raw_tols)

    if len(tol_tuple) == 0:
        raise ValueError("tolerances must contain at least one element.")

    for i, tol in enumerate(tol_tuple):
        if tol is not None and (not math.isfinite(tol) or tol <= 0.0):
            raise ValueError(f"Tolerance at index {i} must be a finite positive number or None, got {tol!r}.")

    if isinstance(maxsize, bool) or not isinstance(maxsize, int) or maxsize <= 0:
        raise ValueError(f"maxsize must be a positive integer, got {maxsize!r}.")

    if ttl is not None:
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
            raise ValueError(f"ttl must be a finite positive number or None, got {ttl!r}.")
        ttl_f = float(ttl)
        if not math.isfinite(ttl_f) or ttl_f <= 0.0:
            raise ValueError(f"ttl must be a finite positive number or None, got {ttl!r}.")

    return tol_tuple


def _resolve_wrapper_signature(
    func: Callable[..., Any],
    n: int,
    env: dict[str, Any],
) -> tuple[str, list[str]]:
    """
    Build a parameter signature and argument name list for the compiled wrapper.
    Preserves original parameter names and defaults when func has a fixed n-arg
    positional signature so keyword arguments and defaults work at native speed.
    """
    fallback_names = [f"a{i}" for i in range(n)]
    fallback_sig = ", ".join(fallback_names)
    try:
        sig = inspect.signature(func)
    except (ValueError, TypeError):
        return fallback_sig, fallback_names

    params = list(sig.parameters.values())
    if len(params) != n:
        return fallback_sig, fallback_names

    allowed_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    for p in params:
        if p.kind not in allowed_kinds or p.name.startswith("_fm_") or not p.name.isidentifier():
            return fallback_sig, fallback_names

    sig_parts: list[str] = []
    arg_names: list[str] = []
    saw_pos_only = False
    pos_only_closed = False

    for i, p in enumerate(params):
        if p.kind == inspect.Parameter.POSITIONAL_ONLY:
            saw_pos_only = True
        elif saw_pos_only and not pos_only_closed:
            sig_parts.append("/")
            pos_only_closed = True

        if p.default is inspect.Parameter.empty:
            sig_parts.append(p.name)
        else:
            default_key = f"_fm_d{i}"
            env[default_key] = p.default
            sig_parts.append(f"{p.name}={default_key}")
        arg_names.append(p.name)

    if saw_pos_only and not pos_only_closed:
        sig_parts.append("/")

    return ", ".join(sig_parts), arg_names


def fuzzy_cache(
    tolerances: float | int | None | Sequence[float | int | None],
    maxsize: int = 4096,
    interpolate: bool = False,
    ttl: float | None = None,
    thread_safe: bool = True,
) -> Callable[[Callable[_P, _R]], FuzzyCachedFunction[_P, _R]]:
    """
    Dynamically compiles a zero-overhead approximate memoization wrapper.

    Args:
        tolerances: Bucket width per positional argument (float > 0) or None for exact match.
        maxsize: Maximum number of cached grid points (O(1) LRU eviction).
        interpolate: Enable axial linear interpolation (requires numeric/additive return values).
        ttl: Optional time-to-live in seconds for cached entries.
        thread_safe: Protect cache mutations with a threading.Lock (safe for multi-threaded apps).
    """
    tol_tuple = _validate_config(tolerances, maxsize, ttl)
    n = len(tol_tuple)
    fuzzy_indices = [i for i, t in enumerate(tol_tuple) if t is not None]
    use_interp = interpolate and len(fuzzy_indices) > 0

    def decorator(func: Callable[_P, _R]) -> FuzzyCachedFunction[_P, _R]:
        cache: OrderedDict[Any, Any] = OrderedDict()
        # [hits, misses, evictions, expirations, bypasses]
        stats = [0, 0, 0, 0, 0]
        lock = threading.Lock() if thread_safe else None
        miss_sentinel = object()

        env: dict[str, Any] = {
            "_fm_func": func,
            "_fm_cache": cache,
            "_fm_stats": stats,
            "_fm_maxsize": maxsize,
            "_fm_MISS": miss_sentinel,
            "_fm_floor": math.floor,
            "_fm_isfinite": math.isfinite,
            "_fm_lock": lock,
            "_fm_monotonic": time.monotonic,
            "_fm_ttl": float(ttl) if ttl is not None else None,
        }

        wrapper_sig, arg_names = _resolve_wrapper_signature(func, n, env)
        call_orig_expr = ", ".join(arg_names)

        for i, tol in enumerate(tol_tuple):
            if tol is not None:
                env[f"_fm_t{i}"] = tol
                env[f"_fm_inv{i}"] = 1.0 / tol

        # Build _fm_get(key) helper (handles LRU + optional TTL + optional Lock)
        call_parts = []
        for i, tol in enumerate(tol_tuple):
            key_ref = "key" if n == 1 else f"key[{i}]"
            call_parts.append(key_ref if tol is None else f"{key_ref} * _fm_t{i}")
        call_expr = ", ".join(call_parts)

        if thread_safe:
            if ttl is None:
                get_fn = f"""
def _fm_get(key):
    with _fm_lock:
        res = _fm_cache.get(key, _fm_MISS)
        if res is not _fm_MISS:
            _fm_cache.move_to_end(key)
            _fm_stats[0] += 1
            return res
    res = _fm_func({call_expr})
    with _fm_lock:
        _fm_stats[1] += 1
        if key not in _fm_cache:
            if len(_fm_cache) >= _fm_maxsize:
                _fm_cache.popitem(last=False)
                _fm_stats[2] += 1
            _fm_cache[key] = res
    return res
""".strip()
            else:
                get_fn = f"""
def _fm_get(key):
    now = _fm_monotonic()
    with _fm_lock:
        entry = _fm_cache.get(key, _fm_MISS)
        if entry is not _fm_MISS:
            if now < entry[1]:
                _fm_cache.move_to_end(key)
                _fm_stats[0] += 1
                return entry[0]
            del _fm_cache[key]
            _fm_stats[3] += 1
    res = _fm_func({call_expr})
    now2 = _fm_monotonic()
    exp = now2 + _fm_ttl
    with _fm_lock:
        _fm_stats[1] += 1
        if key in _fm_cache:
            _fm_cache[key] = (res, exp)
            _fm_cache.move_to_end(key)
        else:
            while len(_fm_cache) >= _fm_maxsize:
                oldest_k, oldest_v = next(iter(_fm_cache.items()))
                if now2 >= oldest_v[1]:
                    del _fm_cache[oldest_k]
                    _fm_stats[3] += 1
                else:
                    _fm_cache.popitem(last=False)
                    _fm_stats[2] += 1
            _fm_cache[key] = (res, exp)
    return res
""".strip()
        else:
            if ttl is None:
                get_fn = f"""
def _fm_get(key):
    res = _fm_cache.get(key, _fm_MISS)
    if res is not _fm_MISS:
        _fm_cache.move_to_end(key)
        _fm_stats[0] += 1
        return res
    _fm_stats[1] += 1
    res = _fm_func({call_expr})
    if len(_fm_cache) >= _fm_maxsize:
        _fm_cache.popitem(last=False)
        _fm_stats[2] += 1
    _fm_cache[key] = res
    return res
""".strip()
            else:
                get_fn = f"""
def _fm_get(key):
    now = _fm_monotonic()
    entry = _fm_cache.get(key, _fm_MISS)
    if entry is not _fm_MISS:
        if now < entry[1]:
            _fm_cache.move_to_end(key)
            _fm_stats[0] += 1
            return entry[0]
        del _fm_cache[key]
        _fm_stats[3] += 1
    _fm_stats[1] += 1
    res = _fm_func({call_expr})
    now2 = _fm_monotonic()
    exp = now2 + _fm_ttl
    while len(_fm_cache) >= _fm_maxsize:
        oldest_k, oldest_v = next(iter(_fm_cache.items()))
        if now2 >= oldest_v[1]:
            del _fm_cache[oldest_k]
            _fm_stats[3] += 1
        else:
            _fm_cache.popitem(last=False)
            _fm_stats[2] += 1
    _fm_cache[key] = (res, exp)
    return res
""".strip()

        # Scale inputs and guard against NaN / Inf / scaling overflow on fuzzy dimensions
        scale_lines = [f"    _fm_s{i} = {arg_names[i]} * _fm_inv{i}" for i in fuzzy_indices]
        if fuzzy_indices:
            finite_checks = " and ".join(f"_fm_isfinite(_fm_s{i})" for i in fuzzy_indices)
            guard_block = (
                f"{chr(10).join(scale_lines)}\n"
                f"    if not ({finite_checks}):\n"
                f"        _fm_stats[4] += 1\n"
                f"        return _fm_func({call_orig_expr})\n"
            )
        else:
            guard_block = ""

        if not use_interp:
            key_parts = []
            for i, tol in enumerate(tol_tuple):
                if tol is None:
                    key_parts.append(arg_names[i])
                else:
                    key_parts.append(f"int(_fm_s{i} + (0.5 if _fm_s{i} >= 0.0 else -0.5))")
            key_expr = key_parts[0] if n == 1 else f"({', '.join(key_parts)})"

            wrapper_fn = f"""
def wrapper({wrapper_sig}):
{guard_block}    return _fm_get({key_expr})
""".strip()
        else:
            base_key_parts = []
            interp_prep_lines = []
            for i, tol in enumerate(tol_tuple):
                if tol is None:
                    base_key_parts.append(arg_names[i])
                else:
                    base_key_parts.append(f"_fm_b{i}")
                    interp_prep_lines.append(f"    _fm_b{i} = _fm_floor(_fm_s{i})")
                    interp_prep_lines.append(f"    _fm_w{i} = _fm_s{i} - _fm_b{i}")

            base_key_expr = base_key_parts[0] if n == 1 else f"({', '.join(base_key_parts)})"
            interp_lines: list[str] = []
            if len(fuzzy_indices) == 1:
                idx = fuzzy_indices[0]
                if n == 1:
                    neighbor_expr = f"_fm_b{idx} + 1"
                else:
                    parts = list(base_key_parts)
                    parts[idx] = f"_fm_b{idx} + 1"
                    neighbor_expr = f"({', '.join(parts)})"
                interp_lines.append(f"    if _fm_w{idx}:")
                interp_lines.append(f"        return _fm_base + _fm_w{idx} * (_fm_get({neighbor_expr}) - _fm_base)")
                interp_lines.append("    return _fm_base")
            else:
                interp_lines.append("    _fm_delta = 0.0")
                interp_lines.append("    _fm_has_delta = False")
                for idx in fuzzy_indices:
                    parts = list(base_key_parts)
                    parts[idx] = f"_fm_b{idx} + 1"
                    neighbor_expr = f"({', '.join(parts)})"
                    interp_lines.append(f"    if _fm_w{idx}:")
                    interp_lines.append(f"        _fm_step = _fm_w{idx} * (_fm_get({neighbor_expr}) - _fm_base)")
                    interp_lines.append("        if _fm_has_delta:")
                    interp_lines.append("            _fm_delta = _fm_delta + _fm_step")
                    interp_lines.append("        else:")
                    interp_lines.append("            _fm_delta = _fm_step")
                    interp_lines.append("            _fm_has_delta = True")
                interp_lines.append("    return (_fm_base + _fm_delta) if _fm_has_delta else _fm_base")

            wrapper_fn = f"""
def wrapper({wrapper_sig}):
{guard_block}{chr(10).join(interp_prep_lines)}
    _fm_base = _fm_get({base_key_expr})
{chr(10).join(interp_lines)}
""".strip()

        source = f"{get_fn}\n\n{wrapper_fn}"
        exec(source, env)
        wrapper = env["wrapper"]
        functools.update_wrapper(wrapper, func)

        def cache_info() -> CacheStats:
            if lock is not None:
                with lock:
                    h, m, e, x, b = stats
                    sz = len(cache)
            else:
                h, m, e, x, b = stats
                sz = len(cache)
            total = h + m
            return CacheStats(
                hits=h,
                misses=m,
                evictions=e,
                expirations=x,
                bypasses=b,
                currsize=sz,
                maxsize=maxsize,
                hit_rate=(h / total * 100.0) if total else 0.0,
            )

        def cache_clear() -> None:
            if lock is not None:
                with lock:
                    cache.clear()
                    stats[:] = [0, 0, 0, 0, 0]
            else:
                cache.clear()
                stats[:] = [0, 0, 0, 0, 0]

        wrapper.cache_info = cache_info
        wrapper.cache_clear = cache_clear
        wrapper.generated_code = source
        return wrapper  # type: ignore[return-value]

    return decorator
