import math
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fuzzymemo import CacheStats, fuzzy_cache


def test_validation_errors():
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=0.0)
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=-0.5)
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=float("nan"))
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=True)
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances="0.1")
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=0.1, maxsize=0)
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=0.1, maxsize=True)
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=0.1, ttl=-1.0)
    with pytest.raises(ValueError):
        fuzzy_cache(tolerances=0.1, ttl="bad")  # type: ignore[arg-type]


def test_kwargs_defaults_and_large_float_overflow():
    @fuzzy_cache(tolerances=(0.1, 0.1), interpolate=True)
    def calc(x, y=2.0):
        return x + y

    assert math.isclose(calc(1.0, 2.0), 3.0, abs_tol=1e-12)
    assert math.isclose(calc(x=1.0), 3.0, abs_tol=1e-12)
    assert math.isclose(calc(y=5.0, x=1.0), 6.0, abs_tol=1e-12)

    # Large finite float that overflows when scaled by 1/tol must safely bypass instead of OverflowError
    huge = 1e308
    assert calc(huge, 1.0) == huge + 1.0
    assert calc.cache_info().bypasses == 1


def test_interpolation_does_not_mutate_cached_mutable_values():
    class MutableVec:
        def __init__(self, values):
            self.values = list(values)

        def __add__(self, other):
            return MutableVec([a + b for a, b in zip(self.values, other.values)])

        def __sub__(self, other):
            return MutableVec([a - b for a, b in zip(self.values, other.values)])

        def __rmul__(self, scalar):
            return MutableVec([scalar * a for a in self.values])

        def __iadd__(self, other):
            for i in range(len(self.values)):
                self.values[i] += other.values[i]
            return self

    @fuzzy_cache(tolerances=(1.0, 1.0), interpolate=True)
    def vec_fn(x, y):
        return MutableVec([x + y, x - y])

    interpolated = vec_fn(0.25, 0.5)
    assert math.isclose(interpolated.values[0], 0.75, abs_tol=1e-12)
    # Cached node (0, 0) must remain uncorrupted
    exact_node = vec_fn(0.0, 0.0)
    assert exact_node.values == [0.0, 0.0]


def test_ttl_single_threaded_and_expired_eviction():
    calls = 0

    @fuzzy_cache(tolerances=0.5, maxsize=2, ttl=0.04, interpolate=False, thread_safe=False)
    def fn(x):
        nonlocal calls
        calls += 1
        time.sleep(0.01)
        return x * 10.0 + calls

    first = fn(1.0)
    assert fn(1.1) == first  # Must not be stored already-expired
    time.sleep(0.06)
    fn(2.0)  # Live entry
    fn(3.0)  # Should purge expired key 1 rather than evicting live key 2
    info = fn.cache_info()
    assert info.evictions == 0
    assert info.expirations >= 1
    assert fn(2.0) == 20.0 + 2  # Still cached!


def test_exact_linear_interpolation_zero_error():
    @fuzzy_cache(tolerances=(1.0, 1.0), interpolate=True)
    def plane(x, y):
        return 3.0 * x - 2.0 * y + 5.0

    # Axial linear interpolation on a linear plane must be exact to floating-point precision
    for x, y in [(1.25, 4.75), (-3.6, 2.1), (0.0, 0.0), (-0.4, -0.9)]:
        assert math.isclose(plane(x, y), 3.0 * x - 2.0 * y + 5.0, abs_tol=1e-12)


def test_nan_and_inf_bypass_safely():
    @fuzzy_cache(tolerances=0.1, interpolate=True)
    def f(x):
        return x * 2.0

    assert math.isnan(f(float("nan")))
    assert math.isinf(f(float("inf")))
    assert math.isinf(f(float("-inf")))

    info = f.cache_info()
    assert isinstance(info, CacheStats)
    assert info.bypasses == 3
    assert info.currsize == 0


def test_lru_eviction_protects_hot_keys():
    @fuzzy_cache(tolerances=1.0, maxsize=2, interpolate=False)
    def sq(x):
        return x * x

    sq(1.0)  # miss -> [1]
    sq(2.0)  # miss -> [1, 2]
    sq(1.0)  # hit  -> [2, 1] (1 is now MRU)
    sq(3.0)  # miss -> evicts 2 -> [1, 3]
    sq(1.0)  # hit!

    info = sq.cache_info()
    assert info.hits == 2
    assert info.misses == 3
    assert info.evictions == 1
    assert info.currsize == 2


def test_ttl_expiration():
    calls = 0

    @fuzzy_cache(tolerances=0.5, ttl=0.05, interpolate=False)
    def counter(x):
        nonlocal calls
        calls += 1
        return x + calls

    first = counter(10.0)
    second = counter(10.1)  # within tolerance & TTL -> hit
    assert first == second
    assert calls == 1

    time.sleep(0.07)
    third = counter(10.0)  # expired -> recomputes
    assert third != first
    assert calls == 2
    assert counter.cache_info().expirations == 1


def test_thread_safety_stress():
    @fuzzy_cache(tolerances=(0.1, None), maxsize=128, interpolate=True, thread_safe=True)
    def heavy(x, tag):
        return math.sin(x) + tag

    def worker(tid):
        for i in range(500):
            val = heavy((i % 20) * 0.03 + 0.01, tid % 3)
            assert math.isfinite(val)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, t) for t in range(8)]
        for f in futures:
            f.result()

    info = heavy.cache_info()
    assert info.currsize <= 128
    assert info.hits > 0


def test_metadata_and_clear():
    @fuzzy_cache(tolerances=0.1)
    def my_kernel(x):
        """Sample docstring."""
        return x + 1.0

    assert my_kernel.__name__ == "my_kernel"
    assert my_kernel.__doc__ == "Sample docstring."
    my_kernel(1.0)
    assert my_kernel.cache_info().currsize == 1
    my_kernel.cache_clear()
    assert my_kernel.cache_info().currsize == 0
