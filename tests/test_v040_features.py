import asyncio
import json
import math
import time

from fuzzymemo import CPUGovernor, auto_turbo


def test_live_drift_auditing_tightens_tolerances():
    def steep_curve(x):
        return x * x * x

    fn = auto_turbo(
        tolerances=1.0,
        interpolate=False,
        use_superopt=False,
        min_kernel_us=0.0,
        enable_governor=False,
        drift_sample_rate=2,
        max_error=0.5,
    )(steep_curve)

    # Loose tolerance (1.0) on x^3 around x=10 causes huge error -> triggers auto-tightening
    for i in range(10):
        fn(10.0 + i * 0.09)

    info = fn.turbo_info()
    assert info.drift_samples >= 4
    assert info.max_observed_error > 0.5
    assert info.drift_tightens >= 1


def test_async_auto_turbo_support():
    calls = 0

    @auto_turbo(tolerances=0.1, enable_governor=False)
    async def async_pricer(x):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return x * 2.0

    async def _run():
        r1 = await async_pricer(10.01)
        r2 = await async_pricer(10.02)  # Same 0.1 bucket -> cache hit
        assert r1 == r2
        info = async_pricer.turbo_info()
        assert info.cache_stats.hits == 1
        assert info.cache_stats.misses == 1
        assert calls == 1

    asyncio.run(_run())


def test_background_governor_thread_and_ram_pressure():
    fake_ram = [92.0]

    fn = auto_turbo(
        tolerances=0.1,
        maxsize=64,
        use_superopt=False,
        min_kernel_us=0.0,
        enable_governor=True,
        background_governor=True,
        governor_poll_interval=0.05,
        ram_critical_pct=85.0,
        cpu_provider=lambda: 20.0,
        ram_provider=lambda: fake_ram[0],
    )(lambda x: math.sin(x))

    try:
        time.sleep(0.12)
        fn(1.5)
        info = fn.turbo_info()
        assert info.ram_pressure is True
        assert info.ram_pct == 92.0
        assert info.cache_stats.maxsize == 16  # 64 // 4 compact RAM-safe tier
    finally:
        fn.stop_governor()


def test_multiprocess_shared_state_coordination(tmp_path):
    shared_file = tmp_path / "fuzzymemo_pressure.state"

    gov_a = CPUGovernor(
        critical_pct=85.0,
        poll_interval=0.0,
        cpu_provider=lambda: 91.0,
        shared_state_path=shared_file,
    )
    gov_b = CPUGovernor(
        critical_pct=85.0,
        poll_interval=0.0,
        cpu_provider=lambda: 15.0,  # Process B sees low local CPU
        shared_state_path=shared_file,
    )

    assert gov_a.poll() == "CRITICAL"
    assert gov_b.poll() == "CRITICAL"  # Coordinated via shared VM state file


def test_observability_prometheus_and_json():
    fn = auto_turbo(
        tolerances=0.1,
        use_superopt=False,
        min_kernel_us=0.0,
        enable_governor=False,
    )(lambda x: x + 1.0)

    fn(5.0)
    fn(5.01)

    prom = fn.prometheus_metrics("demo_kernel")
    assert 'fuzzymemo_hit_rate{func="demo_kernel"}' in prom
    assert 'fuzzymemo_ram_percent{func="demo_kernel"}' in prom
    assert "# TYPE fuzzymemo_cache_hits_total counter" in prom
    assert "# TYPE fuzzymemo_cpu_percent gauge" in prom
    assert "# HELP fuzzymemo_drift_tightens_total" in prom

    raw_json = fn.json_status("healthcheck", name="demo_kernel")
    parsed = json.loads(raw_json)
    assert parsed["func"] == "demo_kernel"
    assert parsed["event"] == "healthcheck"
    assert parsed["hits"] == 1


def test_observability_handles_nan_inf_safely():
    from fuzzymemo import format_json_event, format_prometheus
    from fuzzymemo.core import CacheStats
    from fuzzymemo.turbo import TurboStats

    cs = CacheStats(1, 1, 0, 0, 0, 1, 10, 50.0)
    ts = TurboStats(
        mode="CACHED",
        pressure_state="NORMAL",
        cpu_pct=float("nan"),
        pressure_transitions=0,
        winner_backend="python",
        kernel_us=1.0,
        cache_lookup_us=0.5,
        cache_worthwhile=True,
        jit_speedup=1.0,
        switches=0,
        bypass_calls=0,
        cache_stats=cs,
        ram_pct=float("inf"),
        max_observed_error=float("nan"),
    )
    prom = format_prometheus("bad-metric", ts)
    assert 'fuzzymemo_cpu_percent{func="bad_metric"} NaN' in prom
    assert 'fuzzymemo_ram_percent{func="bad_metric"} +Inf' in prom

    parsed = json.loads(format_json_event("bad", "check", ts))
    assert parsed["cpu_pct"] is None
    assert parsed["ram_pct"] is None
    assert parsed["max_observed_error"] is None


def test_async_singleflight_prevents_stampede():
    calls = 0

    @auto_turbo(tolerances=0.1, enable_governor=False)
    async def slow_async(x):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return x * 3.0

    async def _run():
        # Fire 50 concurrent coroutines into the exact same bucket
        results = await asyncio.gather(*(slow_async(5.0 + (i % 3) * 0.01) for i in range(50)))
        assert len(results) == 50
        assert calls == 1  # Singleflight coalesced all 50 into 1 execution
        assert slow_async.turbo_info().cache_stats.hits == 49

    asyncio.run(_run())


def test_async_lru_ttl_kwargs_and_leader_cancellation():
    import pytest

    with pytest.raises(ValueError):
        auto_turbo(tolerances=0.1, critical_tolerance_mult=0.0)

    calls = 0

    @auto_turbo(tolerances=(0.1, None), maxsize=2, ttl=0.05, enable_governor=False)
    async def async_fn(x, tag="a"):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return x * 2.0

    async def _run():
        # Arity mismatch must raise instead of silently truncating
        @auto_turbo(tolerances=0.1, enable_governor=False)
        async def two_arg(a, b):
            return a + b

        with pytest.raises(TypeError):
            await two_arg(1.0, 2.0)

        # Leader cancellation must NOT kill coalesced waiter
        t1 = asyncio.create_task(async_fn(1.0, tag="hot"))
        t2 = asyncio.create_task(async_fn(1.02, tag="hot"))
        await asyncio.sleep(0.005)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert await t2 == 2.0

        # LRU eviction preserves hot key
        await async_fn(2.0, tag="cold")  # cache: [hot, cold]
        await async_fn(1.0, tag="hot")   # hit -> [cold, hot]
        await async_fn(3.0, tag="new")   # evicts cold -> [hot, new]
        info = async_fn.turbo_info()
        assert info.cache_stats.evictions == 1

        # TTL expiration
        await asyncio.sleep(0.06)
        calls_before = calls
        await async_fn(1.0, tag="hot")
        assert calls == calls_before + 1
        assert async_fn.turbo_info().cache_stats.expirations >= 1

    asyncio.run(_run())
