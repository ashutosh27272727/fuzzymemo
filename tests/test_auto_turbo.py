import math
import random

from fuzzymemo import TurboStats, auto_turbo


def _heavy_loop(x, y):
    acc = x + y
    for _ in range(15):
        acc = math.sin(acc) + math.cos(acc * 0.5)
    return acc


def _tiny_kernel(x, y):
    return x * 2.0 + y


def test_auto_turbo_clustered_accuracy_and_stats():
    fn = auto_turbo(
        tolerances=(0.05, 0.05),
        interpolate=True,
        use_superopt=True,
        min_kernel_us=0.0,
    )(_heavy_loop)

    for i in range(100):
        x = 1.0 + (i % 5) * 0.01
        y = 2.0 + (i % 3) * 0.01
        got = fn(x, y)
        expected = _heavy_loop(x, y)
        assert math.isclose(got, expected, abs_tol=1e-3)

    info = fn.turbo_info()
    assert isinstance(info, TurboStats)
    assert info.mode == "CACHED"
    assert info.cache_lookup_us > 0.0
    assert info.cache_stats.hits > 0


def test_auto_calibration_bypasses_trivial_kernel():
    fn = auto_turbo(
        tolerances=(0.1, 0.1),
        interpolate=True,
        use_superopt=False,
        min_kernel_us=None,
    )(_tiny_kernel)

    for i in range(50):
        assert fn(1.0 + i * 0.01, 2.0) == _tiny_kernel(1.0 + i * 0.01, 2.0)

    info = fn.turbo_info()
    assert info.cache_worthwhile is False
    assert info.mode == "BYPASS"
    assert info.bypass_calls == 50
    assert info.cache_stats.hits == 0


def test_adaptive_router_bypasses_on_random_chaos_and_recovers():
    fn = auto_turbo(
        tolerances=(0.01, 0.01),
        interpolate=False,
        use_superopt=False,
        min_hit_rate=0.40,
        check_interval=50,
        cooldown_calls=100,
        min_kernel_us=0.0,
    )(_heavy_loop)

    rng = random.Random(123)

    for _ in range(80):
        fn(rng.uniform(-1e5, 1e5), rng.uniform(-1e5, 1e5))

    info_chaos = fn.turbo_info()
    assert info_chaos.mode == "BYPASS"
    assert info_chaos.switches >= 1
    assert info_chaos.bypass_calls > 0

    for _ in range(160):
        fn(10.0 + rng.gauss(0, 0.002), 20.0 + rng.gauss(0, 0.002))

    info_recovered = fn.turbo_info()
    assert info_recovered.mode == "CACHED"
    assert info_recovered.switches >= 2


def test_auto_turbo_kwargs_defaults_and_bypass_under_pressure():
    fn = auto_turbo(
        tolerances=(0.1, 0.1),
        maxsize=8,
        interpolate=True,
        use_superopt=False,
        min_kernel_us=None,
        enable_governor=True,
        critical_cpu_pct=85.0,
        ram_critical_pct=85.0,
        governor_poll_interval=0.0,
        cpu_provider=lambda: 95.0,
        ram_provider=lambda: 95.0,
    )(lambda x, y=1.0: x * 2.0 + y)

    # Trivial kernel is marked cache_worthwhile=False and stays bypassed even under CRITICAL + RAM pressure
    for i in range(10):
        assert fn(x=1.0 + i * 0.01) == (1.0 + i * 0.01) * 2.0 + 1.0

    info = fn.turbo_info()
    assert info.cache_worthwhile is False
    assert info.mode == "BYPASS"
    assert info.bypass_calls == 10
    assert info.cache_stats.hits == 0
    assert info.cache_stats.maxsize <= 8


def test_ram_pressure_clears_all_non_compact_tiers():
    fake_cpu = [75.0]  # ELEVATED
    fake_ram = [20.0]

    fn = auto_turbo(
        tolerances=0.5,
        maxsize=32,
        use_superopt=False,
        min_kernel_us=0.0,
        enable_governor=True,
        elevated_cpu_pct=70.0,
        critical_cpu_pct=85.0,
        recovery_cpu_pct=60.0,
        ram_critical_pct=85.0,
        governor_poll_interval=0.0,
        cpu_provider=lambda: fake_cpu[0],
        ram_provider=lambda: fake_ram[0],
    )(lambda x: math.sin(x))

    # Populate elevated tier
    for i in range(5):
        fn(float(i))
    assert fn.turbo_info().pressure_state == "ELEVATED"
    assert fn.turbo_info().cache_stats.currsize == 5

    # Trigger RAM pressure -> clears elevated tier and routes to compact ram_safe tier (32 // 4 = 8)
    fake_ram[0] = 95.0
    fn(10.0)
    info = fn.turbo_info()
    assert info.ram_pressure is True
    assert info.cache_stats.maxsize == 8

    # Recover RAM back to normal -> elevated tier was cleared so currsize starts from 0 (not stale 5)
    fake_ram[0] = 20.0
    fn(20.0)
    assert fn.turbo_info().cache_stats.currsize == 1


def test_drift_tightening_and_elevated_switch_preserve_valid_window():
    fake_cpu = [20.0]

    fn = auto_turbo(
        tolerances=1.0,
        interpolate=False,
        use_superopt=False,
        min_kernel_us=0.0,
        min_hit_rate=0.5,
        check_interval=10,
        enable_governor=True,
        elevated_cpu_pct=70.0,
        critical_cpu_pct=90.0,
        recovery_cpu_pct=60.0,
        governor_poll_interval=0.0,
        cpu_provider=lambda: fake_cpu[0],
        drift_sample_rate=2,
        max_error=0.0,  # Unreachable 0 error -> exercises tolerance floor without crashing
    )(lambda x: x * x * x)

    for i in range(60):
        if i == 25:
            fake_cpu[0] = 75.0  # Switch to ELEVATED mid-stream
        fn(10.0 + (i % 3) * 0.01)

    info = fn.turbo_info()
    assert info.drift_tightens >= 1
    assert info.mode == "CACHED"


def test_superopt_validates_non_scalar_returns():
    from fuzzymemo.superopt import _values_close

    assert _values_close((1.0, 2.0), (1.0 + 1e-10, 2.0), rtol=1e-5)
    assert not _values_close((1.0, 2.0), (1.0, 9.0), rtol=1e-5)
    assert _values_close(float("nan"), float("nan"), rtol=1e-5)
    assert not _values_close(True, 1, rtol=1e-5)
