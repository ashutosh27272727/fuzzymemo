import math

import pytest
from fuzzymemo import CPUGovernor, auto_turbo


def test_governor_state_machine_and_hysteresis():
    fake_cpu = [25.0]
    events = []

    gov = CPUGovernor(
        elevated_pct=70.0,
        critical_pct=85.0,
        recovery_pct=60.0,
        poll_interval=0.0,
        cpu_provider=lambda: fake_cpu[0],
        on_pressure_change=lambda old, new, pct: events.append((old, new, pct)),
    )

    assert gov.poll() == "NORMAL"

    fake_cpu[0] = 75.0
    assert gov.poll() == "ELEVATED"

    fake_cpu[0] = 90.0
    assert gov.poll() == "CRITICAL"

    fake_cpu[0] = 80.0
    assert gov.poll() == "CRITICAL"

    fake_cpu[0] = 65.0
    assert gov.poll() == "ELEVATED"

    fake_cpu[0] = 55.0
    assert gov.poll() == "NORMAL"

    assert events == [
        ("NORMAL", "ELEVATED", 75.0),
        ("ELEVATED", "CRITICAL", 90.0),
        ("CRITICAL", "ELEVATED", 65.0),
        ("ELEVATED", "NORMAL", 55.0),
    ]
    assert gov.transitions == 4


def test_governor_invalid_thresholds():
    with pytest.raises(ValueError):
        CPUGovernor(elevated_pct=70.0, critical_pct=65.0, recovery_pct=50.0)
    with pytest.raises(ValueError):
        CPUGovernor(ram_critical_pct=150.0)
    with pytest.raises(ValueError):
        CPUGovernor(poll_interval=-1.0)


def test_governor_background_survives_provider_error_and_recovers_shared_state(tmp_path):
    shared_file = tmp_path / "shared_pressure.state"
    fake_cpu = [92.0]
    should_fail = [True]

    def flaky_cpu():
        if should_fail[0]:
            should_fail[0] = False
            raise RuntimeError("transient sensor glitch")
        return fake_cpu[0]

    gov_a = CPUGovernor(
        critical_pct=85.0,
        recovery_pct=60.0,
        poll_interval=0.02,
        cpu_provider=flaky_cpu,
        ram_provider=lambda: 10.0,
        shared_state_path=shared_file,
        background=True,
    )
    try:
        import time
        time.sleep(0.12)
        # Background thread must have survived the initial exception and transitioned to CRITICAL
        assert gov_a.state == "CRITICAL"

        # When gov_a recovers, it must NOT stay pinned in CRITICAL by its own shared state file
        fake_cpu[0] = 20.0
        time.sleep(0.12)
        assert gov_a.state == "NORMAL"
    finally:
        gov_a.stop_background()


def test_auto_turbo_sheds_load_in_critical_brownout():
    fake_cpu = [20.0]
    calls = 0

    def expensive(x):
        nonlocal calls
        calls += 1
        return math.sin(x) + x * 0.5

    fn = auto_turbo(
        tolerances=0.1,
        interpolate=True,
        use_superopt=False,
        min_kernel_us=0.0,
        enable_governor=True,
        elevated_cpu_pct=70.0,
        critical_cpu_pct=85.0,
        recovery_cpu_pct=60.0,
        critical_tolerance_mult=10.0,
        governor_poll_interval=0.0,
        cpu_provider=lambda: fake_cpu[0],
    )(expensive)

    fn(1.0)
    assert fn.turbo_info().pressure_state == "NORMAL"

    fake_cpu[0] = 92.0
    calls_before = calls
    for delta in [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.35, 0.4]:
        fn(10.0 + delta)

    info = fn.turbo_info()
    assert info.pressure_state == "CRITICAL"
    assert (calls - calls_before) == 1
    assert info.cache_stats.hits == 9

    fake_cpu[0] = 40.0
    fn(1.0)
    assert fn.turbo_info().pressure_state == "NORMAL"
