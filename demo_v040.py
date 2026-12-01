import asyncio
import math
import random
import time

from fuzzymemo import auto_turbo


def demo_live_drift_auditing():
    print("=" * 78)
    print("1. LIVE DRIFT AUDITING (SHADOW SAMPLING + AUTO-TIGHTENING)")
    print("=" * 78)

    def steep_pricing_curve(x):
        # Nonlinear curve where loose buckets cause noticeable error
        return (x ** 2.4) * 0.01 + math.sin(x) * 2.5

    fn = auto_turbo(
        tolerances=1.0,          # Intentionally loose starting tolerance
        interpolate=False,
        use_superopt=False,
        min_kernel_us=0.0,
        enable_governor=False,
        drift_sample_rate=5,     # Shadow-audit every 5th call
        max_error=0.25,          # Auto-tighten by 0.5x whenever error > 0.25
    )(steep_pricing_curve)

    rng = random.Random(7)
    for _ in range(120):
        fn(20.0 + rng.uniform(-0.8, 0.8))

    info = fn.turbo_info()
    print(f"  Shadow Samples Audited : {info.drift_samples}")
    print(f"  Max Observed Error     : {info.max_observed_error:.4f}")
    print(f"  Auto-Tighten Triggers  : {info.drift_tightens} (tolerance halved each trigger)")
    print(f"  Final Cache Stats      : hits={info.cache_stats.hits}, misses={info.cache_stats.misses}\n")


async def demo_async_caching():
    print("=" * 78)
    print("2. NATIVE ASYNC / AWAIT CACHING (WEBSOCKET / FASTAPI SIMULATION)")
    print("=" * 78)

    io_calls = 0

    @auto_turbo(tolerances=(0.25, 0.01), maxsize=1024, enable_governor=False)
    async def async_risk_score(price, vol):
        nonlocal io_calls
        io_calls += 1
        await asyncio.sleep(0.002)  # Simulate 2ms async work
        return math.log1p(price) * vol * 100.0

    rng = random.Random(42)
    t0 = time.perf_counter()
    tasks = [
        async_risk_score(100.0 + rng.gauss(0, 0.35), 0.45 + rng.gauss(0, 0.008))
        for _ in range(400)
    ]
    await asyncio.gather(*tasks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    info = async_risk_score.turbo_info()
    print(f"  400 Async Calls Done   : {elapsed_ms:.2f} ms")
    print(f"  Actual Compute Runs    : {io_calls} (saved {400 - io_calls} redundant awaits)")
    print(f"  Async Hit Rate         : {info.cache_stats.hit_rate:.1f}%\n")


def demo_ram_pressure_and_observability():
    print("=" * 78)
    print("3. BACKGROUND CPU/RAM GOVERNOR + PROMETHEUS & JSON TELEMETRY")
    print("=" * 78)

    fake_cpu = [24.0]
    fake_ram = [45.0]

    fn = auto_turbo(
        tolerances=(0.1, 0.1),
        maxsize=256,
        use_superopt=True,
        min_kernel_us=0.0,
        enable_governor=True,
        background_governor=True,
        governor_poll_interval=0.05,
        ram_critical_pct=85.0,
        cpu_provider=lambda: fake_cpu[0],
        ram_provider=lambda: fake_ram[0],
    )(lambda x, y: math.sin(x) + math.cos(y))

    try:
        # Normal RAM (45%)
        time.sleep(0.1)
        for i in range(40):
            fn(1.0 + (i % 5) * 0.02, 2.0 + (i % 4) * 0.02)
        info_norm = fn.turbo_info()
        print(f"  [NORMAL RAM  45%] ram_pressure={info_norm.ram_pressure} | active maxsize={info_norm.cache_stats.maxsize}")

        # Spike host RAM to 91% -> background thread triggers compact tier (256 // 4 = 64)
        fake_ram[0] = 91.0
        time.sleep(0.12)
        for i in range(40):
            fn(1.0 + (i % 5) * 0.02, 2.0 + (i % 4) * 0.02)
        info_high = fn.turbo_info()
        print(f"  [SPIKED RAM  91%] ram_pressure={info_high.ram_pressure} | active maxsize={info_high.cache_stats.maxsize}\n")

        print("--- PROMETHEUS EXPOSITION FORMAT ---")
        print(fn.prometheus_metrics("live_pricing_kernel").strip())

        print("\n--- STRUCTURED JSON TELEMETRY ---")
        print(fn.json_status(event="ram_pressure_check", name="live_pricing_kernel"))
    finally:
        fn.stop_governor()


def main():
    demo_live_drift_auditing()
    asyncio.run(demo_async_caching())
    demo_ram_pressure_and_observability()


if __name__ == "__main__":
    main()
