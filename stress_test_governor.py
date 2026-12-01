import math
import multiprocessing as mp
import os
import random
import time

import psutil
from fuzzymemo import auto_turbo


def _cpu_burner(stop_event):
    x = 1.0001
    while not stop_event.is_set():
        x = math.sin(x) * math.cos(x) + 1.0001


def heavy_pricing_kernel(spot, strike, t_expiry, vol):
    val = (spot - strike) * 0.01 + vol * math.sqrt(t_expiry)
    for _ in range(250):
        val = math.sin(val) + math.cos(val * 0.5) + math.sqrt(abs(val) + 1.0)
    return val


def run_phase(label, duration_sec, fn, rng):
    start = time.perf_counter()
    calls = 0
    while (time.perf_counter() - start) < duration_sec:
        spot = 100.0 + rng.gauss(0, 1.5)
        t_exp = 0.08 + rng.uniform(-0.002, 0.002)
        vol = 0.45 + rng.gauss(0, 0.01)
        fn(spot, 100.0, t_exp, vol)
        calls += 1

    info = fn.turbo_info()
    print(
        f"[{label}] Calls: {calls:5d} | CPU: {info.cpu_pct:5.1f}% | "
        f"State: {info.pressure_state:<8} | Hit Rate: {info.cache_stats.hit_rate:5.1f}% | "
        f"Misses: {info.cache_stats.misses}"
    )


def main():
    rng = random.Random(42)
    cores = os.cpu_count() or 4
    t_start = time.perf_counter()

    def on_change(old_state, new_state, cpu_pct):
        elapsed = time.perf_counter() - t_start
        print(f"  >>> [{elapsed:5.2f}s] GOVERNOR TRANSITION: {old_state} -> {new_state} (Host CPU: {cpu_pct:.1f}%)")

    turbo_fn = auto_turbo(
        tolerances=(0.25, None, 0.001, 0.005),
        maxsize=4096,
        interpolate=True,
        use_superopt=True,
        min_kernel_us=0.0,            # Keep caching active to observe tier shifts
        enable_governor=True,
        elevated_cpu_pct=70.0,
        critical_cpu_pct=85.0,
        recovery_cpu_pct=60.0,
        critical_tolerance_mult=5.0,  # 5x wider buckets in CRITICAL brownout
        governor_poll_interval=0.5,   # Poll every 500ms for fast live visibility
        on_pressure_change=on_change,
    )(heavy_pricing_kernel)

    # Warm up JIT and prime psutil CPU counter
    print(f"Warming up JIT + Governor on {cores} logical CPUs...")
    turbo_fn(100.0, 100.0, 0.08, 0.45)
    turbo_fn.cache_clear()
    psutil.cpu_percent(interval=None)
    time.sleep(0.5)

    print("=" * 84)
    print("LIVE VM CPU SPIKE & BROWNOUT STRESS TEST (fuzzymemo v1.0.0)")
    print("=" * 84)

    # Phase 1: Normal baseline
    run_phase("1. BASELINE ", 4.0, turbo_fn, rng)

    # Phase 2: Spawn CPU burners across all logical cores
    print(f"\nSpawning {cores} background CPU-burn workers to simulate VM contention...")
    stop_event = mp.Event()
    workers = [mp.Process(target=_cpu_burner, args=(stop_event,)) for _ in range(cores)]
    for w in workers:
        w.start()

    try:
        run_phase("2. CPU SPIKE", 6.0, turbo_fn, rng)
    finally:
        print("\nStopping background CPU-burn workers...")
        stop_event.set()
        for w in workers:
            w.join(timeout=2.0)
            if w.is_alive():
                w.terminate()

    # Brief settle so OS scheduler reflects idle cores, then run recovery phase
    time.sleep(0.6)
    run_phase("3. RECOVERY ", 5.0, turbo_fn, rng)

    info = turbo_fn.turbo_info()
    print("=" * 84)
    print(
        f"COMPLETE | Final State: {info.pressure_state} | "
        f"Total Transitions: {info.pressure_transitions} | Backend: {info.winner_backend}"
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
