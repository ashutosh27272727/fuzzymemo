import math
import random
import time

from fuzzymemo import auto_turbo, fuzzy_cache, superoptimize


def heavy_400_kernel(spot, strike, t_expiry, vol):
    # 400-step transcendental loop (Numba-friendly, ~8-15 us even after JIT)
    val = (spot - strike) * 0.005 + vol * math.sqrt(t_expiry)
    for _ in range(400):
        val = math.sin(val) + math.cos(val * 0.5) + math.sqrt(abs(val) + 1.0)
    return val


def run_benchmark():
    rng = random.Random(42)

    # 30,000 ticks: 10k Clustered -> 10k Chaos -> 10k Recovery
    clustered = [
        (100.0 + rng.gauss(0, 0.8), 100.0, 0.08 + rng.uniform(-0.001, 0.001), 0.45 + rng.gauss(0, 0.005))
        for _ in range(10_000)
    ]
    chaos = [
        (rng.uniform(10.0, 5000.0), 100.0, rng.uniform(0.01, 2.0), rng.uniform(0.05, 1.5))
        for _ in range(10_000)
    ]
    recovery = [
        (100.0 + rng.gauss(0, 0.8), 100.0, 0.08 + rng.uniform(-0.001, 0.001), 0.45 + rng.gauss(0, 0.005))
        for _ in range(10_000)
    ]
    stream = clustered + chaos + recovery

    # 1. Pure JIT baseline (Layer 3 only)
    jit_res = superoptimize(heavy_400_kernel, stream[0], allow_fastmath=True)
    jit_only = jit_res.kernel

    # 2. Fuzzy v4 Alone (Layer 2 only)
    fuzzy_only = fuzzy_cache(tolerances=(0.25, None, 0.001, 0.005), maxsize=4096, interpolate=True)(heavy_400_kernel)

    # 3. @auto_turbo (All 3 Layers: Auto-Router + Fuzzy v4 + JIT)
    turbo = auto_turbo(
        tolerances=(0.25, None, 0.001, 0.005),
        maxsize=4096,
        interpolate=True,
        use_superopt=True,
        min_hit_rate=0.35,
        check_interval=250,
        cooldown_calls=1000,
        min_kernel_us=None,  # Auto-calibrate break-even on this CPU
    )(heavy_400_kernel)

    # Warm up JIT & auto-calibration before timing
    turbo(*stream[0])
    turbo.cache_clear()

    t0 = time.perf_counter()
    res_blind = [heavy_400_kernel(*x) for x in stream]
    t_blind = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_jit = [jit_only(*x) for x in stream]
    t_jit = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_fuzzy = [fuzzy_only(*x) for x in stream]
    t_fuzzy = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_turbo = [turbo(*x) for x in stream]
    t_turbo = time.perf_counter() - t0

    err_turbo = sum(abs(a - b) for a, b in zip(res_blind, res_turbo)) / len(stream)
    info = turbo.turbo_info()

    print("=== 400-STEP HEAVY KERNEL BENCHMARK (30,000 TICKS: CLUSTERED -> CHAOS -> RECOVERY) ===")
    print(f"1. Blind Python      : {t_blind:.4f}s (  1.0x)")
    print(f"2. Pure JIT Only     : {t_jit:.4f}s ({t_blind / t_jit:5.1f}x) | backend={jit_res.winner_name}")
    print(f"3. Fuzzy v4 Alone    : {t_fuzzy:.4f}s ({t_blind / t_fuzzy:5.1f}x) | evictions={fuzzy_only.cache_info().evictions}")
    print(f"4. @auto_turbo (3L)  : {t_turbo:.4f}s ({t_blind / t_turbo:5.1f}x) | Avg Err: {err_turbo:.6f}")
    print("-" * 82)
    print(
        f"Calibration          : kernel={info.kernel_us:.2f} us vs cache_hit={info.cache_lookup_us:.2f} us "
        f"-> cache_worthwhile={info.cache_worthwhile}"
    )
    print(f"Winner Backend       : {info.winner_backend} ({info.jit_speedup:.1f}x JIT)")
    print(f"Router Switches      : {info.switches} | Bypassed Calls: {info.bypass_calls} | Final Mode: {info.mode}")
    print(f"Inner Cache Stats    : {info.cache_stats}")


if __name__ == "__main__":
    run_benchmark()
