import asyncio
import json
import math
import random
import time

from fuzzymemo import auto_turbo


# --- WORKLOAD 1: HEAVY 80-STEP BINOMIAL OPTION PRICER (LIVE BTC STREAM) ---
def binomial_80(spot, strike, t_expiry, vol):
    steps = 80
    rate = 0.05
    dt = t_expiry / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp(rate * dt) - d) / (u - d)
    disc = math.exp(-rate * dt)
    prices = [max(0.0, spot * (u ** (steps - i)) * (d ** i) - strike) for i in range(steps + 1)]
    for step in range(steps - 1, -1, -1):
        for i in range(step + 1):
            prices[i] = disc * (p * prices[i] + (1.0 - p) * prices[i + 1])
    return prices[0]


# --- WORKLOAD 2: ROBOTICS ITERATIVE INVERSE KINEMATICS (3D SENSOR JITTER) ---
def continuum_ik(x, y, z):
    theta = math.atan2(y, x)
    r = math.sqrt(x * x + y * y) + 1e-6
    curv = r / (z * z + r * r + 1.0)
    for _ in range(180):
        err = math.sin(curv * z) * r - math.cos(curv * theta) * 0.25
        curv = curv - 0.002 * err + 0.0001 * math.sqrt(abs(curv) + 1.0)
    return curv * 57.2957795


# --- WORKLOAD 3: GEO-DELIVERY SURGE & DISTANCE PRICER (CLUSTERED ZONES) ---
def geo_surge_price(lat, lon, demand_idx):
    hub_lat, hub_lon = 28.4744, 77.1167
    dlat = (lat - hub_lat) * 0.0174533
    dlon = (lon - hub_lon) * 0.0174533
    a = math.sin(dlat * 0.5) ** 2 + math.cos(hub_lat * 0.0174533) * math.cos(lat * 0.0174533) * (math.sin(dlon * 0.5) ** 2)
    dist_km = 12742.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    cost = 25.0 + dist_km * 8.5
    for _ in range(180):
        cost += math.sin(cost * 0.01 + demand_idx) * 0.05 + math.log1p(abs(demand_idx)) * 0.02
    return cost


# --- WORKLOAD 4: TRIVIAL MATH (AUTO-CALIBRATION SHOULD BYPASS) ---
def tiny_formula(x, y):
    return x * 1.18 + y * 0.05


def bench_workload(name, raw_fn, turbo_fn, inputs):
    turbo_fn(*inputs[0])
    turbo_fn.cache_clear()

    t0 = time.perf_counter()
    res_raw = [raw_fn(*args) for args in inputs]
    t_raw = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_turbo = [turbo_fn(*args) for args in inputs]
    t_turbo = time.perf_counter() - t0

    avg_err = sum(abs(a - b) for a, b in zip(res_raw, res_turbo)) / len(inputs)
    info = turbo_fn.turbo_info()

    print(f"[{name}]")
    print(f"  Blind: {t_raw:.4f}s | @auto_turbo: {t_turbo:.4f}s | Speedup: {t_raw / max(1e-9, t_turbo):5.1f}x | Avg Err: {avg_err:.6f}")
    print(
        f"  Auto-Cal: kernel={info.kernel_us:.2f}us vs cache={info.cache_lookup_us:.2f}us "
        f"-> cache_worthwhile={info.cache_worthwhile} | backend={info.winner_backend} | mode={info.mode}"
    )
    print(f"  Stats: hits={info.cache_stats.hits}, misses={info.cache_stats.misses}, bypasses={info.bypass_calls}\n")


async def run_live_btc(duration_sec=12):
    try:
        import websockets
    except ImportError:
        print("[1. LIVE BTC/USDT STREAM] Skipped (install websockets to enable).\n")
        return

    turbo_bin = auto_turbo(tolerances=(10.0, None, 0.001, 0.005), maxsize=2048, interpolate=True)(binomial_80)
    url = "wss://stream.binance.com:9443/stream?streams=btcusdt@aggTrade"
    print(f"[1. LIVE BTC/USDT STREAM] Connecting for {duration_sec}s...")

    ticks, t_raw, t_turbo, errs = 0, 0.0, 0.0, []
    strike = None
    start = time.perf_counter()

    try:
        async with websockets.connect(url, open_timeout=6) as ws:
            while (time.perf_counter() - start) < duration_sec:
                msg = json.loads(await ws.recv())
                spot = float(msg["data"]["p"])
                if strike is None:
                    strike = round(spot / 500.0) * 500.0
                    turbo_bin(spot, strike, 0.082, 0.55)
                    turbo_bin.cache_clear()
                    continue

                t_exp = 0.082 - (time.perf_counter() - start) / (365.0 * 86400.0)
                t0 = time.perf_counter()
                r1 = binomial_80(spot, strike, t_exp, 0.55)
                t_raw += time.perf_counter() - t0

                t0 = time.perf_counter()
                r2 = turbo_bin(spot, strike, t_exp, 0.55)
                t_turbo += time.perf_counter() - t0

                errs.append(abs(r1 - r2))
                ticks += 1

        info = turbo_bin.turbo_info()
        print(f"  Live Ticks: {ticks} | Strike: ${strike:,.0f}")
        print(f"  Blind: {t_raw*1000:.2f}ms | @auto_turbo: {t_turbo*1000:.2f}ms | Speedup: {t_raw/max(1e-9, t_turbo):5.1f}x | Avg Err: ${sum(errs)/max(1, len(errs)):.5f}")
        print(f"  Auto-Cal: kernel={info.kernel_us:.2f}us vs cache={info.cache_lookup_us:.2f}us -> cache_worthwhile={info.cache_worthwhile} | backend={info.winner_backend}\n")
    except Exception as e:
        print(f"  WebSocket skipped ({e})\n")


def main():
    rng = random.Random(42)
    print("=" * 80)
    print("FUZZYMEMO v1.0.0 — FULL LIVE MULTI-WORKLOAD BENCHMARK SUITE")
    print("=" * 80 + "\n")

    asyncio.run(run_live_btc(12))

    ik_inputs = [
        (0.45 + rng.gauss(0, 0.015), 0.30 + rng.gauss(0, 0.015), 0.60 + rng.gauss(0, 0.015))
        for _ in range(20_000)
    ]
    turbo_ik = auto_turbo(tolerances=(0.005, 0.005, 0.005), maxsize=4096, interpolate=True)(continuum_ik)
    bench_workload("2. ROBOTICS 3D INVERSE KINEMATICS (20k frames)", continuum_ik, turbo_ik, ik_inputs)

    geo_inputs = [
        (28.48 + rng.gauss(0, 0.008), 77.12 + rng.gauss(0, 0.008), 1.2 + rng.gauss(0, 0.15))
        for _ in range(20_000)
    ]
    turbo_geo = auto_turbo(tolerances=(0.002, 0.002, 0.05), maxsize=4096, interpolate=True)(geo_surge_price)
    bench_workload("3. GEO-DELIVERY SURGE PRICING API (20k reqs)", geo_surge_price, turbo_geo, geo_inputs)

    tiny_inputs = [(100.0 + rng.gauss(0, 1.0), 50.0 + rng.gauss(0, 1.0)) for _ in range(20_000)]
    turbo_tiny = auto_turbo(tolerances=(0.5, 0.5), maxsize=1024, interpolate=True)(tiny_formula)
    bench_workload("4. TRIVIAL MATH GUARD (20k calls)", tiny_formula, turbo_tiny, tiny_inputs)


if __name__ == "__main__":
    main()
