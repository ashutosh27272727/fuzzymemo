from __future__ import annotations

import json
import math
import time
from typing import Any

_STATE_MAP = {"DISABLED": -1, "NORMAL": 0, "ELEVATED": 1, "CRITICAL": 2}


def _prom_float(val: float, fmt: str) -> str:
    f = float(val)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "+Inf" if f > 0.0 else "-Inf"
    return format(f, fmt)


def _json_float(val: float, ndigits: int | None = None) -> float | None:
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


def format_prometheus(name: str, stats: Any) -> str:
    """Formats TurboStats into Prometheus text exposition format."""
    safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    p_code = _STATE_MAP.get(stats.pressure_state, 0)
    cs = stats.cache_stats
    hits_total = getattr(stats, "total_hits", cs.hits)
    misses_total = getattr(stats, "total_misses", cs.misses)
    evictions_total = getattr(stats, "total_evictions", cs.evictions)
    expirations_total = getattr(stats, "total_expirations", cs.expirations)

    lines = [
        "# HELP fuzzymemo_hit_rate Cache hit rate percentage",
        "# TYPE fuzzymemo_hit_rate gauge",
        f'fuzzymemo_hit_rate{{func="{safe}"}} {_prom_float(cs.hit_rate, ".4f")}',
        "# HELP fuzzymemo_cache_hits_total Total cache hits",
        "# TYPE fuzzymemo_cache_hits_total counter",
        f'fuzzymemo_cache_hits_total{{func="{safe}"}} {hits_total}',
        "# HELP fuzzymemo_cache_misses_total Total cache misses",
        "# TYPE fuzzymemo_cache_misses_total counter",
        f'fuzzymemo_cache_misses_total{{func="{safe}"}} {misses_total}',
        "# HELP fuzzymemo_cache_evictions_total Total cache LRU evictions",
        "# TYPE fuzzymemo_cache_evictions_total counter",
        f'fuzzymemo_cache_evictions_total{{func="{safe}"}} {evictions_total}',
        "# HELP fuzzymemo_cache_expirations_total Total cache TTL expirations",
        "# TYPE fuzzymemo_cache_expirations_total counter",
        f'fuzzymemo_cache_expirations_total{{func="{safe}"}} {expirations_total}',
        "# HELP fuzzymemo_cache_currsize Current number of cached entries in active tier",
        "# TYPE fuzzymemo_cache_currsize gauge",
        f'fuzzymemo_cache_currsize{{func="{safe}"}} {cs.currsize}',
        "# HELP fuzzymemo_cache_maxsize Maximum capacity of active cache tier",
        "# TYPE fuzzymemo_cache_maxsize gauge",
        f'fuzzymemo_cache_maxsize{{func="{safe}"}} {cs.maxsize}',
        "# HELP fuzzymemo_bypass_calls_total Total calls routed directly to kernel (bypass)",
        "# TYPE fuzzymemo_bypass_calls_total counter",
        f'fuzzymemo_bypass_calls_total{{func="{safe}"}} {stats.bypass_calls}',
        "# HELP fuzzymemo_cpu_percent Observed host CPU utilization percentage",
        "# TYPE fuzzymemo_cpu_percent gauge",
        f'fuzzymemo_cpu_percent{{func="{safe}"}} {_prom_float(stats.cpu_pct, ".2f")}',
        "# HELP fuzzymemo_ram_percent Observed host RAM utilization percentage",
        "# TYPE fuzzymemo_ram_percent gauge",
        f'fuzzymemo_ram_percent{{func="{safe}"}} {_prom_float(stats.ram_pct, ".2f")}',
        "# HELP fuzzymemo_pressure_state Governor pressure state (-1=DISABLED, 0=NORMAL, 1=ELEVATED, 2=CRITICAL)",
        "# TYPE fuzzymemo_pressure_state gauge",
        f'fuzzymemo_pressure_state{{func="{safe}"}} {p_code}',
        "# HELP fuzzymemo_max_observed_error Maximum observed drift audit error",
        "# TYPE fuzzymemo_max_observed_error gauge",
        f'fuzzymemo_max_observed_error{{func="{safe}"}} {_prom_float(stats.max_observed_error, ".8f")}',
        "# HELP fuzzymemo_drift_tightens_total Total automatic tolerance tightenings",
        "# TYPE fuzzymemo_drift_tightens_total counter",
        f'fuzzymemo_drift_tightens_total{{func="{safe}"}} {stats.drift_tightens}',
    ]
    return "\n".join(lines) + "\n"


def format_json_event(name: str, event: str, stats: Any) -> str:
    """Formats TurboStats into a single-line JSON log event."""
    cs = stats.cache_stats
    payload = {
        "ts": round(time.time(), 3),
        "component": "fuzzymemo",
        "func": name,
        "event": event,
        "mode": stats.mode,
        "pressure_state": stats.pressure_state,
        "cpu_pct": _json_float(stats.cpu_pct, 2),
        "ram_pct": _json_float(stats.ram_pct, 2),
        "ram_pressure": bool(stats.ram_pressure),
        "backend": stats.winner_backend,
        "hit_rate": _json_float(cs.hit_rate, 2),
        "hits": cs.hits,
        "misses": cs.misses,
        "evictions": cs.evictions,
        "expirations": cs.expirations,
        "bypass_calls": stats.bypass_calls,
        "drift_samples": stats.drift_samples,
        "max_observed_error": _json_float(stats.max_observed_error),
        "drift_tightens": stats.drift_tightens,
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)
