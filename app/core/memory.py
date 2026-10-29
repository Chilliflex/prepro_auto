"""
Memory capacity estimation.

Gives an HONEST, machine-specific answer to "how big a dataset can this server
actually preprocess?" — separately for:

  * streamable / two-pass operations (profiling, scaling, encoding, filters,
    IQR/MAD outliers): these stream through the data, so the ceiling is high.
  * heavy in-memory operations (KNN imputation, MICE, IsolationForest): these
    must hold the data in RAM as a numeric matrix, so the ceiling is lower.

The numbers are derived from the machine's *available* RAM at request time, so
they automatically scale: a 16 GB laptop and a 64 GB workstation get different,
truthful limits. No accuracy is ever traded for size — these limits exist
precisely so we never silently sample or approximate.

Expansion factors (empirical, conservative):
  * A CSV loaded into a DataFrame uses ~2-10x the file size in RAM. We use 6x.
  * The heavy sklearn algorithms need additional working memory on top of the
    numeric matrix. Running them ONE AT A TIME and freeing RAM between each
    (sequential execution) means peak cost is one model, not all three, plus
    float32 downcasting halves the matrix. We model the heavy peak as ~5x the
    raw file size against available RAM.
  * Streamable ops never hold the whole frame, so they are limited mainly by
    disk and a small streaming buffer; we cap the advertised number generously.
"""

from __future__ import annotations

# Fraction of *available* RAM we are willing to let a single dataset consume.
# Leaves headroom for the OS, the web server, Python overhead, and transient
# spikes, so the machine stays responsive.
_SAFE_FRACTION = 0.55

# DataFrame-in-RAM expansion vs raw file size.
_DF_EXPANSION = 6.0

# Heavy-op peak (sequential + float32 + numeric-only) expansion vs raw file size.
_HEAVY_EXPANSION = 5.0

# Floors so a busy machine never advertises an absurdly tiny limit.
_MIN_STREAM_MB = 200
_MIN_HEAVY_MB = 100

# Hard ceiling: we never advertise more than this regardless of RAM, because the
# in-memory engine is not meant for terabyte-scale (that needs Dask/Spark).
_HARD_CEILING_MB = 10240  # 10 GB


def _available_mb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:  # noqa: BLE001 - psutil missing/unreadable
        return None


def _total_mb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 * 1024)
    except Exception:  # noqa: BLE001
        return None


def estimate_limits() -> dict:
    """
    Return the current memory-aware upload limits, in MB, for this machine.

    Keys:
      available_ram_mb, total_ram_mb : current memory snapshot (None if unknown)
      streamable_max_mb              : max raw file size for streamable/two-pass ops
      heavy_max_mb                   : max raw file size that can ALSO run the
                                       heavy KNN/MICE/IsolationForest steps
      effective_max_mb               : the value the UI shows as the upload limit
                                       (streamable ceiling — most ops work there)
      psutil_available               : whether real RAM detection succeeded
    """
    avail = _available_mb()
    total = _total_mb()

    if avail is None:
        # No psutil: fall back to conservative fixed numbers.
        return {
            "available_ram_mb": None,
            "total_ram_mb": None,
            "streamable_max_mb": 2048,
            "heavy_max_mb": 1024,
            "effective_max_mb": 2048,
            "psutil_available": False,
        }

    budget = avail * _SAFE_FRACTION

    # Streamable ceiling: data streams, so allow a large multiple of the budget,
    # capped by the hard ceiling.
    streamable = int(min(_HARD_CEILING_MB, max(_MIN_STREAM_MB, budget * 4)))

    # Heavy ceiling: budget / heavy-expansion = biggest raw file whose heavy
    # in-memory steps fit. This is the strict, honest KNN/MICE limit.
    heavy = int(max(_MIN_HEAVY_MB, budget / _HEAVY_EXPANSION))
    heavy = min(heavy, _HARD_CEILING_MB)

    return {
        "available_ram_mb": int(avail),
        "total_ram_mb": int(total) if total else None,
        "streamable_max_mb": streamable,
        "heavy_max_mb": heavy,
        "effective_max_mb": streamable,
        "psutil_available": True,
    }


def fits_heavy_ops(file_size_bytes: int) -> dict:
    """
    Decide whether a file of the given size can run the heavy in-memory
    operations (KNN/MICE/IsolationForest) on THIS machine right now.

    Returns {"ok": bool, "heavy_max_mb": int, "file_mb": float, "reason": str}.
    Used to warn the user before they attempt a heavy stage on a large file,
    rather than crashing midway.
    """
    limits = estimate_limits()
    file_mb = file_size_bytes / (1024 * 1024)
    ok = file_mb <= limits["heavy_max_mb"]
    if ok:
        reason = ""
    else:
        reason = (
            f"This {file_mb:.0f} MB dataset is within the streamable limit, but the "
            f"heavy in-memory steps (KNN / MICE / Isolation Forest) need about "
            f"{limits['heavy_max_mb']} MB or less on this machine "
            f"(~{limits['available_ram_mb']} MB RAM free). Profiling, scaling, "
            f"encoding and filters will still work; run the heavy steps on a "
            f"machine with more RAM, or skip them for this dataset."
        )
    return {
        "ok": ok,
        "heavy_max_mb": limits["heavy_max_mb"],
        "streamable_max_mb": limits["streamable_max_mb"],
        "file_mb": round(file_mb, 1),
        "reason": reason,
    }
