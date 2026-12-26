"""
Put weather you already have into the run cache the forecasting stages read.

Day-old values (one hourly file per model and site, `time` on the dataset's
clock, one column per Open-Meteo variable, e.g. a file built from the
Previous Runs API) are split into the cache's monthly files:

    python scripts/import_weather_cache.py day-old <file.csv[.gz]> --cache-dir DIR
           --model ecmwf --day 1 --utc-offset 5.5

After that, a Weather stage with `cache_dir` = DIR (and `offline` if nothing
should be downloaded) reads these values exactly as if it had downloaded them.
The file is read as it is: check that its values really were issued N x 24 h
before their hour, as Open-Meteo's `_previous_day<N>` values are.
"""

from __future__ import annotations

import argparse
import gzip
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402,F401

import pandas as pd  # noqa: E402

from app.forecasting import drivers as DR  # noqa: E402


def import_day_old(path, cache_dir, model: str, day: int, utc_offset_hours: float) -> dict:
    if model not in DR.CATALOG:
        raise SystemExit(f"Unknown model '{model}'. Known: {list(DR.CATALOG)}.")
    df = pd.read_csv(path, parse_dates=["time"])
    keep = ["time"] + [c for c in df.columns if c in DR.VARIABLE_CATALOG]
    df = df[keep].dropna(how="all", subset=keep[1:]).sort_values("time")
    m = {**DR.CATALOG[model], "source": "previous_day", "day": int(day), "base": model}
    store = DR.RunStore(cache_dir, 0, 0, utc_offset_hours, [], fetch=False)
    month = DR.to_utc(df["time"], utc_offset_hours).dt.to_period("M")
    written = {}
    for per, part in df.groupby(month):
        p = store.month_path(m, per)
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            gz.write(part.to_csv(index=False).encode("utf-8"))
        p.write_bytes(buf.getvalue())
        written[str(per)] = len(part)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    a = sub.add_parser("day-old")
    a.add_argument("file")
    a.add_argument("--cache-dir", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--day", type=int, default=1)
    a.add_argument("--utc-offset", type=float, required=True)
    args = ap.parse_args(argv)
    w = import_day_old(args.file, args.cache_dir, args.model, args.day, args.utc_offset)
    print(f"{sum(w.values()):,} hours in {len(w)} month file(s): {', '.join(w)}")
    return w


if __name__ == "__main__":
    main()
