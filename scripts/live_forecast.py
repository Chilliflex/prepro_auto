"""
Shadow forecasts from the command line, with the model a job has kept.

    python scripts/live_forecast.py --job <dataset id>                 # one run, at the newest schedule time
    python scripts/live_forecast.py --job <id> --issue "2026-12-02 10:00"
    python scripts/live_forecast.py --job <id> --readings new.csv      # add readings (columns time, value) first
    python scripts/live_forecast.py --job <id> --every                 # keep running on the job's schedule

Shadow mode: each run is written to this application's storage only (a CSV
per run and a log), never to any other system. `--every` waits for each run
time of the job's schedule plus --margin seconds, then forecasts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402,F401

import pandas as pd  # noqa: E402

from app.db.session import SessionLocal, init_db  # noqa: E402
from app.services import forecast_stage_service as svc  # noqa: E402


def once(job: str, issue=None, readings=None) -> dict:
    db = SessionLocal()
    try:
        if readings:
            r = pd.read_csv(readings)
            print(json.dumps(svc.add_live_readings(job, db, r.to_dict("records"))))
        out = svc.run_live(job, db, issue)
        print(f"{out['issue']}: {out['periods']} periods ({out['delivered']} delivered) -> {out['file']}"
              + (f"; fell back: {', '.join(out['degraded'])}" if out["degraded"] else ""))
        return out
    finally:
        db.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--job", required=True)
    ap.add_argument("--issue")
    ap.add_argument("--readings")
    ap.add_argument("--every", action="store_true", help="keep running at every run time of the schedule")
    ap.add_argument("--margin", type=float, default=60.0, help="seconds after each run time (default 60)")
    a = ap.parse_args(argv)
    init_db()
    if not a.every:
        return once(a.job, a.issue, a.readings)
    db = SessionLocal()
    try:
        state = svc.get_state(svc._job(a.job, db))
        d = svc._description(state)
    finally:
        db.close()
    every = pd.Timedelta(seconds=d.schedule_every_seconds)
    while True:
        now = svc._now_on_dataset_clock(state)
        nxt = svc._schedule_floor(now, d) + every
        time.sleep(max(0.0, (nxt - now).total_seconds() + a.margin))
        try:
            once(a.job, nxt, a.readings)
        except Exception as e:                    # a failed run is reported; the next one still runs
            print(f"{nxt}: failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
