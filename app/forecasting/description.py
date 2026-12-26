"""
The dataset description: what the series is and how forecasts are delivered.

Nothing is cleaned, trained or scored until a description exists and a person
has confirmed it. Every plant-specific number (period, shift, delay, bounds,
schedule, delivered blocks) lives here, never as a constant in the engine.

Time conventions
----------------
* Timestamps are the dataset's own wall clock (the Time Index stage parses
  them); the engine never converts zones.
* After `shift` is applied, every value sits on the START of the period it
  describes.
* `arrival_delay`: a run at time T may use the periods whose start is at or
  before T - arrival_delay. (A 15-minute average labelled 09:30 with a delay of
  30 minutes is the last value the 10:00 run may read.)
* A run at T forecasts `horizon_steps` periods starting at T; the periods with
  index in [delivered_from, delivered_to) are the ones delivered and scored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

LABELS = ("start", "end", "snapshot")
MEASURES = ("MAE", "RMSE")

# Fields a person must confirm before any later stage runs.
REQUIRED = ("target_column", "time_column", "period_seconds", "unit_factor",
            "label", "arrival_delay_seconds", "schedule_every_seconds",
            "horizon_steps", "delivered_from", "delivered_to")


def seconds(value) -> float:
    """'15min', '2h', 900, pd.Timedelta -> seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    return float(pd.Timedelta(value).total_seconds())


@dataclass
class Description:
    target_column: str = ""
    time_column: str = ""
    period_seconds: float = 0.0
    # value * unit_factor = the unit the model works in (e.g. MWh per 15 min * 4 = MW)
    units: str = "as given"
    unit_factor: float = 1.0
    label: str = "start"                    # start | end | snapshot
    shift_seconds: float = 0.0              # moves labels onto the period each value describes
    arrival_delay_seconds: float = 0.0
    bound_min: Optional[float] = None       # physical limits in model units; None = no limit
    bound_max: Optional[float] = None
    schedule_every_seconds: float = 0.0     # a forecast is made every N seconds ...
    schedule_offset_seconds: float = 0.0    # ... starting this long after midnight
    horizon_steps: int = 0
    delivered_from: int = 0                 # first delivered period index (0-based)
    delivered_to: int = 0                   # one past the last delivered index
    measure: str = "MAE"
    # Columns of the dataset whose value for a period is known BEFORE it: column ->
    # hours before the period start it is published (None: known any time ahead,
    # e.g. a calendar or holiday flag). Confirmed by a person in the Known-ahead
    # inputs stage; the run table reads them at the forecast period, only if
    # published by the forecast time.
    known_ahead: dict = field(default_factory=dict)
    confirmed: dict = field(default_factory=dict)   # field -> {"by": ..., "at": ...}

    # ── derived ──────────────────────────────────────────────────────────────
    @property
    def period(self) -> pd.Timedelta:
        return pd.Timedelta(seconds=self.period_seconds)

    @property
    def shift(self) -> pd.Timedelta:
        return pd.Timedelta(seconds=self.shift_seconds)

    @property
    def arrival_delay(self) -> pd.Timedelta:
        return pd.Timedelta(seconds=self.arrival_delay_seconds)

    @property
    def horizon(self) -> pd.Timedelta:
        return self.period * int(self.horizon_steps)

    @property
    def delivered(self) -> list[int]:
        return list(range(int(self.delivered_from), int(self.delivered_to)))

    @property
    def steps_per_day(self) -> int:
        return max(1, int(round(86400 / self.period_seconds)))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Description":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    # ── checks ───────────────────────────────────────────────────────────────
    def problems(self) -> list[str]:
        """Everything that makes this description unusable. Empty = valid."""
        p = []
        if not self.target_column:
            p.append("target_column is not set.")
        if not self.time_column:
            p.append("time_column is not set.")
        if not self.period_seconds or self.period_seconds <= 0:
            p.append("period must be longer than zero.")
        if not self.unit_factor or self.unit_factor <= 0:
            p.append("unit_factor must be greater than zero.")
        if self.label not in LABELS:
            p.append(f"label must be one of {LABELS}.")
        if self.arrival_delay_seconds < 0:
            p.append("arrival_delay cannot be negative.")
        if self.bound_min is not None and self.bound_max is not None \
                and self.bound_max <= self.bound_min:
            p.append("bounds: max must be greater than min.")
        if not self.schedule_every_seconds or self.schedule_every_seconds <= 0:
            p.append("schedule: the time between forecasts must be set.")
        elif self.period_seconds and self.schedule_every_seconds % self.period_seconds:
            p.append("schedule: the time between forecasts must be a whole "
                     "number of periods.")
        if self.period_seconds and self.schedule_offset_seconds % self.period_seconds:
            p.append("schedule: the offset must be a whole number of periods.")
        if self.period_seconds and self.shift_seconds % self.period_seconds:
            p.append("shift must be a whole number of periods.")
        if int(self.horizon_steps or 0) < 1:
            p.append("horizon must be at least one period.")
        if not (0 <= int(self.delivered_from) < int(self.delivered_to)
                <= int(self.horizon_steps or 0)):
            p.append("delivered periods must lie inside the horizon "
                     "(0 <= from < to <= horizon_steps).")
        if self.measure not in MEASURES:
            p.append(f"measure must be one of {MEASURES}.")
        return p

    def unconfirmed(self) -> list[str]:
        return [f for f in REQUIRED if f not in (self.confirmed or {})]

    def require_ready(self) -> None:
        """Raise unless the description is valid AND every required field was
        confirmed by a person."""
        missing = self.unconfirmed()
        if missing:
            raise ValueError(
                "The dataset description is not confirmed yet. Review the "
                "Describe stage first; still open: " + ", ".join(missing) + ".")
        bad = self.problems()
        if bad:
            raise ValueError("The dataset description is not valid: " + " ".join(bad))
