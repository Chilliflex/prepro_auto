"""
Domain modules: knowledge the generic core cannot have.

A module turns hourly weather into values per period (`blocks`), fits what must
be fitted on training rows only (`fit`, once per fold), and adds its model
inputs (`features`). Every plant-specific number is a setting in the driver
configuration, never a constant here.

  wind    hub-height wind, direction, a power curve fitted per fold,
          "reading minus weather power" at forecast time
  solar   sun height, clear-sky power and index, cloud layers,
          radiation as plant power; night-value and curtailment flags
  general any series: the chosen weather variables as inputs, no physics
"""

from __future__ import annotations


def get(domain: str):
    if domain == "wind":
        from . import wind
        return wind
    if domain == "solar":
        from . import solar
        return solar
    if domain == "general":
        from . import general
        return general
    raise ValueError(f"Unknown domain '{domain}'. Use 'wind', 'solar' or 'general'.")
