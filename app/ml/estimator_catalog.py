"""Discover supported supervised estimators; validate constructors without fitting."""
from __future__ import annotations

import inspect
from functools import lru_cache

from sklearn.base import is_classifier, is_regressor

from .model_zoo import _have, _load_estimator_class


def _public_path(cls):
    module = cls.__module__.split("._", 1)[0]
    return f"{module}.{cls.__name__}"


@lru_cache(maxsize=1)
def custom_estimator_catalog():
    try:
        from sklearn.utils.discovery import all_estimators
    except ImportError:
        from sklearn.utils import all_estimators
    rows = []
    for task, kind in (("classification", "classifier"), ("regression", "regressor")):
        for name, cls in all_estimators(type_filter=kind):
            if not hasattr(cls, "predict"):
                continue
            required = [p.name for p in inspect.signature(cls).parameters.values()
                        if p.default is inspect.Parameter.empty
                        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            path = _public_path(cls)
            rows.append({"name": name, "path": path, "task": task,
                         "library": "scikit-learn", "category": path.split(".")[1],
                         "available": True, "install": None, "required_parameters": required,
                         "requires_estimator_objects": bool(set(required) & {"estimator", "estimators", "base_estimator", "regressor", "classifier"})})
    for library, names in {"xgboost": ["XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor"],
                           "lightgbm": ["LGBMClassifier", "LGBMRegressor"],
                           "catboost": ["CatBoostClassifier", "CatBoostRegressor"]}.items():
        for name in names:
            rows.append({"name": name, "path": f"{library}.{name}",
                         "task": "classification" if "Classifier" in name else "regression",
                         "library": library, "category": "boosting", "available": _have(library),
                         "install": f"pip install {library}", "required_parameters": []})
    return sorted(rows, key=lambda r: (r["library"] != "scikit-learn", r["name"].lower(), r["task"]))


def validate_custom_estimator(path, params, task=None):
    if not isinstance(params, dict):
        raise ValueError("Init params must be a JSON object of parameter names and values.")
    cls = _load_estimator_class(path)
    try:
        declared = {p.name for p in inspect.signature(cls).parameters.values()
                    if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
        try:
            declared.update(cls().get_params(deep=False))
        except TypeError:
            pass  # Required constructor arguments are checked by cls(**params).
        unknown = set(params) - declared
        if unknown:
            raise ValueError(f"Unrecognized constructor parameter(s): {', '.join(sorted(unknown))}")
        estimator = cls(**params)
        if hasattr(estimator, "_validate_params") and hasattr(estimator, "_parameter_constraints"):
            estimator._validate_params()
    except Exception as e:
        raise ValueError(f"Invalid parameters for {cls.__name__}: {e}") from e
    actual = "classification" if is_classifier(estimator) else "regression" if is_regressor(estimator) else None
    if actual is None:
        raise ValueError("Choose a supervised classifier or regressor with fit/predict.")
    if task and task != actual:
        raise ValueError(f"{cls.__name__} is for {actual}; the chosen task is {task}.")
    return {"ok": True, "name": cls.__name__, "path": path, "task": actual,
            "reason": "Constructor and task checked; no data was fitted. CV will evaluate this configuration."}
