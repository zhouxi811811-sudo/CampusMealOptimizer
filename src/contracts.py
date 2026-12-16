"""Shared data contracts for the campus meal-planning project.

This module is owned by member A.  Members B and C build and consume these
types without changing their field names, order, or meaning.

The three public types are deliberately small:

``Problem``
    Cleaned foods DataFrame plus a validated configuration mapping.
``SolveResult``
    The single return type of every solver (greedy / LP / ILP / improved ILP).
``Evaluation``
    The independent evaluation record produced by member C.

Only the standard library and pandas are imported here so that every module in
the project can depend on the contracts without pulling in a solver.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import pandas as pd

MEALS: tuple[str, ...] = ("breakfast", "lunch", "dinner")
NUTRIENTS: tuple[str, ...] = ("energy_kcal", "protein_g", "fat_g", "carb_g")
STATUSES: frozenset[str] = frozenset(
    {"optimal", "feasible", "infeasible", "time_limit", "unbounded", "error"}
)
PLAN_KEYS: frozenset[str] = frozenset({"food_id", "meal", "portions"})

_MEAL_ORDER = {meal: index for index, meal in enumerate(MEALS)}


def is_finite_number(value: Any) -> bool:
    """Return True for real, finite numbers (bools are not numbers here)."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass
class Problem:
    """Solver input: cleaned foods plus the frozen project configuration."""

    foods: pd.DataFrame
    config: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.foods, pd.DataFrame):
            raise TypeError("Problem.foods must be a pandas DataFrame")
        if not isinstance(self.config, dict):
            raise TypeError("Problem.config must be a dict")


@dataclass
class SolveResult:
    """Uniform result returned by every solver.

    ``plan`` is sparse: only menu entries with a positive number of portions
    are listed.  Each row has exactly ``food_id``, ``meal`` and ``portions``.
    ``metadata`` must at least expose ``has_incumbent``, ``raw_status``,
    ``solver``, ``solver_version``, ``best_bound`` and ``mip_gap``; values that
    are unavailable are stored as ``None`` rather than omitted or faked.
    """

    method: str
    status: str
    plan: list[dict[str, Any]] | None
    objective: float | None
    runtime_s: float
    seed: int
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("SolveResult.method must be a non-empty string")
        if self.status not in STATUSES:
            raise ValueError(
                f"SolveResult.status must be one of {sorted(STATUSES)}, got {self.status!r}"
            )
        if self.plan is not None and not isinstance(self.plan, list):
            raise TypeError("SolveResult.plan must be a list of rows or None")
        if self.plan is not None:
            self._validate_plan(self.plan)
        if self.objective is not None and not is_finite_number(self.objective):
            raise ValueError("SolveResult.objective must be finite or None")
        if not is_finite_number(self.runtime_s) or float(self.runtime_s) < 0:
            raise ValueError("SolveResult.runtime_s must be a finite non-negative number")
        if not isinstance(self.seed, numbers.Integral) or isinstance(self.seed, bool):
            raise ValueError("SolveResult.seed must be an integer")
        if not isinstance(self.message, str):
            raise TypeError("SolveResult.message must be a string")
        if not isinstance(self.metadata, dict):
            raise TypeError("SolveResult.metadata must be a dict")

    @staticmethod
    def _validate_plan(plan: list[dict[str, Any]]) -> None:
        seen: set[tuple[str, str]] = set()
        for index, row in enumerate(plan):
            if not isinstance(row, Mapping):
                raise TypeError(f"SolveResult.plan[{index}] must be a mapping")
            keys = set(row.keys())
            if keys != PLAN_KEYS:
                raise ValueError(
                    f"SolveResult.plan[{index}] must contain exactly {sorted(PLAN_KEYS)}, "
                    f"got {sorted(keys)}"
                )
            food_id = row["food_id"]
            if not isinstance(food_id, str) or not food_id.strip():
                raise ValueError(f"SolveResult.plan[{index}].food_id must be a non-empty string")
            meal = row["meal"]
            if meal not in MEALS:
                raise ValueError(f"SolveResult.plan[{index}].meal must be one of {MEALS}")
            portions = row["portions"]
            if not is_finite_number(portions) or float(portions) < 0:
                raise ValueError(
                    f"SolveResult.plan[{index}].portions must be a finite non-negative number"
                )
            key = (food_id, meal)
            if key in seen:
                raise ValueError(f"SolveResult.plan contains duplicate entry {key}")
            seen.add(key)


@dataclass
class Evaluation:
    """Independent evaluation record (member C).

    Metric fields are ``None`` when no candidate menu is available.  Each
    violation is a mapping with ``name``, ``actual``, ``lower``, ``upper`` and
    ``violation`` keys; NaN is never allowed in serialized output.
    """

    valid_input: bool
    base_feasible: bool
    full_feasible: bool
    integer_feasible: bool
    cost_yuan: float | None = None
    nutrients: dict[str, float] | None = None
    preference_penalty: float | None = None
    distinct_foods: int | None = None
    violations: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("valid_input", "base_feasible", "full_feasible", "integer_feasible"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"Evaluation.{name} must be bool")
        if self.nutrients is not None and not isinstance(self.nutrients, dict):
            raise TypeError("Evaluation.nutrients must be a dict or None")
        if not isinstance(self.violations, list):
            raise TypeError("Evaluation.violations must be a list")


def canonical_plan(
    rows: Iterable[Mapping[str, Any]] | None,
    *,
    drop_zero: bool = True,
) -> list[dict[str, Any]] | None:
    """Return a deterministic sparse plan sorted by food_id and meal order.

    Duplicate ``(food_id, meal)`` entries are rejected instead of silently
    merged.  Zero-portion rows are dropped when ``drop_zero`` is true because a
    missing combination already means zero under the contract.
    """
    if rows is None:
        return None
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"plan[{index}] must be a mapping")
        keys = set(row.keys())
        if keys != PLAN_KEYS:
            raise ValueError(
                f"plan[{index}] must contain exactly {sorted(PLAN_KEYS)}, got {sorted(keys)}"
            )
        food_id = row["food_id"]
        if not isinstance(food_id, str) or not food_id.strip():
            raise ValueError(f"plan[{index}].food_id must be a non-empty string")
        meal = row["meal"]
        if meal not in MEALS:
            raise ValueError(f"plan[{index}].meal must be one of {MEALS}")
        portions = row["portions"]
        if not is_finite_number(portions) or float(portions) < 0:
            raise ValueError(
                f"plan[{index}].portions must be a finite non-negative number"
            )
        key = (food_id, meal)
        if key in seen:
            raise ValueError(f"plan contains duplicate entry {key}")
        seen.add(key)
        if drop_zero and float(portions) == 0:
            continue
        normalized.append(
            {"food_id": food_id, "meal": meal, "portions": portions}
        )
    normalized.sort(key=lambda row: (row["food_id"], _MEAL_ORDER[row["meal"]]))
    return normalized


def to_json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and non-finite floats.

    NaN and infinity become ``None`` so results can be serialized with the
    standard library's ``json`` module without ``allow_nan=True``.
    """
    if value is None:
        return None
    if value is pd.NA:
        return None
    if isinstance(value, Mapping):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_safe(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value
