"""Preference/diversity ILP improvement and ablation switches.

The objective and binary linking constraints follow the frozen project guide:
    J = C / cost_scale + lambda * P
    P = sum((1 - preference_i) * x_im / T)
    y_i <= sum_m x_im <= max_per_day_i * y_i
    sum_i y_i >= diversity_min (when diversity is enabled)
"""
from __future__ import annotations

from math import isfinite
from time import perf_counter
from typing import Any

from .solvers import (
    MEALS,
    _build_pulp_base,
    _error_result,
    _pulp_module,
    _prepare_problem,
    _solve_pulp_model,
)


def _ablation_flags(config: dict[str, Any], use_preference: bool | None,
                    use_diversity: bool | None) -> tuple[bool, bool]:
    """Read explicit function flags first, then config flags, defaulting on."""
    ablation = config.get("ablation", {})
    if not isinstance(ablation, dict):
        raise ValueError("config.ablation must be a dict when provided")
    preference_flag = use_preference
    diversity_flag = use_diversity
    if preference_flag is None:
        preference_flag = config.get("use_preference", ablation.get("preference", True))
    if diversity_flag is None:
        diversity_flag = config.get("use_diversity", ablation.get("diversity", True))
    if not isinstance(preference_flag, bool) or not isinstance(diversity_flag, bool):
        raise ValueError("use_preference and use_diversity must be bool")
    return preference_flag, diversity_flag


def build_improved(problem: Any, *, use_preference: bool | None = None,
                   use_diversity: bool | None = None):
    """Return ``(model, x, y)`` for the improved integer model.

    ``use_preference`` and ``use_diversity`` implement the 2x2 ablation.
    They may be passed directly or configured with config.use_preference /
    config.use_diversity (also config.ablation.preference/diversity).
    """
    pulp = _pulp_module()
    data = _prepare_problem(problem)
    config = data["config"]
    pref_on, diversity_on = _ablation_flags(config, use_preference, use_diversity)
    weights = config.get("weights", {})
    if not isinstance(weights, dict):
        raise ValueError("config.weights must be a dict")
    preference_weight = float(weights.get("preference", 0.2)) if pref_on else 0.0
    if not isfinite(preference_weight) or preference_weight < 0:
        raise ValueError("weights.preference must be finite and non-negative")
    cost_scale = float(config.get("cost_scale", data["budget"]))
    if not isfinite(cost_scale) or cost_scale <= 0:
        raise ValueError("config.cost_scale must be finite and > 0")

    _, model, x, _ = _build_pulp_base(
        problem, objective_mode="improved", preference_weight=preference_weight,
        cost_scale=cost_scale,
    )
    foods = data["foods"]
    y = {
        i: pulp.LpVariable(f"y_{i}", lowBound=0, upBound=1, cat=pulp.LpBinary)
        for i in range(len(foods))
    }

    # Bidirectional linking: y=1 iff at least one integer portion is selected.
    for i, food in foods.iterrows():
        daily_count = pulp.lpSum(x[(i, meal)] for meal in MEALS)
        model += y[i] <= daily_count, f"food_{food['food_id']}_selected_lower_link"
        model += daily_count <= int(food["max_per_day"]) * y[i], f"food_{food['food_id']}_selected_upper_link"

    diversity_min = config.get("diversity_min", 0)
    try:
        diversity_min_num = int(diversity_min)
    except (TypeError, ValueError) as exc:
        raise ValueError("config.diversity_min must be a non-negative integer") from exc
    if diversity_min_num < 0 or float(diversity_min_num) != float(diversity_min):
        raise ValueError("config.diversity_min must be a non-negative integer")
    if diversity_on:
        model += pulp.lpSum(y.values()) >= diversity_min_num, "minimum_distinct_foods"

    # Keep useful model metadata available to tests/debuggers without changing
    # the public return tuple.
    model._mealopt_improvement = {
        "use_preference": pref_on,
        "use_diversity": diversity_on,
        "preference_weight": preference_weight,
        "cost_scale": cost_scale,
        "diversity_min": diversity_min_num if diversity_on else 0,
    }
    return model, x, y


def solve_improved(problem: Any, *, seed: int = 0,
                   use_preference: bool | None = None,
                   use_diversity: bool | None = None) -> Any:
    """Solve improved ILP; optional flags expose all four ablation cells."""
    started = perf_counter()
    try:
        _prepare_problem(problem)  # fail early with the same Problem contract as the base solvers
        model, x, y = build_improved(problem, use_preference=use_preference,
                                     use_diversity=use_diversity)
        info = getattr(model, "_mealopt_improvement", {})
        extra = {
            "variable_count": len(x) + len(y),
            "constraint_count": len(model.constraints),
            **info,
        }
        return _solve_pulp_model(problem, model, x, method="improved_ilp", seed=seed,
                                 started=started, objective_kind="improved",
                                 extra_metadata=extra)
    except Exception as exc:
        return _error_result("improved_ilp", seed, started, exc)
