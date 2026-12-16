"""Greedy baseline and repair heuristic (member A).

The heuristic starts from an empty menu and repeatedly adds the portion with
the best normalized nutrient-gap reduction per yuan, breaking ties by the
frozen food_id order.  Energy-share feasibility may be violated while the menu
is being built, but it is checked before a plan can be returned as feasible.
When constructive additions stall, a limited one-portion swap repair reduces
the total normalized violation.  Hard limits (nutrient upper bounds, budget,
per-meal/per-day caps) can never be bypassed by an addition or a repair move.

A greedy ``feasible`` result means "a feasible menu was found"; it never means
"optimal", and a failure is reported as ``error`` with
``metadata["heuristic_failed"] = True``, never as a proof of infeasibility.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Mapping

import pandas as pd

from .contracts import MEALS, NUTRIENTS, SolveResult, canonical_plan
from .data_loader import normalize_config, normalize_foods

_EPS = 1e-12
_SHARE_WEIGHT = 0.5  # construction only; repair uses the full violation


@dataclass
class _Context:
    foods: pd.DataFrame
    config: dict[str, Any]
    tags: dict[str, set[str]]
    daily: dict[str, tuple[float, float]]
    shares: dict[str, tuple[float, float]]
    meal_portions: dict[str, tuple[int, int]]
    budget: float
    tolerance: float
    max_steps: int
    ids: list[str]
    order: dict[str, int]
    price: dict[str, float]
    energy: dict[str, float]
    nutrient: dict[str, dict[str, float]] = field(default_factory=dict)
    preference: dict[str, float] = field(default_factory=dict)
    max_per_meal: dict[str, int] = field(default_factory=dict)
    max_per_day: dict[str, int] = field(default_factory=dict)


def _prepare(problem: Any) -> _Context:
    if not hasattr(problem, "foods") or not hasattr(problem, "config"):
        raise TypeError("problem must expose .foods (DataFrame) and .config (dict)")
    foods = normalize_foods(problem.foods, source="problem.foods")
    config = normalize_config(problem.config, source="problem.config")
    foods = foods.sort_values("food_id", kind="stable").reset_index(drop=True)

    tags: dict[str, set[str]] = {}
    price: dict[str, float] = {}
    energy: dict[str, float] = {}
    nutrient: dict[str, dict[str, float]] = {}
    preference: dict[str, float] = {}
    max_per_meal: dict[str, int] = {}
    max_per_day: dict[str, int] = {}
    ids: list[str] = []
    for _, row in foods.iterrows():
        food_id = str(row["food_id"])
        ids.append(food_id)
        tags[food_id] = set(str(row["meal_tags"]).split("|"))
        price[food_id] = float(row["price_yuan"])
        energy[food_id] = float(row["energy_kcal"])
        nutrient[food_id] = {
            key: float(row[key]) for key in NUTRIENTS
        }
        preference[food_id] = float(row["preference"])
        max_per_meal[food_id] = int(row["max_per_meal"])
        max_per_day[food_id] = int(row["max_per_day"])

    return _Context(
        foods=foods,
        config=config,
        tags=tags,
        daily={
            key: (float(value[0]), float(value[1]))
            for key, value in config["daily"].items()
        },
        shares={
            meal: (float(config["meal_energy_share"][meal][0]),
                   float(config["meal_energy_share"][meal][1]))
            for meal in MEALS
        },
        meal_portions={
            meal: (int(config["meal_portions"][meal][0]),
                   int(config["meal_portions"][meal][1]))
            for meal in MEALS
        },
        budget=float(config["budget_yuan"]),
        tolerance=float(config.get("tolerance", 1e-6)),
        max_steps=int(config.get("greedy_max_steps", 500)),
        ids=ids,
        order={food_id: index for index, food_id in enumerate(ids)},
        price=price,
        energy=energy,
        nutrient=nutrient,
        preference=preference,
        max_per_meal=max_per_meal,
        max_per_day=max_per_day,
    )


def _empty_counts() -> dict[tuple[str, str], int]:
    return {}


def _copy_counts(counts: Mapping[tuple[str, str], int]) -> dict[tuple[str, str], int]:
    return {key: int(value) for key, value in counts.items() if int(value) > 0}


def _counts_from_plan(plan: Any, ctx: _Context) -> dict[tuple[str, str], int]:
    if plan is None:
        return {}
    rows = canonical_plan(plan)
    counts: dict[tuple[str, str], int] = {}
    for row in rows or []:
        food_id = str(row["food_id"])
        meal = str(row["meal"])
        portions = row["portions"]
        numeric = float(portions)
        if abs(numeric - round(numeric)) > 1e-9:
            raise ValueError(
                f"greedy/repair plans require integer portions, got {portions!r} "
                f"for {food_id}/{meal}"
            )
        if food_id not in ctx.tags:
            raise ValueError(f"plan references unknown food_id {food_id!r}")
        if meal not in ctx.tags[food_id]:
            raise ValueError(f"food {food_id!r} cannot be served at {meal!r}")
        counts[(food_id, meal)] = int(round(numeric))
    return counts


def _plan_from_counts(
    counts: Mapping[tuple[str, str], int], ctx: _Context
) -> list[dict[str, Any]] | None:
    rows: list[dict[str, Any]] = []
    order = {food_id: index for index, food_id in enumerate(ctx.ids)}
    for (food_id, meal), portions in sorted(
        counts.items(), key=lambda item: (order[item[0][0]], MEALS.index(item[0][1]))
    ):
        if int(portions) > 0:
            rows.append({"food_id": food_id, "meal": meal, "portions": int(portions)})
    return rows or None


def _totals(ctx: _Context, counts: Mapping[tuple[str, str], int]) -> dict[str, Any]:
    meal_counts = {meal: 0 for meal in MEALS}
    meal_energy = {meal: 0.0 for meal in MEALS}
    nutrients = {key: 0.0 for key in NUTRIENTS}
    food_day = {food_id: 0 for food_id in ctx.ids}
    cost = 0.0
    distinct = set()
    for (food_id, meal), portions in counts.items():
        amount = int(portions)
        if amount <= 0:
            continue
        distinct.add(food_id)
        meal_counts[meal] += amount
        meal_energy[meal] += amount * ctx.energy[food_id]
        food_day[food_id] += amount
        cost += amount * ctx.price[food_id]
        for key in NUTRIENTS:
            nutrients[key] += amount * ctx.nutrient[food_id][key]
    return {
        "meal_counts": meal_counts,
        "meal_energy": meal_energy,
        "nutrients": nutrients,
        "food_day": food_day,
        "cost": cost,
        "distinct_foods": len(distinct),
        "total_energy": nutrients["energy_kcal"],
    }


def _violations(
    ctx: _Context, counts: Mapping[tuple[str, str], int]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    totals = _totals(ctx, counts)
    tol = ctx.tolerance
    violations: list[dict[str, Any]] = []

    def add(name: str, actual: float, lower: float | None, upper: float | None) -> None:
        if lower is not None and actual < lower - tol:
            violations.append(
                {"name": name, "actual": float(actual), "lower": float(lower),
                 "upper": None if upper is None else float(upper),
                 "violation": float(lower - actual)}
            )
        elif upper is not None and actual > upper + tol:
            violations.append(
                {"name": name, "actual": float(actual),
                 "lower": None if lower is None else float(lower),
                 "upper": float(upper), "violation": float(actual - upper)}
            )

    for key, (lower, upper) in ctx.daily.items():
        add(f"daily.{key}", totals["nutrients"][key], lower, upper)
    for meal, (lower, upper) in ctx.meal_portions.items():
        add(f"meal_portions.{meal}", float(totals["meal_counts"][meal]), lower, upper)
    total_energy = totals["total_energy"]
    for meal, (lower, upper) in ctx.shares.items():
        if total_energy > _EPS:
            share = totals["meal_energy"][meal] / total_energy
            add(f"meal_energy_share.{meal}", share, lower, upper)
        elif lower > 0:
            add(f"meal_energy_share.{meal}", 0.0, lower, upper)
    add("budget_yuan", totals["cost"], None, ctx.budget)
    for food_id in ctx.ids:
        add(
            f"food.{food_id}.max_per_day",
            float(totals["food_day"][food_id]),
            None,
            float(ctx.max_per_day[food_id]),
        )
        for meal in MEALS:
            amount = int(counts.get((food_id, meal), 0))
            add(
                f"food.{food_id}.max_per_meal.{meal}",
                float(amount),
                None,
                float(ctx.max_per_meal[food_id]),
            )
    totals["preference_penalty"] = (
        sum(
            (1.0 - ctx.preference[food_id]) * int(portions)
            for (food_id, _), portions in counts.items()
        )
        / max(sum(ctx.meal_portions[meal][1] for meal in MEALS), 1)
    )
    return violations, totals


def _normalized_violation(ctx: _Context, counts: Mapping[tuple[str, str], int]) -> float:
    totals = _totals(ctx, counts)
    total = 0.0

    def lower_gap(actual: float, lower: float) -> float:
        if lower <= 0:
            return 0.0
        return max(0.0, lower - actual) / max(abs(lower), 1.0)

    def upper_gap(actual: float, upper: float) -> float:
        if upper <= 0:
            return max(0.0, actual)
        return max(0.0, actual - upper) / max(abs(upper), 1.0)

    for key, (lower, upper) in ctx.daily.items():
        total += lower_gap(totals["nutrients"][key], lower)
        total += upper_gap(totals["nutrients"][key], upper)
    for meal, (lower, upper) in ctx.meal_portions.items():
        total += lower_gap(float(totals["meal_counts"][meal]), float(lower))
        total += upper_gap(float(totals["meal_counts"][meal]), float(upper))
    total_energy = totals["total_energy"]
    for meal, (lower, upper) in ctx.shares.items():
        if total_energy > _EPS:
            share = totals["meal_energy"][meal] / total_energy
            total += lower_gap(share, lower)
            total += upper_gap(share, upper)
        elif lower > 0:
            total += 1.0
    total += upper_gap(totals["cost"], ctx.budget)
    for food_id in ctx.ids:
        max_day = ctx.max_per_day[food_id]
        total += upper_gap(float(totals["food_day"][food_id]), float(max_day))
        for meal in MEALS:
            total += upper_gap(
                float(counts.get((food_id, meal), 0)),
                float(ctx.max_per_meal[food_id]),
            )
    return total


def _construction_deficit(
    ctx: _Context, counts: Mapping[tuple[str, str], int]
) -> float:
    """Nutrient/portion lower gaps plus a weighted energy-share gap."""
    totals = _totals(ctx, counts)
    deficit = 0.0
    for key, (lower, _upper) in ctx.daily.items():
        if lower > 0:
            deficit += max(0.0, lower - totals["nutrients"][key]) / max(lower, 1.0)
    for meal, (lower, _upper) in ctx.meal_portions.items():
        if lower > 0:
            deficit += max(0.0, lower - totals["meal_counts"][meal]) / max(lower, 1.0)
    total_energy = totals["total_energy"]
    for meal, (lower, upper) in ctx.shares.items():
        if total_energy > _EPS:
            share = totals["meal_energy"][meal] / total_energy
            if lower > 0:
                deficit += _SHARE_WEIGHT * max(0.0, lower - share) / lower
            if upper > 0:
                deficit += _SHARE_WEIGHT * max(0.0, share - upper) / upper
        elif lower > 0:
            deficit += _SHARE_WEIGHT
    return deficit


def _can_add(
    ctx: _Context,
    counts: Mapping[tuple[str, str], int],
    food_id: str,
    meal: str,
    portions: int = 1,
) -> bool:
    if meal not in ctx.tags[food_id] or portions <= 0:
        return False
    current = int(counts.get((food_id, meal), 0))
    if current + portions > ctx.max_per_meal[food_id]:
        return False
    totals = _totals(ctx, counts)
    if totals["food_day"][food_id] + portions > ctx.max_per_day[food_id]:
        return False
    if totals["meal_counts"][meal] + portions > ctx.meal_portions[meal][1]:
        return False
    if totals["cost"] + portions * ctx.price[food_id] > ctx.budget + ctx.tolerance:
        return False
    for key, (_lower, upper) in ctx.daily.items():
        if (
            totals["nutrients"][key]
            + portions * ctx.nutrient[food_id][key]
            > upper + ctx.tolerance
        ):
            return False
    return True


def _candidate_value(candidate: Any) -> tuple[str, str, int]:
    if isinstance(candidate, Mapping):
        if "food_id" not in candidate or "meal" not in candidate:
            raise ValueError("candidate must contain 'food_id' and 'meal'")
        food_id = str(candidate["food_id"])
        meal = str(candidate["meal"])
        portions = candidate.get("portions", 1)
    elif isinstance(candidate, (list, tuple)) and len(candidate) in (2, 3):
        food_id, meal = str(candidate[0]), str(candidate[1])
        portions = candidate[2] if len(candidate) == 3 else 1
    else:
        raise ValueError(
            "candidate must be a mapping with food_id/meal/portions or a (food_id, meal[, portions]) tuple"
        )
    if isinstance(portions, bool) or not isinstance(portions, (int, float)):
        raise ValueError("candidate portions must be a positive integer")
    numeric = float(portions)
    if numeric <= 0 or abs(numeric - round(numeric)) > 1e-9:
        raise ValueError("candidate portions must be a positive integer")
    return food_id, meal, int(round(numeric))


def _score_add(
    ctx: _Context,
    counts: Mapping[tuple[str, str], int],
    food_id: str,
    meal: str,
    portions: int = 1,
) -> float:
    if food_id not in ctx.tags:
        raise ValueError(f"candidate references unknown food_id {food_id!r}")
    if meal not in ctx.tags[food_id]:
        return -math.inf
    candidate = _copy_counts(counts)
    for _ in range(portions):
        if not _can_add(ctx, candidate, food_id, meal):
            return -math.inf
        candidate[(food_id, meal)] = candidate.get((food_id, meal), 0) + 1
    before = _construction_deficit(ctx, counts)
    after = _construction_deficit(ctx, candidate)
    delta = before - after
    if delta <= _EPS:
        return 0.0
    score = delta / max(portions * ctx.price[food_id], ctx.tolerance)
    if _totals(ctx, counts)["meal_counts"][meal] == 0:
        score *= 1.5
    return float(score)


def score_candidate(problem: Any, plan: Any, candidate: Any) -> float:
    """Score adding one candidate portion to ``plan``.

    The score is the reduction in normalized nutrient/portion/energy-share
    deficit divided by the added cost, with a bonus for filling an empty meal.
    Hard-infeasible additions return ``-inf``; an addition that does not reduce
    a deficit scores ``0``.
    """
    ctx = _prepare(problem)
    counts = _counts_from_plan(plan, ctx)
    food_id, meal, portions = _candidate_value(candidate)
    return _score_add(ctx, counts, food_id, meal, portions)


def _ordered_items(counts: Mapping[tuple[str, str], int], ctx: _Context):
    return sorted(
        ((key, int(value)) for key, value in counts.items() if int(value) > 0),
        key=lambda item: (ctx.order[item[0][0]], MEALS.index(item[0][1])),
    )


def _decrement(counts: dict[tuple[str, str], int], food_id: str, meal: str) -> None:
    counts[(food_id, meal)] -= 1
    if counts[(food_id, meal)] <= 0:
        del counts[(food_id, meal)]


def _repair_counts(
    ctx: _Context,
    counts: Mapping[tuple[str, str], int],
    max_steps: int,
) -> dict[tuple[str, str], int] | None:
    current = _copy_counts(counts)
    if not current:
        return None
    value = _normalized_violation(ctx, current)
    improved = False
    for _ in range(max(0, int(max_steps))):
        best_counts: dict[tuple[str, str], int] | None = None
        best_value = value

        # Move one existing portion to another food/meal.  This also covers
        # replacing a food inside one meal and moving a portion between meals.
        for (food_a, meal_a), portions in _ordered_items(current, ctx):
            for food_b in ctx.ids:
                for meal_b in MEALS:
                    if (food_b, meal_b) == (food_a, meal_a):
                        continue
                    if meal_b not in ctx.tags[food_b]:
                        continue
                    candidate = dict(current)
                    _decrement(candidate, food_a, meal_a)
                    candidate[(food_b, meal_b)] = candidate.get((food_b, meal_b), 0) + 1
                    totals = _totals(ctx, candidate)
                    if totals["cost"] > ctx.budget + ctx.tolerance:
                        continue
                    if totals["food_day"][food_b] > ctx.max_per_day[food_b]:
                        continue
                    if int(candidate[(food_b, meal_b)]) > ctx.max_per_meal[food_b]:
                        continue
                    if totals["meal_counts"][meal_b] > ctx.meal_portions[meal_b][1]:
                        continue
                    if any(
                        totals["nutrients"][key] > upper + ctx.tolerance
                        for key, (_lower, upper) in ctx.daily.items()
                    ):
                        continue
                    candidate_value = _normalized_violation(ctx, candidate)
                    if candidate_value < best_value - 1e-12:
                        best_value = candidate_value
                        best_counts = candidate

        # Exchange the meal slots of two existing portions.  Nutrients, cost,
        # total portions and per-food daily counts are unchanged, so this can
        # repair meal energy shares without touching any nutrient bound.
        items = _ordered_items(current, ctx)
        for index_a in range(len(items)):
            (food_a, meal_a), _ = items[index_a]
            for index_b in range(index_a + 1, len(items)):
                (food_b, meal_b), _ = items[index_b]
                if meal_a == meal_b:
                    continue
                if meal_b not in ctx.tags[food_a] or meal_a not in ctx.tags[food_b]:
                    continue
                candidate = dict(current)
                _decrement(candidate, food_a, meal_a)
                _decrement(candidate, food_b, meal_b)
                candidate[(food_a, meal_b)] = candidate.get((food_a, meal_b), 0) + 1
                candidate[(food_b, meal_a)] = candidate.get((food_b, meal_a), 0) + 1
                if candidate.get((food_a, meal_b), 0) > ctx.max_per_meal[food_a]:
                    continue
                if candidate.get((food_b, meal_a), 0) > ctx.max_per_meal[food_b]:
                    continue
                candidate_value = _normalized_violation(ctx, candidate)
                if candidate_value < best_value - 1e-12:
                    best_value = candidate_value
                    best_counts = candidate

        if best_counts is None:
            break
        current = best_counts
        value = best_value
        improved = True
        if value <= 1e-12:
            break
    return current if improved else None


def repair_plan(problem: Any, plan: Any, max_steps: int = 500) -> list[dict[str, Any]] | None:
    """Try one-portion substitutions to reduce total normalized violation.

    Returns the improved sparse plan when at least one strict improvement was
    accepted, otherwise ``None``.  Nutrient upper bounds, budget, per-meal and
    per-day caps are never relaxed.
    """
    ctx = _prepare(problem)
    counts = _counts_from_plan(plan, ctx)
    if not counts:
        return None
    repaired = _repair_counts(ctx, counts, max_steps)
    if repaired is None:
        return None
    return _plan_from_counts(repaired, ctx)


def _error_result(
    ctx: _Context | None, seed: int, started: float, exc: Exception
) -> SolveResult:
    return SolveResult(
        method="greedy",
        status="error",
        plan=None,
        objective=None,
        runtime_s=max(0.0, perf_counter() - started),
        seed=int(seed),
        message=f"{type(exc).__name__}: {exc}",
        metadata={
            "has_incumbent": False,
            "raw_status": None,
            "solver": "greedy",
            "solver_version": "1.0",
            "best_bound": None,
            "mip_gap": None,
            "heuristic_failed": True,
            "stop_reason": "invalid_problem",
            "max_steps": None if ctx is None else ctx.max_steps,
            "violations": [],
        },
    )


def solve_greedy(problem: Any, *, seed: int = 0) -> SolveResult:
    """Construct a feasible menu greedily, then polish with one-portion swaps."""
    started = perf_counter()
    ctx: _Context | None = None
    try:
        ctx = _prepare(problem)
        counts = _empty_counts()
        stop_reason = "unknown"
        steps = 0
        for steps in range(ctx.max_steps):
            violations, _totals_now = _violations(ctx, counts)
            if not violations:
                stop_reason = "feasible"
                break
            best: tuple[str, str] | None = None
            best_score = 0.0
            for food_id in ctx.ids:
                for meal in MEALS:
                    if not _can_add(ctx, counts, food_id, meal):
                        continue
                    score = _score_add(ctx, counts, food_id, meal, 1)
                    if score > best_score + 1e-12:
                        best_score = score
                        best = (food_id, meal)
            if best is None:
                stop_reason = "no_improving_candidate"
                break
            counts[best] = counts.get(best, 0) + 1
        else:
            stop_reason = "max_steps"

        if counts:
            violations, _ = _violations(ctx, counts)
            if violations:
                repaired = _repair_counts(ctx, counts, ctx.max_steps)
                if repaired is not None:
                    counts = repaired
                    stop_reason = "repair"

        violations, totals = _violations(ctx, counts)
        feasible = not violations
        diversity_min = int(ctx.config.get("diversity_min", 0))
        diversity_met = int(totals["distinct_foods"]) >= diversity_min
        plan = _plan_from_counts(counts, ctx)
        status = "feasible" if feasible else "error"
        if feasible:
            message = (
                "greedy heuristic found a feasible menu; this is not an optimality proof"
            )
        else:
            message = (
                f"greedy heuristic did not find a feasible menu ({stop_reason}); "
                "this is not a proof of infeasibility"
            )
        metadata = {
            "has_incumbent": bool(feasible),
            "raw_status": "heuristic_feasible" if feasible else "heuristic_failed",
            "solver": "greedy",
            "solver_version": "1.0",
            "best_bound": None,
            "mip_gap": None,
            "heuristic_failed": not feasible,
            "stop_reason": stop_reason,
            "steps": steps + 1,
            "max_steps": ctx.max_steps,
            "base_feasible": feasible,
            "full_feasible": bool(feasible and diversity_met),
            "diversity_min": diversity_min,
            "diversity_met": diversity_met,
            "violation_total": float(_normalized_violation(ctx, counts)),
            "violations": violations,
            "cost_yuan": float(totals["cost"]),
            "distinct_foods": int(totals["distinct_foods"]),
            "preference_penalty": float(totals["preference_penalty"]),
            "self_check": "internal mock evaluation v0 (A); C's evaluate is authoritative",
        }
        return SolveResult(
            method="greedy",
            status=status,
            plan=plan if plan is not None else None,
            objective=float(totals["cost"]) if plan is not None else None,
            runtime_s=max(0.0, perf_counter() - started),
            seed=int(seed),
            message=message,
            metadata=metadata,
        )
    except Exception as exc:  # Solver failures are visible, never faked as success.
        return _error_result(ctx, seed, started, exc)
