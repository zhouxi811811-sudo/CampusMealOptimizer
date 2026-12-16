"""LP and ILP solvers for the campus meal-planning project.

The public contract follows the group's development guide:
Problem(foods: pandas.DataFrame, config: dict) -> SolveResult.
The shared ``src.contracts`` module is owned by member A.  Until that file is
merged, this module uses a small compatible fallback result dataclass so B's
branch can be tested independently.  Once ``src.contracts.SolveResult`` is
available, it is used automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog

MEALS = ("breakfast", "lunch", "dinner")
NUTRIENTS = {
    "energy_kcal": "energy_kcal",
    "protein_g": "protein_g",
    "fat_g": "fat_g",
    "carb_g": "carb_g",
}
REQUIRED_COLUMNS = (
    "food_id", "name", "meal_tags", "portion_g", "price_yuan",
    "energy_kcal", "protein_g", "fat_g", "carb_g", "preference",
    "max_per_meal", "max_per_day",
)


@dataclass
class _FallbackSolveResult:
    method: str
    status: str
    plan: list[dict[str, Any]] | None
    objective: float | None
    runtime_s: float
    seed: int
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _make_result(**kwargs: Any) -> Any:
    """Instantiate A's shared SolveResult when it is available."""
    try:
        from .contracts import SolveResult  # type: ignore
    except ImportError:
        return _FallbackSolveResult(**kwargs)
    return SolveResult(**kwargs)


def _as_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"config[{name!r}] must be a [lower, upper] pair")
    lo, hi = float(value[0]), float(value[1])
    if not (isfinite(lo) and isfinite(hi)) or lo > hi:
        raise ValueError(f"config[{name!r}] must contain finite lower <= upper")
    return lo, hi


def _meal_tags(value: Any) -> set[str]:
    if isinstance(value, str):
        tags = {part.strip() for part in value.split("|") if part.strip()}
    elif isinstance(value, (list, tuple, set)):
        tags = {str(part).strip() for part in value if str(part).strip()}
    else:
        raise ValueError("meal_tags must be a 'breakfast|lunch|dinner' string")
    unknown = tags.difference(MEALS)
    if unknown:
        raise ValueError(f"unknown meal_tags: {sorted(unknown)}")
    if not tags:
        raise ValueError("meal_tags cannot be empty")
    return tags


def _prepare_problem(problem: Any) -> dict[str, Any]:
    """Validate and normalize the frozen Problem/DataFrame/config contract."""
    if not hasattr(problem, "foods") or not hasattr(problem, "config"):
        raise TypeError("problem must expose .foods (DataFrame) and .config (dict)")
    foods = problem.foods
    config = problem.config
    if not isinstance(foods, pd.DataFrame):
        raise TypeError("problem.foods must be a pandas DataFrame")
    if not isinstance(config, dict):
        raise TypeError("problem.config must be a dict")
    missing = [col for col in REQUIRED_COLUMNS if col not in foods.columns]
    if missing:
        raise ValueError(f"foods missing required columns: {missing}")
    if foods.empty:
        raise ValueError("foods cannot be empty")

    foods = foods.copy().sort_values("food_id", kind="stable").reset_index(drop=True)
    if foods["food_id"].isna().any() or foods["food_id"].astype(str).duplicated().any():
        raise ValueError("food_id must be non-empty and unique")
    foods["food_id"] = foods["food_id"].astype(str).str.strip()
    if (foods["food_id"] == "").any():
        raise ValueError("food_id must be non-empty and unique")

    numeric_columns = (
        "portion_g", "price_yuan", "energy_kcal", "protein_g", "fat_g",
        "carb_g", "preference", "max_per_meal", "max_per_day",
    )
    for col in numeric_columns:
        try:
            foods[col] = pd.to_numeric(foods[col], errors="raise")
        except Exception as exc:
            raise ValueError(f"foods[{col}] must be numeric") from exc
        vals = foods[col].to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f"foods[{col}] must contain finite values")
    for col in ("portion_g", "price_yuan"):
        if (foods[col] <= 0).any():
            raise ValueError(f"foods[{col}] must be > 0")
    for col in ("energy_kcal", "protein_g", "fat_g", "carb_g", "max_per_meal", "max_per_day"):
        if (foods[col] < 0).any():
            raise ValueError(f"foods[{col}] must be >= 0")
    if ((foods["preference"] < 0) | (foods["preference"] > 1)).any():
        raise ValueError("preference must be between 0 and 1")
    for col in ("max_per_meal", "max_per_day"):
        rounded = np.rint(foods[col].to_numpy(dtype=float))
        if not np.allclose(foods[col].to_numpy(dtype=float), rounded, atol=1e-9, rtol=0):
            raise ValueError(f"foods[{col}] must contain integers")
        foods[col] = rounded.astype(int)

    tags = [_meal_tags(v) for v in foods["meal_tags"].tolist()]
    if "daily" not in config or not isinstance(config["daily"], dict):
        raise ValueError("config.daily is required")
    daily = {}
    for key in NUTRIENTS:
        if key not in config["daily"]:
            raise ValueError(f"config.daily missing {key!r}")
        daily[key] = _as_pair(config["daily"][key], f"daily.{key}")
    if "meal_energy_share" not in config or "meal_portions" not in config:
        raise ValueError("config.meal_energy_share and config.meal_portions are required")
    meal_energy_share, meal_portions = {}, {}
    for meal in MEALS:
        if meal not in config["meal_energy_share"] or meal not in config["meal_portions"]:
            raise ValueError(f"meal configuration missing {meal!r}")
        meal_energy_share[meal] = _as_pair(config["meal_energy_share"][meal], f"meal_energy_share.{meal}")
        lo, hi = _as_pair(config["meal_portions"][meal], f"meal_portions.{meal}")
        if lo < 0 or hi < 0 or int(lo) != lo or int(hi) != hi:
            raise ValueError(f"meal_portions.{meal} must be non-negative integers")
        meal_portions[meal] = (int(lo), int(hi))
    for meal, (lo, hi) in meal_energy_share.items():
        if lo < 0 or hi > 1:
            raise ValueError(f"meal_energy_share.{meal} must lie in [0, 1]")
    if "budget_yuan" not in config or not isfinite(float(config["budget_yuan"])) or float(config["budget_yuan"]) < 0:
        raise ValueError("config.budget_yuan must be a finite non-negative number")
    tolerance = float(config.get("tolerance", 1e-6))
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("config.tolerance must be finite and > 0")
    time_limit_s = float(config.get("time_limit_s", 30.0))
    if not isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("config.time_limit_s must be finite and > 0")

    return {
        "foods": foods,
        "config": config,
        "tags": tags,
        "daily": daily,
        "meal_energy_share": meal_energy_share,
        "meal_portions": meal_portions,
        "budget": float(config["budget_yuan"]),
        "tolerance": tolerance,
        "time_limit_s": time_limit_s,
    }


def _constraint_rows(data: dict[str, Any], index: dict[tuple[int, str], int], nvars: int):
    foods, rows, rhs, labels = data["foods"], [], [], []

    def add(coefficients: dict[int, float], bound: float, label: str) -> None:
        row = np.zeros(nvars, dtype=float)
        for col, value in coefficients.items():
            row[col] += float(value)
        rows.append(row)
        rhs.append(float(bound))
        labels.append(label)

    # Daily nutrient upper and lower bounds.
    for nutrient, column in NUTRIENTS.items():
        lower, upper = data["daily"][nutrient]
        coeff = {index[(i, meal)]: foods.iloc[i][column] for i in range(len(foods)) for meal in MEALS}
        add(coeff, upper, f"daily_{nutrient}_upper")
        add({j: -v for j, v in coeff.items()}, -lower, f"daily_{nutrient}_lower")

    # Daily budget.
    cost = {index[(i, meal)]: foods.iloc[i]["price_yuan"] for i in range(len(foods)) for meal in MEALS}
    add(cost, data["budget"], "daily_budget")

    # Per-food daily portion caps.
    for i, food in foods.iterrows():
        coeff = {index[(i, meal)]: 1.0 for meal in MEALS}
        add(coeff, float(food["max_per_day"]), f"food_{food['food_id']}_daily_cap")

    # Per-meal total portion bounds.
    for meal in MEALS:
        lower, upper = data["meal_portions"][meal]
        coeff = {index[(i, meal)]: 1.0 for i in range(len(foods))}
        add(coeff, upper, f"{meal}_portions_upper")
        add({j: -v for j, v in coeff.items()}, -lower, f"{meal}_portions_lower")

    # Meal energy-share constraints are linear because total energy is linear.
    energy = {(i, meal): float(foods.iloc[i]["energy_kcal"]) for i in range(len(foods)) for meal in MEALS}
    for meal in MEALS:
        low, high = data["meal_energy_share"][meal]
        low_coeff, high_coeff = {}, {}
        for i in range(len(foods)):
            for other in MEALS:
                col = index[(i, other)]
                e = energy[(i, other)]
                low_coeff[col] = ((low - 1.0) if other == meal else low) * e
                high_coeff[col] = ((1.0 - high) if other == meal else -high) * e
        add(low_coeff, 0.0, f"{meal}_energy_share_lower")
        add(high_coeff, 0.0, f"{meal}_energy_share_upper")

    matrix = np.vstack(rows) if rows else np.zeros((0, nvars), dtype=float)
    return matrix, np.asarray(rhs, dtype=float), labels


def build_lp(problem: Any):
    """Return ``(c, A_ub, b_ub, bounds, index)`` for SciPy ``linprog``.

    Variables are flattened in deterministic food_id order, then
    breakfast/lunch/dinner order. ``index[(i, meal)]`` maps the zero-based
    sorted DataFrame row and meal to the corresponding vector position.
    """
    data = _prepare_problem(problem)
    foods = data["foods"]
    index = {(i, meal): i * len(MEALS) + j for i in range(len(foods)) for j, meal in enumerate(MEALS)}
    nvars = len(index)
    c = np.zeros(nvars, dtype=float)
    bounds = []
    for i, food in foods.iterrows():
        for meal in MEALS:
            col = index[(i, meal)]
            c[col] = float(food["price_yuan"])
            upper = int(food["max_per_meal"]) if meal in data["tags"][i] else 0
            bounds.append((0.0, float(upper)))
    A_ub, b_ub, _ = _constraint_rows(data, index, nvars)
    return c, A_ub, b_ub, bounds, index


def _plan_from_vector(data: dict[str, Any], index: dict[tuple[int, str], int], values: Any, *, integer: bool) -> list[dict[str, Any]] | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(arr).all():
        return None
    tol = data["tolerance"]
    foods = data["foods"]
    plan: list[dict[str, Any]] = []
    for (i, meal), col in sorted(index.items(), key=lambda item: item[1]):
        value = float(arr[col])
        if value < -tol:
            return None
        if integer:
            nearest = round(value)
            if abs(value - nearest) > tol:
                return None
            value = float(nearest)
        if value > tol:
            plan.append({"food_id": str(foods.iloc[i]["food_id"]), "meal": meal,
                         "portions": int(round(value)) if integer else value})
    return plan


def _validate_plan(data: dict[str, Any], plan: list[dict[str, Any]] | None, *, integer: bool) -> tuple[bool, dict[str, float]]:
    """Independent internal feasibility guard; C's evaluate remains authoritative."""
    if plan is None:
        return False, {}
    foods = data["foods"].set_index("food_id", drop=False)
    totals = {k: 0.0 for k in NUTRIENTS}
    meal_portions = {m: 0.0 for m in MEALS}
    meal_energy = {m: 0.0 for m in MEALS}
    food_day = {str(fid): 0.0 for fid in foods.index}
    cost = 0.0
    seen = set()
    tol = data["tolerance"]
    for row in plan:
        fid, meal, portions = str(row["food_id"]), row["meal"], float(row["portions"])
        if fid not in foods.index or meal not in MEALS or (fid, meal) in seen or portions < -tol:
            return False, {}
        seen.add((fid, meal))
        food = foods.loc[fid]
        i = int(data["foods"].index[data["foods"]["food_id"] == fid][0])
        if meal not in data["tags"][i] or portions > float(food["max_per_meal"]) + tol:
            return False, {}
        if integer and abs(portions - round(portions)) > tol:
            return False, {}
        meal_portions[meal] += portions
        food_day[fid] += portions
        cost += portions * float(food["price_yuan"])
        meal_energy[meal] += portions * float(food["energy_kcal"])
        for nutrient, column in NUTRIENTS.items():
            totals[nutrient] += portions * float(food[column])
    for fid, amount in food_day.items():
        if amount > float(foods.loc[fid]["max_per_day"]) + tol:
            return False, {}
    for meal in MEALS:
        lo, hi = data["meal_portions"][meal]
        if meal_portions[meal] < lo - tol or meal_portions[meal] > hi + tol:
            return False, {}
    if cost > data["budget"] + tol:
        return False, {}
    for nutrient, (lo, hi) in data["daily"].items():
        if totals[nutrient] < lo - tol or totals[nutrient] > hi + tol:
            return False, {}
    total_energy = totals["energy_kcal"]
    for meal in MEALS:
        lo, hi = data["meal_energy_share"][meal]
        share_energy = meal_energy[meal]
        if share_energy < lo * total_energy - tol or share_energy > hi * total_energy + tol:
            return False, {}
    stats = {"cost_yuan": cost, **totals, "distinct_foods": float(sum(v > tol for v in food_day.values()))}
    return True, stats


def _error_result(method: str, seed: int, started: float, exc: Exception) -> Any:
    return _make_result(
        method=method, status="error", plan=None, objective=None,
        runtime_s=max(0.0, perf_counter() - started), seed=int(seed),
        message=f"{type(exc).__name__}: {exc}",
        metadata={"has_incumbent": False, "raw_status": None, "solver": None,
                  "solver_version": None, "best_bound": None, "mip_gap": None},
    )


def solve_lp(problem: Any, *, seed: int = 0) -> Any:
    """Solve the continuous relaxation with SciPy HiGHS."""
    started = perf_counter()
    try:
        data = _prepare_problem(problem)
        c, A_ub, b_ub, bounds, index = build_lp(problem)
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs",
                         options={"time_limit": data["time_limit_s"]})
        candidate = _plan_from_vector(data, index, getattr(result, "x", None), integer=False)
        valid, stats = _validate_plan(data, candidate, integer=False)
        raw_status = int(result.status)
        if raw_status == 0 and valid:
            status = "optimal"
            plan = candidate
        elif raw_status == 1:
            status = "time_limit"
            plan = candidate if valid else None
        elif raw_status == 2:
            status, plan = "infeasible", None
        elif raw_status == 3:
            status, plan = "unbounded", None
        else:
            status, plan = "error", None
        if raw_status == 0 and not valid:
            status = "error"
        objective = float(result.fun) if getattr(result, "fun", None) is not None and isfinite(float(result.fun)) else None
        metadata = {
            "has_incumbent": bool(valid), "raw_status": raw_status,
            "solver": "SciPy linprog (HiGHS)", "solver_version": scipy.__version__,
            "best_bound": objective if status == "optimal" else None, "mip_gap": None,
            "constraint_count": int(A_ub.shape[0]), "variable_count": int(len(c)),
            **stats,
        }
        return _make_result(method="lp", status=status, plan=plan,
                            objective=objective if status in ("optimal", "time_limit") else None,
                            runtime_s=max(0.0, perf_counter() - started), seed=int(seed),
                            message=str(getattr(result, "message", "")), metadata=metadata)
    except Exception as exc:  # Solver/dependency/model failures must be visible in SolveResult.
        return _error_result("lp", seed, started, exc)


# The following helpers are shared by standard and improved ILP builders.
def _pulp_module():
    try:
        import pulp
    except ImportError as exc:
        raise RuntimeError("PuLP is required for ILP; install it with `pip install pulp`") from exc
    return pulp


def _build_pulp_base(problem: Any, *, objective_mode: str = "cost", preference_weight: float = 0.0,
                     cost_scale: float = 1.0):
    pulp = _pulp_module()
    data = _prepare_problem(problem)
    foods = data["foods"]
    model = pulp.LpProblem("CampusMealOptimizer", pulp.LpMinimize)
    x: dict[tuple[int, str], Any] = {}
    for i, food in foods.iterrows():
        for meal in MEALS:
            upper = int(food["max_per_meal"]) if meal in data["tags"][i] else 0
            x[(i, meal)] = pulp.LpVariable(
                f"x_{i}_{meal}", lowBound=0, upBound=upper, cat=pulp.LpInteger
            )

    cost_expr = pulp.lpSum(float(foods.iloc[i]["price_yuan"]) * x[(i, meal)]
                           for i in range(len(foods)) for meal in MEALS)
    if objective_mode == "cost":
        model += cost_expr
    elif objective_mode == "improved":
        if cost_scale <= 0 or not isfinite(cost_scale):
            raise ValueError("cost_scale must be finite and > 0")
        total_portion_cap = sum(data["meal_portions"][m][1] for m in MEALS)
        if total_portion_cap <= 0:
            raise ValueError("sum of meal portion upper bounds must be > 0")
        pref_expr = pulp.lpSum(
            ((1.0 - float(foods.iloc[i]["preference"])) / total_portion_cap) * x[(i, meal)]
            for i in range(len(foods)) for meal in MEALS
        )
        model += cost_expr / cost_scale + float(preference_weight) * pref_expr
    else:
        raise ValueError(f"unknown objective_mode: {objective_mode}")

    # Daily nutrient lower/upper bounds.
    for nutrient, column in NUTRIENTS.items():
        lo, hi = data["daily"][nutrient]
        expr = pulp.lpSum(float(foods.iloc[i][column]) * x[(i, meal)]
                          for i in range(len(foods)) for meal in MEALS)
        model += expr <= hi, f"daily_{nutrient}_upper"
        model += expr >= lo, f"daily_{nutrient}_lower"

    # Budget and per-food daily limits.
    model += cost_expr <= data["budget"], "daily_budget"
    for i, food in foods.iterrows():
        model += pulp.lpSum(x[(i, meal)] for meal in MEALS) <= int(food["max_per_day"]), f"food_{food['food_id']}_daily_cap"

    # Each meal must have a valid number of portions.
    for meal in MEALS:
        lo, hi = data["meal_portions"][meal]
        meal_total = pulp.lpSum(x[(i, meal)] for i in range(len(foods)))
        model += meal_total >= lo, f"{meal}_portions_lower"
        model += meal_total <= hi, f"{meal}_portions_upper"

    # Linear meal-energy-share constraints.
    total_energy = pulp.lpSum(float(foods.iloc[i]["energy_kcal"]) * x[(i, meal)]
                              for i in range(len(foods)) for meal in MEALS)
    for meal in MEALS:
        lo, hi = data["meal_energy_share"][meal]
        meal_energy = pulp.lpSum(float(foods.iloc[i]["energy_kcal"]) * x[(i, meal)]
                                 for i in range(len(foods)))
        model += meal_energy >= lo * total_energy, f"{meal}_energy_share_lower"
        model += meal_energy <= hi * total_energy, f"{meal}_energy_share_upper"
    return data, model, x, cost_expr


def build_ilp(problem: Any):
    """Return ``(model, x)`` for the standard integer linear program."""
    _, model, x, _ = _build_pulp_base(problem, objective_mode="cost")
    return model, x


def _cbc_version(solver: Any) -> str | None:
    # PuLP does not expose a stable CBC version API across releases.
    # Record the executable path and leave the version null unless discoverable.
    try:
        import subprocess
        completed = subprocess.run([solver.path, "-version"], capture_output=True, text=True, timeout=3)
        output = (completed.stdout or completed.stderr).strip().splitlines()
        for line in output:
            if "version" in line.lower():
                return line.strip()[:200]
        return output[0][:200] if output else None
    except Exception:
        return None


def _solve_pulp_model(problem: Any, model: Any, x: dict[tuple[int, str], Any], *, method: str,
                      seed: int, started: float, objective_kind: str = "cost",
                      extra_metadata: dict[str, Any] | None = None) -> Any:
    import os
    import re
    import tempfile
    pulp = _pulp_module()
    data = _prepare_problem(problem)
    log_path = None
    log_text = ""
    solver = None
    try:
        with tempfile.TemporaryDirectory(prefix="mealopt_cbc_") as temp_dir:
            log_path = os.path.join(temp_dir, "cbc.log")
            # Do not pass ``threads``: the CBC 2.10.3 binary bundled with PuLP
            # deadlocks on Windows when launched with ``-threads 1``.  Without
            # the flag CBC stays single-threaded, which is what we want anyway.
            solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=data["time_limit_s"], logPath=log_path)
            raw_status = model.solve(solver)
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
                    log_text = handle.read()
    except Exception as exc:
        raise RuntimeError(f"CBC execution failed: {exc}") from exc

    solution_status = getattr(model, "sol_status", None)
    timed_out = bool(re.search(r"stopped on time|time limit|maximum time", log_text, re.I))
    values = [pulp.value(var) for var in x.values()]
    all_values_present = bool(values) and all(v is not None and isfinite(float(v)) for v in values)
    plan = None
    stats: dict[str, float] = {}
    candidate_valid = False
    if all_values_present:
        rows = []
        for (i, meal), variable in x.items():
            value = float(pulp.value(variable))
            nearest = round(value)
            if abs(value - nearest) > data["tolerance"]:
                rows = []
                break
            if nearest > 0:
                rows.append({"food_id": str(data["foods"].iloc[i]["food_id"]),
                             "meal": meal, "portions": int(nearest)})
        if rows or all(abs(float(v)) <= data["tolerance"] for v in values):
            plan = rows
            candidate_valid, stats = _validate_plan(data, plan, integer=True)

    optimal_sol = getattr(pulp, "LpSolutionOptimal", 1)
    feasible_sol = getattr(pulp, "LpSolutionIntegerFeasible", 2)
    status_optimal = raw_status == getattr(pulp, "LpStatusOptimal", 1)
    status_infeasible = raw_status == getattr(pulp, "LpStatusInfeasible", -1)
    status_unbounded = raw_status == getattr(pulp, "LpStatusUnbounded", -2)
    recognized_solution = solution_status in (optimal_sol, feasible_sol)
    has_incumbent = bool(candidate_valid and recognized_solution)

    if status_infeasible:
        status, final_plan = "infeasible", None
    elif status_unbounded:
        status, final_plan = "unbounded", None
    elif timed_out:
        status, final_plan = "time_limit", plan if has_incumbent else None
    elif status_optimal and solution_status == optimal_sol and has_incumbent:
        status, final_plan = "optimal", plan
    elif has_incumbent:
        status, final_plan = "feasible", plan
    else:
        status, final_plan = "error", None

    objective = pulp.value(model.objective)
    objective = float(objective) if objective is not None and isfinite(float(objective)) else None
    if final_plan is None:
        objective = None
    raw_cost = stats.get("cost_yuan")
    preference_penalty = None
    distinct_foods = stats.get("distinct_foods")
    if final_plan is not None and objective_kind == "improved":
        food_by_id = data["foods"].set_index("food_id")
        total_cap = sum(data["meal_portions"][m][1] for m in MEALS)
        if total_cap > 0:
            preference_penalty = sum(
                (1.0 - float(food_by_id.loc[row["food_id"]]["preference"])) * float(row["portions"])
                for row in final_plan
            ) / total_cap
    metadata = {
        "has_incumbent": bool(final_plan is not None), "raw_status": int(raw_status),
        "raw_solution_status": solution_status,
        "solver": "PuLP CBC", "solver_version": _cbc_version(solver) if solver is not None else None,
        "solver_path": getattr(solver, "path", None), "best_bound": None, "mip_gap": None,
        "time_limit_s": data["time_limit_s"], "timed_out_detected_from_log": timed_out,
        "raw_cost_yuan": raw_cost, "preference_penalty": preference_penalty,
        "distinct_foods": distinct_foods,
        "cbc_log_excerpt": "\n".join(log_text.splitlines()[-12:]) if log_text else None,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return _make_result(
        method=method, status=status, plan=final_plan, objective=objective,
        runtime_s=max(0.0, perf_counter() - started), seed=int(seed),
        message=f"PuLP status={pulp.LpStatus.get(raw_status, raw_status)}; solution_status={solution_status}",
        metadata=metadata,
    )


def solve_ilp(problem: Any, *, seed: int = 0) -> Any:
    """Solve the standard integer model with single-thread CBC."""
    started = perf_counter()
    try:
        data, model, x, _ = _build_pulp_base(problem, objective_mode="cost")
        return _solve_pulp_model(problem, model, x, method="ilp", seed=seed,
                                 started=started, objective_kind="cost",
                                 extra_metadata={"variable_count": len(x), "constraint_count": len(model.constraints)})
    except Exception as exc:
        return _error_result("ilp", seed, started, exc)
