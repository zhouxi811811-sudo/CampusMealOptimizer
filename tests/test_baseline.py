"""Tests for member A's greedy baseline and one-portion repair."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.baseline import repair_plan, score_candidate, solve_greedy
from src.contracts import Problem
from src.data_loader import build_problem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINY_CSV = Path(__file__).parent / "fixtures" / "tiny_foods.csv"
TINY_JSON = Path(__file__).parent / "fixtures" / "tiny_limits.json"
REAL_CSV = PROJECT_ROOT / "data" / "food_data.csv"
REAL_JSON = PROJECT_ROOT / "data" / "nutrition_limits.json"


def mock_evaluate(problem: Problem, result) -> dict:
    """Hand-written independent evaluator (A's pre-integration Mock).

    This intentionally does not import any helper from ``src.baseline``; it
    recomputes every metric from the raw foods and config so it can catch a
    solver that reports success without a feasible plan.
    """
    foods = problem.foods.set_index("food_id", drop=False)
    config = problem.config
    tolerance = float(config.get("tolerance", 1e-6))
    rows = result.plan or []
    if result.plan is None:
        return {
            "valid_input": result.status in {"infeasible", "error"},
            "base_feasible": False,
            "full_feasible": False,
            "cost_yuan": None,
            "nutrients": None,
            "distinct_foods": None,
            "violations": ["no plan"],
        }

    meal_tags = {
        str(food_id): set(str(tags).split("|"))
        for food_id, tags in foods["meal_tags"].items()
    }
    nutrients = {key: 0.0 for key in ("energy_kcal", "protein_g", "fat_g", "carb_g")}
    meal_counts = {meal: 0 for meal in ("breakfast", "lunch", "dinner")}
    meal_energy = {meal: 0.0 for meal in ("breakfast", "lunch", "dinner")}
    food_day: dict[str, int] = {str(food_id): 0 for food_id in foods.index}
    cost = 0.0
    seen: set[tuple[str, str]] = set()
    valid_input = True
    violations: list[str] = []

    for row in rows:
        food_id, meal, portions = str(row["food_id"]), str(row["meal"]), float(row["portions"])
        if food_id not in foods.index or meal not in meal_tags[food_id]:
            valid_input = False
            violations.append(f"unknown food/meal {food_id}/{meal}")
            continue
        if (food_id, meal) in seen:
            valid_input = False
            violations.append(f"duplicate {food_id}/{meal}")
            continue
        if abs(portions - round(portions)) > tolerance or portions <= 0:
            valid_input = False
            violations.append(f"non-positive or fractional portions {food_id}/{meal}")
            continue
        seen.add((food_id, meal))
        food = foods.loc[food_id]
        meal_counts[meal] += int(round(portions))
        meal_energy[meal] += portions * float(food["energy_kcal"])
        food_day[food_id] += int(round(portions))
        cost += portions * float(food["price_yuan"])
        for key in nutrients:
            nutrients[key] += portions * float(food[key])

    for key, (lower, upper) in config["daily"].items():
        if nutrients[key] < lower - tolerance or nutrients[key] > upper + tolerance:
            violations.append(f"daily.{key}")
    for meal, (lower, upper) in config["meal_portions"].items():
        if meal_counts[meal] < lower - tolerance or meal_counts[meal] > upper + tolerance:
            violations.append(f"meal_portions.{meal}")
    if cost > float(config["budget_yuan"]) + tolerance:
        violations.append("budget_yuan")
    for food_id, count in food_day.items():
        if count > int(foods.loc[food_id, "max_per_day"]) + tolerance:
            violations.append(f"food.{food_id}.max_per_day")
    for food_id in foods.index:
        for meal in ("breakfast", "lunch", "dinner"):
            amount = sum(
                float(row["portions"])
                for row in rows
                if str(row["food_id"]) == str(food_id) and str(row["meal"]) == meal
            )
            if amount > int(foods.loc[food_id, "max_per_meal"]) + tolerance:
                violations.append(f"food.{food_id}.max_per_meal.{meal}")
    total_energy = nutrients["energy_kcal"]
    for meal, (lower, upper) in config["meal_energy_share"].items():
        share = meal_energy[meal] / total_energy if total_energy > tolerance else 0.0
        if share < lower - tolerance or share > upper + tolerance:
            violations.append(f"meal_energy_share.{meal}")

    # Base constraints include all nutrient/portion/budget/energy-share rules.
    base_violations = list(violations)
    distinct_foods = len({str(row["food_id"]) for row in rows})
    if distinct_foods < int(config.get("diversity_min", 0)):
        violations.append("diversity_min")

    return {
        "valid_input": valid_input,
        "base_feasible": valid_input and not base_violations,
        "full_feasible": valid_input and not violations,
        "cost_yuan": cost if valid_input else None,
        "nutrients": nutrients if valid_input else None,
        "distinct_foods": distinct_foods if valid_input else None,
        "violations": violations,
    }


@pytest.fixture(scope="module")
def tiny_problem() -> Problem:
    return build_problem(TINY_CSV, TINY_JSON)


@pytest.fixture(scope="module")
def real_problem() -> Problem:
    return build_problem(REAL_CSV, REAL_JSON)


def _plan_set(result) -> set[tuple[str, str, int]]:
    assert result.plan is not None
    return {
        (str(row["food_id"]), str(row["meal"]), int(round(row["portions"])))
        for row in result.plan
    }


def test_greedy_matches_hand_calculated_three_food_plan(tiny_problem):
    result = solve_greedy(tiny_problem)

    assert result.status == "feasible"
    assert _plan_set(result) == {
        ("T01", "lunch", 1),
        ("T02", "dinner", 1),
        ("T03", "breakfast", 1),
    }
    # Hand calculation: 1.0 + 3.0 + 2.0 = 6.0 yuan.
    assert result.objective == pytest.approx(6.0)
    evaluation = mock_evaluate(tiny_problem, result)
    assert evaluation["valid_input"]
    assert evaluation["full_feasible"]
    assert evaluation["cost_yuan"] == pytest.approx(6.0)
    # 200 + 150 + 120 kcal; 5+25+8 g protein; 1+4+6 g fat; 40+0+10 g carbs.
    assert evaluation["nutrients"]["energy_kcal"] == pytest.approx(470.0)
    assert evaluation["nutrients"]["protein_g"] == pytest.approx(38.0)
    assert evaluation["nutrients"]["fat_g"] == pytest.approx(11.0)
    assert evaluation["nutrients"]["carb_g"] == pytest.approx(50.0)
    assert evaluation["distinct_foods"] == 3


def test_greedy_is_deterministic_across_seeds(tiny_problem):
    first = solve_greedy(tiny_problem, seed=0)
    second = solve_greedy(tiny_problem, seed=7)

    assert first.status == second.status == "feasible"
    assert first.plan == second.plan
    assert first.objective == second.objective


def test_greedy_plan_is_sparse_canonical_and_integer(tiny_problem):
    result = solve_greedy(tiny_problem)
    assert result.plan is not None
    assert all(set(row) == {"food_id", "meal", "portions"} for row in result.plan)
    assert all(isinstance(row["portions"], int) and row["portions"] > 0 for row in result.plan)
    assert [(row["food_id"], row["meal"]) for row in result.plan] == sorted(
        (row["food_id"], row["meal"]) for row in result.plan
    )
    keys = [(row["food_id"], row["meal"]) for row in result.plan]
    assert len(keys) == len(set(keys))


def test_greedy_respects_real_caps_budget_and_meal_tags(real_problem):
    result = solve_greedy(real_problem)

    assert result.status == "feasible"
    evaluation = mock_evaluate(real_problem, result)
    assert evaluation["valid_input"]
    assert evaluation["full_feasible"]
    assert evaluation["cost_yuan"] <= real_problem.config["budget_yuan"] + 1e-6
    assert result.metadata["has_incumbent"] is True
    assert result.metadata["heuristic_failed"] is False
    assert result.metadata["base_feasible"] is True
    assert result.metadata["diversity_min"] == real_problem.config["diversity_min"]
    assert result.metadata["solver"] == "greedy"

    foods = real_problem.foods.set_index("food_id")
    for row in result.plan or []:
        food = foods.loc[str(row["food_id"])]
        assert str(row["meal"]) in str(food["meal_tags"]).split("|")
        assert int(row["portions"]) <= int(food["max_per_meal"])


def test_greedy_budget_failure_is_error_not_infeasible(tiny_problem):
    config = dict(tiny_problem.config)
    config["budget_yuan"] = 0.1
    problem = Problem(tiny_problem.foods, config)

    result = solve_greedy(problem)

    assert result.status == "error"
    assert result.metadata["heuristic_failed"] is True
    assert "not a proof of infeasibility" in result.message
    assert "infeasible" not in result.status
    assert result.plan is None


def test_greedy_reports_max_steps_without_claiming_infeasibility(tiny_problem):
    config = dict(tiny_problem.config)
    config["greedy_max_steps"] = 1
    problem = Problem(tiny_problem.foods, config)

    result = solve_greedy(problem)

    assert result.status == "error"
    assert result.metadata["stop_reason"] in {"max_steps", "no_improving_candidate", "repair"}
    assert result.metadata["steps"] == 1
    assert result.metadata["heuristic_failed"] is True
    assert "not a proof of infeasibility" in result.message


def test_score_candidate_prefers_empty_meal_and_rejects_infeasible_additions():
    frame = pd.DataFrame(
        [
            {
                "food_id": "S01",
                "name": "测试蛋白",
                "category": "protein",
                "meal_tags": "breakfast|lunch|dinner",
                "portion_g": 100,
                "price_yuan": 1.0,
                "energy_kcal": 150.0,
                "protein_g": 25.0,
                "fat_g": 4.0,
                "carb_g": 0.0,
                "preference": 0.8,
                "max_per_meal": 2,
                "max_per_day": 2,
                "source_meta": '{"kind":"simulated","ref":"pytest","basis":"score test"}',
            }
        ]
    )
    config = {
        "daily": {
            "energy_kcal": [0, 1000],
            "protein_g": [30, 1000],
            "fat_g": [0, 1000],
            "carb_g": [0, 1000],
        },
        "meal_energy_share": {
            "breakfast": [0.0, 1.0],
            "lunch": [0.0, 1.0],
            "dinner": [0.0, 1.0],
        },
        "meal_portions": {
            "breakfast": [0, 2],
            "lunch": [0, 2],
            "dinner": [0, 2],
        },
        "budget_yuan": 10,
        "diversity_min": 0,
        "weights": {"preference": 0.2},
        "cost_scale": 10,
        "time_limit_s": 5,
        "tolerance": 1e-6,
    }
    problem = Problem(frame, config)
    base_plan = [{"food_id": "S01", "meal": "lunch", "portions": 1}]

    breakfast = score_candidate(problem, base_plan, {"food_id": "S01", "meal": "breakfast"})
    lunch = score_candidate(problem, base_plan, {"food_id": "S01", "meal": "lunch"})

    assert breakfast > 0 and lunch > 0
    assert breakfast == pytest.approx(1.5 * lunch)

    config["budget_yuan"] = 0.5
    poor = Problem(frame, config)
    assert score_candidate(poor, [], {"food_id": "S01", "meal": "breakfast"}) == -float("inf")


def test_repair_plan_fixes_energy_share_and_returns_none_if_no_gain(tiny_problem):
    bad_plan = [
        {"food_id": "T01", "meal": "dinner", "portions": 1},
        {"food_id": "T02", "meal": "lunch", "portions": 1},
        {"food_id": "T03", "meal": "breakfast", "portions": 1},
    ]
    bad_fake = type("Result", (), {"plan": bad_plan, "status": "feasible"})()
    assert not mock_evaluate(tiny_problem, bad_fake)["full_feasible"]

    repaired = repair_plan(tiny_problem, bad_plan, max_steps=50)

    assert repaired is not None
    good_fake = type("Result", (), {"plan": repaired, "status": "feasible"})()
    evaluation = mock_evaluate(tiny_problem, good_fake)
    assert evaluation["full_feasible"]
    assert evaluation["cost_yuan"] == pytest.approx(6.0)
    assert repair_plan(tiny_problem, repaired) is None
