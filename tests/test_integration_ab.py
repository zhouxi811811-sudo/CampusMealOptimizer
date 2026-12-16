"""A/B integration smoke test.

A's branch does not contain B's solver modules, so this module is skipped
there.  After ``feature/b-solvers`` is merged, the same test verifies that all
four solvers accept A's ``Problem`` and return A's shared ``SolveResult``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.baseline import solve_greedy
from src.contracts import SolveResult
from src.data_loader import build_problem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = PROJECT_ROOT / "data" / "food_data.csv"
REAL_JSON = PROJECT_ROOT / "data" / "nutrition_limits.json"

pytest.importorskip("src.solvers")
pytest.importorskip("src.improved_solver")
pytest.importorskip("pulp")

from src.improved_solver import solve_improved  # noqa: E402
from src.solvers import solve_ilp, solve_lp  # noqa: E402


def _assert_contract_result(result, expected_method: str) -> None:
    assert isinstance(result, SolveResult)
    assert result.method == expected_method
    assert result.status in {
        "optimal", "feasible", "infeasible", "time_limit", "unbounded", "error"
    }
    assert result.runtime_s >= 0
    assert isinstance(result.metadata, dict)
    for key in (
        "has_incumbent", "raw_status", "solver", "solver_version",
        "best_bound", "mip_gap",
    ):
        assert key in result.metadata
    if result.plan is not None:
        assert all(
            set(row) == {"food_id", "meal", "portions"} for row in result.plan
        )
        keys = [(row["food_id"], row["meal"]) for row in result.plan]
        assert len(keys) == len(set(keys))


def test_four_solvers_share_the_same_problem_and_result_contract():
    problem = build_problem(REAL_CSV, REAL_JSON)

    greedy = solve_greedy(problem)
    lp = solve_lp(problem)
    ilp = solve_ilp(problem)
    improved = solve_improved(problem)

    _assert_contract_result(greedy, "greedy")
    _assert_contract_result(lp, "lp")
    _assert_contract_result(ilp, "ilp")
    _assert_contract_result(improved, "improved_ilp")

    assert greedy.status == "feasible"
    assert lp.status == "optimal"
    assert ilp.status == "optimal"
    assert improved.status == "optimal"
    assert ilp.metadata["has_incumbent"] is True
    assert improved.metadata["has_incumbent"] is True
    assert lp.objective is not None and ilp.objective is not None
    assert lp.objective <= ilp.objective + 1e-6
    assert lp.objective <= greedy.objective + 1e-6
