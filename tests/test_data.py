"""Contract tests for member A's data loader and configuration validation."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.contracts import Problem
from src.data_loader import (
    build_problem,
    load_config,
    load_foods,
    normalize_config,
    validate_data,
)

FIXTURES = Path(__file__).parent / "fixtures"
TINY_CSV = FIXTURES / "tiny_foods.csv"
TINY_JSON = FIXTURES / "tiny_limits.json"


def _frame() -> pd.DataFrame:
    return pd.read_csv(TINY_CSV, dtype=str, keep_default_na=False, na_filter=False)


def _config() -> dict:
    return json.loads(TINY_JSON.read_text(encoding="utf-8"))


def _write_frame(tmp_path: Path, frame: pd.DataFrame) -> Path:
    path = tmp_path / "foods.csv"
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def _write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


def test_build_problem_sorts_and_returns_problem(tmp_path):
    frame = _frame().iloc[[2, 0, 1]].reset_index(drop=True)
    frame.loc[0, "meal_tags"] = "dinner|lunch|breakfast"
    path = _write_frame(tmp_path, frame)

    problem = build_problem(path, TINY_JSON)

    assert isinstance(problem, Problem)
    assert list(problem.foods["food_id"]) == ["T01", "T02", "T03"]
    tags = problem.foods.set_index("food_id")["meal_tags"]
    assert tags["T03"] == "breakfast|lunch|dinner"
    assert len(problem.foods) == 3
    assert problem.config["schema_version"] == "1.0"
    assert problem.config["budget_yuan"] == 6


def test_load_foods_keeps_every_valid_row(tmp_path):
    frame = _frame()
    path = _write_frame(tmp_path, frame)
    loaded = load_foods(path)
    assert len(loaded) == len(frame) == 3
    assert loaded["food_id"].is_unique
    assert loaded["portion_g"].dtype.kind == "f"


def test_missing_column_is_reported(tmp_path):
    path = _write_frame(tmp_path, _frame().drop(columns=["fat_g"]))
    with pytest.raises(ValueError, match="fat_g"):
        load_foods(path)


def test_negative_price_reports_row_and_field(tmp_path):
    frame = _frame()
    frame.loc[0, "price_yuan"] = "-1"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError) as excinfo:
        load_foods(path)
    message = str(excinfo.value)
    assert "row 1" in message
    assert "price_yuan" in message
    assert "> 0" in message


def test_duplicate_food_id_is_rejected(tmp_path):
    frame = _frame()
    frame.loc[1, "food_id"] = "T01"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="duplicate food_id"):
        load_foods(path)


def test_unknown_meal_tag_is_rejected(tmp_path):
    frame = _frame()
    frame.loc[0, "meal_tags"] = "brunch"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="unknown meal tag"):
        load_foods(path)


def test_non_finite_nutrition_is_rejected(tmp_path):
    frame = _frame()
    frame.loc[0, "energy_kcal"] = "inf"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="finite"):
        load_foods(path)


def test_empty_cell_is_rejected(tmp_path):
    frame = _frame()
    frame.loc[1, "name"] = ""
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError) as excinfo:
        load_foods(path)
    assert "name" in str(excinfo.value)
    assert "row 2" in str(excinfo.value)


def test_completely_empty_row_is_rejected_not_dropped(tmp_path):
    frame = _frame()
    empty = pd.DataFrame([{column: "" for column in frame.columns}])
    path = _write_frame(tmp_path, pd.concat([frame, empty], ignore_index=True))
    with pytest.raises(ValueError, match="completely empty"):
        load_foods(path)


def test_source_meta_requires_kind_ref_and_basis(tmp_path):
    frame = _frame()
    frame.loc[0, "source_meta"] = json.dumps({"kind": "simulated", "ref": "x"})
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="basis"):
        load_foods(path)


def test_source_meta_kind_must_be_known(tmp_path):
    frame = _frame()
    frame.loc[0, "source_meta"] = json.dumps(
        {"kind": "measured", "ref": "x", "basis": "y"}
    )
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="reference.*simulated|simulated.*reference"):
        load_foods(path)


def test_max_per_meal_must_be_integer(tmp_path):
    frame = _frame()
    frame.loc[0, "max_per_meal"] = "1.5"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="integer"):
        load_foods(path)


def test_max_per_meal_cannot_exceed_max_per_day(tmp_path):
    frame = _frame()
    frame.loc[0, "max_per_meal"] = "3"
    frame.loc[0, "max_per_day"] = "2"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="must not exceed max_per_day"):
        load_foods(path)


def test_preference_outside_unit_interval_is_rejected(tmp_path):
    frame = _frame()
    frame.loc[0, "preference"] = "1.2"
    path = _write_frame(tmp_path, frame)
    with pytest.raises(ValueError, match="preference"):
        load_foods(path)


def test_validate_data_does_not_mutate_inputs():
    frame = _frame()
    before = frame.copy(deep=True)
    config = _config()
    config_before = json.loads(json.dumps(config))
    assert validate_data(frame, config) is None
    pd.testing.assert_frame_equal(frame, before)
    assert config == config_before


def test_config_requires_all_contract_keys():
    config = _config()
    del config["budget_yuan"]
    with pytest.raises(ValueError, match="budget_yuan"):
        normalize_config(config)


def test_config_lower_must_not_exceed_upper():
    config = _config()
    config["daily"]["energy_kcal"] = [600, 400]
    with pytest.raises(ValueError, match="lower must be <= upper"):
        normalize_config(config)


def test_config_meal_share_must_lie_in_unit_interval():
    config = _config()
    config["meal_energy_share"]["breakfast"] = [0.2, 1.2]
    with pytest.raises(ValueError, match="must lie in"):
        normalize_config(config)


def test_config_meal_portions_must_be_integers():
    config = _config()
    config["meal_portions"]["lunch"] = [1.5, 2]
    with pytest.raises(ValueError, match="integers"):
        normalize_config(config)


def test_config_impossible_share_bounds_are_rejected():
    config = _config()
    for meal in ("breakfast", "lunch", "dinner"):
        config["meal_energy_share"][meal] = [0.5, 0.7]
    with pytest.raises(ValueError, match="lower bounds sum"):
        normalize_config(config)


def test_load_config_requires_schema_version(tmp_path):
    config = _config()
    del config["schema_version"]
    path = _write_config(tmp_path, config)
    with pytest.raises(ValueError, match="schema_version"):
        load_config(path)
    # In-memory fixtures may omit the version; the file may not.
    assert normalize_config(config)["budget_yuan"] == 6


def test_load_config_reports_json_line(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"daily": {', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_config(path)


def test_per_portion_units_are_consistent():
    problem = build_problem(TINY_CSV, TINY_JSON)
    foods = problem.foods
    for _, row in foods.iterrows():
        macro_energy = (
            4.0 * row["protein_g"] + 9.0 * row["fat_g"] + 4.0 * row["carb_g"]
        )
        # Per-portion values must not be raw per-100g values; allow fibre and
        # rounding differences while catching a forgotten portion conversion.
        assert abs(row["energy_kcal"] - macro_energy) <= 0.2 * row["energy_kcal"]

    rice = foods.set_index("food_id").loc["T01"]
    assert rice["portion_g"] == 150
    assert rice["energy_kcal"] == 200  # 133.3 kcal/100g * 1.5
