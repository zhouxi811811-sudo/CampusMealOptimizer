"""Loading and validation for the frozen data contract (member A).

The loader is deliberately strict: every row and every configuration value is
checked, errors name the offending field and row, and nothing is dropped or
silently coerced.  ``build_problem`` is the only function that returns a
``Problem``; it sorts foods by ``food_id`` as required by the shared contract.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from .contracts import MEALS, Problem

REQUIRED_FOOD_COLUMNS: tuple[str, ...] = (
    "food_id",
    "name",
    "category",
    "meal_tags",
    "portion_g",
    "price_yuan",
    "energy_kcal",
    "protein_g",
    "fat_g",
    "carb_g",
    "preference",
    "max_per_meal",
    "max_per_day",
    "source_meta",
)

CATEGORIES: frozenset[str] = frozenset(
    {"staple", "protein", "vegetable", "fruit", "dairy"}
)
_TEXT_COLUMNS = ("food_id", "name", "category", "meal_tags", "source_meta")
_NUMERIC_COLUMNS = (
    "portion_g",
    "price_yuan",
    "energy_kcal",
    "protein_g",
    "fat_g",
    "carb_g",
    "preference",
)
_INTEGER_COLUMNS = ("max_per_meal", "max_per_day")
_CONFIG_PAIRS = (
    ("daily", "energy_kcal"),
    ("daily", "protein_g"),
    ("daily", "fat_g"),
    ("daily", "carb_g"),
    ("meal_energy_share", "breakfast"),
    ("meal_energy_share", "lunch"),
    ("meal_energy_share", "dinner"),
    ("meal_portions", "breakfast"),
    ("meal_portions", "lunch"),
    ("meal_portions", "dinner"),
)


def _row_error(source: str, row: int, field: str, message: str) -> ValueError:
    return ValueError(f"{source}: row {row + 1}, field {field!r}: {message}")


def _schema_version(value: Any) -> str:
    if not isinstance(value, str) or value.strip() != "1.0":
        raise ValueError(
            f"config: schema_version must be the string '1.0', got {value!r}"
        )
    return "1.0"


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        try:
            return pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                encoding="utf-8-sig",
            )
        except UnicodeDecodeError:
            return pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                encoding="gbk",
            )
    except FileNotFoundError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path.name}: CSV file is empty") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"{path.name}: cannot parse CSV: {exc}") from exc


def _normalize_source_meta(value: Any, source: str, row: int) -> str:
    text = str(value).strip()
    if not text:
        raise _row_error(source, row, "source_meta", "must not be empty")
    try:
        payload = json.loads(
            text,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite constant {token}")
            ),
        )
    except (TypeError, ValueError) as exc:
        raise _row_error(
            source, row, "source_meta", f"must be a JSON object ({exc})"
        ) from exc
    if not isinstance(payload, dict):
        raise _row_error(source, row, "source_meta", "must be a JSON object")
    for key in ("kind", "ref", "basis"):
        item = payload.get(key)
        if not isinstance(item, str) or not item.strip():
            raise _row_error(
                source, row, "source_meta", f"JSON key {key!r} must be a non-empty string"
            )
    if payload["kind"] not in {"reference", "simulated"}:
        raise _row_error(
            source,
            row,
            "source_meta",
            "JSON key 'kind' must be 'reference' or 'simulated'",
        )
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize_meal_tags(value: Any, source: str, row: int) -> str:
    text = str(value).strip()
    if not text:
        raise _row_error(source, row, "meal_tags", "must not be empty")
    parts = [part.strip().lower() for part in text.split("|")]
    if any(not part for part in parts):
        raise _row_error(
            source, row, "meal_tags", "contains an empty meal tag"
        )
    unknown = sorted(set(parts) - set(MEALS))
    if unknown:
        raise _row_error(
            source, row, "meal_tags", f"unknown meal tag(s) {unknown}; allowed {MEALS}"
        )
    if len(set(parts)) != len(parts):
        raise _row_error(source, row, "meal_tags", "contains duplicate meal tags")
    return "|".join(meal for meal in MEALS if meal in set(parts))


def _to_number(value: Any, source: str, row: int, field: str) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise _row_error(source, row, field, "must not be empty")
    if isinstance(value, bool):
        raise _row_error(source, row, field, "must be numeric, not bool")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise _row_error(source, row, field, f"must be numeric, got {value!r}") from exc
    if not math.isfinite(numeric):
        raise _row_error(source, row, field, "must be finite (NaN/inf is not allowed)")
    return numeric


def normalize_foods(foods: pd.DataFrame, *, source: str = "foods") -> pd.DataFrame:
    """Validate a raw foods table and return a typed, normalized copy.

    The input is never mutated.  Missing columns, empty cells, non-finite
    numbers and illegal ranges all raise ``ValueError`` with the row and field.
    """
    if not isinstance(foods, pd.DataFrame):
        raise TypeError(f"{source}: foods must be a pandas DataFrame")
    if foods.empty:
        raise ValueError(f"{source}: must contain at least one food row")

    table = foods.copy()
    table.columns = [str(column).strip() for column in table.columns]
    duplicated_columns = [
        column for column in table.columns if list(table.columns).count(column) > 1
    ]
    if duplicated_columns:
        raise ValueError(f"{source}: duplicate column name(s) {sorted(set(duplicated_columns))}")
    missing = [column for column in REQUIRED_FOOD_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"{source}: missing required column(s) {missing}")

    # A row that is completely empty is a data error, not something to drop.
    required = list(REQUIRED_FOOD_COLUMNS)
    for position in range(len(table)):
        record = table.iloc[position]
        if all(str(record[column]).strip() == "" for column in required):
            raise _row_error(source, position, "<row>", "is completely empty")
    table = table.reset_index(drop=True)

    for column in _TEXT_COLUMNS:
        values = []
        for position, value in enumerate(table[column].tolist()):
            text = "" if value is None else str(value).strip()
            if not text:
                raise _row_error(source, position, column, "must not be empty")
            values.append(text)
        table[column] = values

    for column in _NUMERIC_COLUMNS + _INTEGER_COLUMNS:
        values: list[float] = []
        for position, value in enumerate(table[column].tolist()):
            values.append(_to_number(value, source, position, column))
        numeric = pd.Series(values, dtype=float)
        if column in _INTEGER_COLUMNS:
            rounded = numeric.round()
            bad = (numeric - rounded).abs() > 1e-9
            if bool(bad.any()):
                position = int(bad.to_numpy().nonzero()[0][0])
                raise _row_error(
                    source,
                    position,
                    column,
                    f"must be an integer, got {numeric.iloc[position]!r}",
                )
            numeric = rounded.astype(int)
        table[column] = numeric

    for position in range(len(table)):
        row = table.iloc[position]
        if row["portion_g"] <= 0:
            raise _row_error(source, position, "portion_g", "must be > 0")
        if row["price_yuan"] <= 0:
            raise _row_error(source, position, "price_yuan", "must be > 0")
        for column in ("energy_kcal", "protein_g", "fat_g", "carb_g"):
            if row[column] < 0:
                raise _row_error(source, position, column, "must be >= 0")
        if not 0.0 <= row["preference"] <= 1.0:
            raise _row_error(
                source, position, "preference", "must lie in [0, 1]"
            )
        for column in _INTEGER_COLUMNS:
            if row[column] < 0:
                raise _row_error(source, position, column, "must be >= 0")
        if row["max_per_meal"] > row["max_per_day"]:
            raise _row_error(
                source,
                position,
                "max_per_meal",
                "must not exceed max_per_day",
            )
        table.at[position, "category"] = str(row["category"]).lower()
        if table.at[position, "category"] not in CATEGORIES:
            raise _row_error(
                source,
                position,
                "category",
                f"must be one of {sorted(CATEGORIES)}, got {row['category']!r}",
            )
        table.at[position, "meal_tags"] = _normalize_meal_tags(
            row["meal_tags"], source, position
        )
        table.at[position, "source_meta"] = _normalize_source_meta(
            row["source_meta"], source, position
        )

    food_ids = table["food_id"].astype(str)
    duplicated = food_ids[food_ids.duplicated(keep=False)]
    if not duplicated.empty:
        first = int(duplicated.index[0])
        raise _row_error(
            source,
            first,
            "food_id",
            f"duplicate food_id {table.at[first, 'food_id']!r}; IDs must be unique",
        )
    return table


def load_foods(path: str | Path) -> pd.DataFrame:
    """Read ``food_data.csv`` and return a validated, typed DataFrame."""
    csv_path = Path(path)
    raw = _read_csv(csv_path)
    return normalize_foods(raw, source=csv_path.name)


def _as_pair(value: Any, name: str, *, integer: bool = False) -> tuple:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"config: {name} must be a [lower, upper] pair")
    lower_raw, upper_raw = value
    for label, item in (("lower", lower_raw), ("upper", upper_raw)):
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            raise ValueError(f"config: {name} {label} must be numeric, got {item!r}")
        if not math.isfinite(float(item)):
            raise ValueError(f"config: {name} {label} must be finite")
    lower, upper = float(lower_raw), float(upper_raw)
    if lower > upper:
        raise ValueError(f"config: {name} lower must be <= upper, got {value!r}")
    if integer:
        if lower < 0 or upper < 0:
            raise ValueError(f"config: {name} must be non-negative integers")
        if int(lower) != lower or int(upper) != upper:
            raise ValueError(f"config: {name} must contain integers, got {value!r}")
        return int(lower), int(upper)
    return lower, upper


def normalize_config(
    config: Mapping[str, Any], *, source: str = "config", require_schema: bool = False
) -> dict[str, Any]:
    """Validate and copy the project configuration.

    ``require_schema`` is used by ``load_config`` (the JSON file must declare
    ``schema_version``).  Programmatic ``Problem`` objects may omit it, matching
    the agreed contract that the file, not every in-memory test fixture, is the
    versioned artifact.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"{source}: must be a mapping")
    normalized: dict[str, Any] = copy.deepcopy(dict(config))

    if "schema_version" in normalized:
        normalized["schema_version"] = _schema_version(normalized["schema_version"])
    elif require_schema:
        raise ValueError(
            f"{source}: schema_version is required and must be the string '1.0'"
        )

    for section, _ in _CONFIG_PAIRS:
        if section not in normalized or not isinstance(normalized[section], Mapping):
            raise ValueError(f"{source}: {section} must be an object")
    normalized["daily"] = dict(normalized["daily"])
    normalized["meal_energy_share"] = dict(normalized["meal_energy_share"])
    normalized["meal_portions"] = dict(normalized["meal_portions"])

    for nutrient in ("energy_kcal", "protein_g", "fat_g", "carb_g"):
        if nutrient not in normalized["daily"]:
            raise ValueError(f"{source}: daily missing {nutrient!r}")
        lower, upper = _as_pair(normalized["daily"][nutrient], f"daily.{nutrient}")
        if lower < 0:
            raise ValueError(f"{source}: daily.{nutrient} lower must be >= 0")
        normalized["daily"][nutrient] = [lower, upper]
    for meal in MEALS:
        if meal not in normalized["meal_energy_share"]:
            raise ValueError(f"{source}: meal_energy_share missing {meal!r}")
        lower, upper = _as_pair(
            normalized["meal_energy_share"][meal], f"meal_energy_share.{meal}"
        )
        if lower < 0 or upper > 1:
            raise ValueError(
                f"{source}: meal_energy_share.{meal} must lie in [0, 1]"
            )
        normalized["meal_energy_share"][meal] = [lower, upper]
    share_low_sum = sum(
        normalized["meal_energy_share"][meal][0] for meal in MEALS
    )
    share_high_sum = sum(
        normalized["meal_energy_share"][meal][1] for meal in MEALS
    )
    if share_low_sum > 1 + 1e-9:
        raise ValueError(
            f"{source}: meal_energy_share lower bounds sum to {share_low_sum:.6g} > 1"
        )
    if share_high_sum < 1 - 1e-9:
        raise ValueError(
            f"{source}: meal_energy_share upper bounds sum to {share_high_sum:.6g} < 1"
        )

    for meal in MEALS:
        if meal not in normalized["meal_portions"]:
            raise ValueError(f"{source}: meal_portions missing {meal!r}")
        lower, upper = _as_pair(
            normalized["meal_portions"][meal], f"meal_portions.{meal}", integer=True
        )
        normalized["meal_portions"][meal] = [lower, upper]
    if sum(normalized["meal_portions"][meal][1] for meal in MEALS) <= 0:
        raise ValueError(f"{source}: at least one meal must allow portions")

    def _finite(key: str, *, positive: bool = False, non_negative: bool = False) -> float:
        if key not in normalized:
            raise ValueError(f"{source}: {key} is required")
        value = normalized[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{source}: {key} must be numeric, got {value!r}")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{source}: {key} must be finite")
        if positive and numeric <= 0:
            raise ValueError(f"{source}: {key} must be > 0")
        if non_negative and numeric < 0:
            raise ValueError(f"{source}: {key} must be >= 0")
        return numeric

    normalized["budget_yuan"] = _finite("budget_yuan", positive=True)

    if "diversity_min" not in normalized:
        raise ValueError(f"{source}: diversity_min is required")
    diversity = normalized["diversity_min"]
    if isinstance(diversity, bool) or not isinstance(diversity, numbers.Integral):
        raise ValueError(f"{source}: diversity_min must be a non-negative integer")
    if int(diversity) < 0:
        raise ValueError(f"{source}: diversity_min must be >= 0")
    normalized["diversity_min"] = int(diversity)

    if "weights" not in normalized or not isinstance(normalized["weights"], Mapping):
        raise ValueError(f"{source}: weights must be an object")
    normalized["weights"] = dict(normalized["weights"])
    if "preference" not in normalized["weights"]:
        raise ValueError(f"{source}: weights.preference is required")
    preference_weight = normalized["weights"]["preference"]
    if (
        isinstance(preference_weight, bool)
        or not isinstance(preference_weight, numbers.Real)
        or not math.isfinite(float(preference_weight))
        or float(preference_weight) < 0
    ):
        raise ValueError(
            f"{source}: weights.preference must be a finite non-negative number"
        )
    normalized["weights"]["preference"] = float(preference_weight)

    normalized["cost_scale"] = _finite("cost_scale", positive=True)
    normalized["time_limit_s"] = _finite("time_limit_s", positive=True)
    normalized["tolerance"] = _finite("tolerance", positive=True)

    if "greedy_max_steps" in normalized:
        steps = normalized["greedy_max_steps"]
        if (
            isinstance(steps, bool)
            or not isinstance(steps, numbers.Integral)
            or int(steps) <= 0
        ):
            raise ValueError(f"{source}: greedy_max_steps must be a positive integer")
        normalized["greedy_max_steps"] = int(steps)
    if "ablation" in normalized and not isinstance(normalized["ablation"], Mapping):
        raise ValueError(f"{source}: ablation must be an object when provided")
    return normalized


def load_config(path: str | Path) -> dict[str, Any]:
    """Read ``nutrition_limits.json`` and return a validated, normalized copy."""
    json_path = Path(path)
    try:
        with json_path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise ValueError(f"{json_path.name}: invalid JSON at line {exc.lineno}: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{json_path.name}: top-level JSON value must be an object")
    return normalize_config(payload, source=json_path.name, require_schema=True)


def validate_data(foods: pd.DataFrame, config: Mapping[str, Any]) -> None:
    """Validate a foods table and configuration together.

    Raises ``ValueError``/``TypeError`` on the first problem; returns ``None``
    on success.  The inputs are not mutated.
    """
    normalize_foods(foods, source="foods")
    normalize_config(config, source="config")


def build_problem(csv_path: str | Path, json_path: str | Path) -> Problem:
    """Load both data files and return the frozen, sorted ``Problem``."""
    foods = load_foods(csv_path)
    config = load_config(json_path)
    validate_data(foods, config)
    foods = foods.sort_values("food_id", kind="stable").reset_index(drop=True)
    return Problem(foods=foods, config=config)
