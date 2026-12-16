"""Independent audit of a sparse menu. No solver imports or status checks."""
from collections import Counter
from math import isfinite

from .contracts import MEALS, NUTRIENTS, Evaluation, Problem, SolveResult, canonical_plan, is_finite_number


def _normalized(problem, plan):
    rows = []
    for row in plan:
        item = dict(row) if isinstance(row, dict) else row
        if isinstance(item, dict):
            x = item.get("portions")
            if is_finite_number(x) and -problem.config["tolerance"] <= x < 0:
                item["portions"] = 0
        rows.append(item)
    return canonical_plan(rows, drop_zero=False)


def validate_plan(problem, plan):
    """Check sparse syntax and references. Physical violations belong to evaluate."""
    if plan is None:
        return ["no_candidate"]
    if not isinstance(plan, list):
        return ["invalid_plan"]
    try:
        rows = _normalized(problem, plan)
    except (TypeError, ValueError, OverflowError) as exc:
        return [f"invalid_plan: {exc}"]
    known = set(problem.foods["food_id"])
    return [f"unknown_food.{r['food_id']}" for r in rows if r["food_id"] not in known]


def evaluate(problem: Problem, result: SolveResult) -> Evaluation:
    """Check the candidate against the supplied (validated) reference config."""
    cfg = problem.config
    tol = cfg["tolerance"]
    violations = []

    def check(name, actual, lower=None, upper=None):
        gap = max(0., lower - actual if lower is not None else 0.,
                  actual - upper if upper is not None else 0.)
        if gap > tol:
            violations.append(dict(name=name, actual=actual, lower=lower,
                                   upper=upper, violation=gap))

    def invalid(reason):
        return Evaluation(False, False, False, False, violations=[
            dict(name=reason, actual=None, lower=None, upper=None, violation=None)])

    errors = validate_plan(problem, result.plan)
    if errors:
        return invalid(errors[0])
    rows = _normalized(problem, result.plan)

    foods = problem.foods.set_index("food_id").to_dict("index")
    totals = dict.fromkeys(NUTRIENTS, 0.)
    portions, energy, counts = Counter(), Counter(), Counter()
    cost = penalty = 0.
    fractions = []
    for row in rows:
        key, meal, x = row["food_id"], row["meal"], float(row["portions"])
        food = foods[key]
        if meal not in food["meal_tags"].split("|"):
            check(f"availability.{key}.{meal}", x, 0, 0)
        check(f"max_per_meal.{key}.{meal}", x, 0, food["max_per_meal"])
        if abs(x - round(x)) > tol:
            fractions.append((f"integer.{key}.{meal}", x, round(x)))
        cost += x * food["price_yuan"]
        penalty += x * (1 - food["preference"])
        counts[key] += x
        portions[meal] += x
        energy[meal] += x * food["energy_kcal"]
        for nutrient in totals:
            totals[nutrient] += x * food[nutrient]

    if not all(map(isfinite, [cost, penalty, *totals.values(), *portions.values()])):
        return invalid("numeric_overflow")
    penalty /= sum(cfg["meal_portions"][m][1] for m in MEALS)
    for key, x in counts.items():
        check(f"max_per_day.{key}", x, 0, foods[key]["max_per_day"])
    check("budget_yuan", cost, 0, cfg["budget_yuan"])
    for nutrient, value in totals.items():
        check(f"daily.{nutrient}", value, *cfg["daily"][nutrient])
    for meal in MEALS:
        check(f"meal_portions.{meal}", portions[meal], *cfg["meal_portions"][meal])
        share = energy[meal] / totals["energy_kcal"] if totals["energy_kcal"] else 0.
        check(f"meal_energy_share.{meal}", share, *cfg["meal_energy_share"][meal])

    base = not violations
    distinct = sum(x > tol for x in counts.values())
    check("diversity_min", distinct, cfg["diversity_min"])
    full = not violations
    for name, x, nearest in fractions:
        check(name, x, nearest, nearest)
    return Evaluation(True, base, full, not fractions, cost, totals, penalty,
                      distinct, violations)
