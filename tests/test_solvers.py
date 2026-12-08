"""Exact small-instance tests for B's LP/ILP solvers."""
from dataclasses import dataclass
from itertools import product

import pandas as pd
import pytest

from src.solvers import MEALS, build_lp, solve_lp, solve_ilp
from src.improved_solver import build_improved, solve_improved


@dataclass
class Problem:
    foods: pd.DataFrame
    config: dict


@pytest.fixture
def tiny():
    foods = pd.DataFrame([
        dict(food_id="F01", name="Rice", meal_tags="breakfast|lunch|dinner", portion_g=150, price_yuan=2, energy_kcal=200, protein_g=4, fat_g=1, carb_g=45, preference=.8, max_per_meal=1, max_per_day=2),
        dict(food_id="F02", name="Chicken", meal_tags="breakfast|lunch|dinner", portion_g=100, price_yuan=8, energy_kcal=250, protein_g=30, fat_g=8, carb_g=0, preference=.9, max_per_meal=1, max_per_day=2),
        dict(food_id="F03", name="Vegetable", meal_tags="lunch|dinner", portion_g=100, price_yuan=3, energy_kcal=80, protein_g=3, fat_g=2, carb_g=12, preference=.7, max_per_meal=1, max_per_day=2),
        dict(food_id="F04", name="Milk", meal_tags="breakfast|lunch|dinner", portion_g=200, price_yuan=4, energy_kcal=150, protein_g=8, fat_g=8, carb_g=12, preference=.5, max_per_meal=1, max_per_day=2),
    ])
    config = dict(
        daily=dict(energy_kcal=[900,1400], protein_g=[60,120], fat_g=[15,45], carb_g=[100,220]),
        meal_energy_share=dict(breakfast=[.2,.4], lunch=[.3,.5], dinner=[.25,.45]),
        meal_portions=dict(breakfast=[1,2], lunch=[1,2], dinner=[1,2]),
        budget_yuan=40, diversity_min=3, weights=dict(preference=.2),
        cost_scale=40, time_limit_s=30, tolerance=1e-6,
    )
    return Problem(foods, config)


def exhaustive_cost(p):
    f = p.foods.sort_values("food_id").reset_index(drop=True)
    ranges, keys = [], []
    for i, food in f.iterrows():
        for meal in MEALS:
            keys.append((i, meal))
            ranges.append(range((int(food.max_per_meal) if meal in food.meal_tags.split("|") else 0)+1))
    best = None
    for vals in product(*ranges):
        meals = {m: 0 for m in MEALS}
        energies = {m: 0 for m in MEALS}
        days = [0]*len(f)
        nutrients = {k: 0 for k in ("energy_kcal","protein_g","fat_g","carb_g")}
        cost = 0
        for v,(i,m) in zip(vals,keys):
            row=f.iloc[i]; meals[m]+=v; energies[m]+=v*row.energy_kcal; days[i]+=v
            cost += v*row.price_yuan
            for k in nutrients: nutrients[k]+=v*row[k]
        if any(days[i]>f.iloc[i].max_per_day for i in range(len(f))): continue
        if any(not(p.config["meal_portions"][m][0] <= meals[m] <= p.config["meal_portions"][m][1]) for m in MEALS): continue
        if cost>p.config["budget_yuan"]: continue
        if any(not(p.config["daily"][k][0] <= nutrients[k] <= p.config["daily"][k][1]) for k in nutrients): continue
        E=nutrients["energy_kcal"]
        if any(not(p.config["meal_energy_share"][m][0]*E <= energies[m] <= p.config["meal_energy_share"][m][1]*E) for m in MEALS): continue
        best = cost if best is None else min(best,cost)
    return best


def test_lp_matrix_and_unavailable_meal_bound(tiny):
    c,A,b,bounds,index=build_lp(tiny)
    assert len(c)==12 and A.shape==(len(b),12)
    assert index[(0,"breakfast")]==0 and index[(0,"dinner")]==2
    assert bounds[index[(2,"breakfast")]]==(0.0,0.0)


def test_lp_is_lower_bound_of_exhaustive_ilp(tiny):
    lp=solve_lp(tiny)
    assert lp.status=="optimal"
    assert lp.objective <= exhaustive_cost(tiny)+1e-6
    assert any(r["meal"]=="breakfast" for r in lp.plan)


def test_ilp_matches_exhaustive_integer_truth(tiny):
    pytest.importorskip("pulp")
    result=solve_ilp(tiny)
    assert result.status=="optimal"
    assert result.objective==pytest.approx(exhaustive_cost(tiny))
    assert result.metadata["has_incumbent"]


@pytest.mark.parametrize("pref,div",[(False,False),(True,False),(False,True),(True,True)])
def test_four_ablation_modes(tiny,pref,div):
    pytest.importorskip("pulp")
    result=solve_improved(tiny,use_preference=pref,use_diversity=div)
    assert result.status=="optimal"
    assert result.metadata["use_preference"] is pref
    assert result.metadata["use_diversity"] is div


def test_y_bidirectional_link(tiny):
    pulp=pytest.importorskip("pulp")
    model,x,y=build_improved(tiny,use_preference=True,use_diversity=False)
    model.solve(pulp.PULP_CBC_CMD(msg=False,threads=1))
    assert pulp.LpStatus[model.status]=="Optimal"
    for i in y:
        portions=sum(round(pulp.value(x[i,m])) for m in MEALS)
        assert round(pulp.value(y[i])) == int(portions>0)


def test_too_high_diversity_is_infeasible(tiny):
    pytest.importorskip("pulp")
    tiny.config["diversity_min"]=5
    assert solve_improved(tiny,use_preference=False,use_diversity=True).status=="infeasible"
