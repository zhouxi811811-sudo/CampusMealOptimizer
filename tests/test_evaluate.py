from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import json

import pytest

from src.contracts import SolveResult
from src.data_loader import build_problem
from src.evaluate import evaluate
from experiments.run_experiments import scenario, run_case, METHODS, summarize, load_instances, run_suite, rebuild, encode
from src.evaluate import validate_plan


@pytest.fixture
def tiny():
    return build_problem("tests/fixtures/tiny_foods.csv","tests/fixtures/tiny_limits.json")


@pytest.fixture
def candidate():
    return SolveResult(**json.loads(Path("tests/fixtures/mock_result.json").read_text()))


def test_hand_calculation_despite_wrong_status(tiny, candidate):
    before = deepcopy(candidate)
    e = evaluate(tiny,candidate)
    assert e.valid_input and e.full_feasible and e.integer_feasible
    assert e.cost_yuan == 6 and e.distinct_foods == 3
    assert e.nutrients == dict(energy_kcal=470,protein_g=38,fat_g=11,carb_g=50)
    assert e.preference_penalty == pytest.approx(.2)
    assert candidate == before and not e.violations


@pytest.mark.parametrize("status", ["optimal","time_limit","infeasible","error"])
def test_missing(tiny,candidate,status):
    candidate.status = status
    candidate.plan = None
    e = evaluate(tiny,candidate)
    assert e.cost_yuan is e.nutrients is e.distinct_foods is e.preference_penalty is None
    assert not e.full_feasible and not e.integer_feasible


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, "2", None])
def test_invalid(tiny,candidate,bad):
    candidate.plan[0]["portions"] = bad
    e = evaluate(tiny,candidate)
    assert not e.valid_input
    json.dumps(asdict(e),allow_nan=False)


@pytest.mark.parametrize("change", [dict(food_id="XYZ"),dict(meal="noon"),
                                     dict(extra=1),dict(food_id="T01",meal="lunch")])
def test_bad_row(tiny,candidate,change):
    candidate.plan[0].update(change)
    assert not evaluate(tiny,candidate).valid_input


def test_false_success(tiny,candidate):
    candidate.status = "optimal"
    candidate.plan = []
    e = evaluate(tiny,candidate)
    assert not e.base_feasible and e.cost_yuan == 0
    assert "daily.energy_kcal" in {v["name"] for v in e.violations}


def test_bounds(tiny,candidate):
    candidate.plan[0]["portions"] = 3
    e = evaluate(tiny,candidate)
    errors = {v["name"]:v["violation"] for v in e.violations}
    assert errors["budget_yuan"] == 4
    assert errors["max_per_meal.T03.breakfast"] == errors["max_per_day.T03"] == 2
    assert errors["meal_portions.breakfast"] == 2
    assert errors["meal_energy_share.breakfast"] == pytest.approx(360/710-.3)
    assert errors["daily.energy_kcal"] == 110


def test_availability(tiny,candidate):
    candidate.plan[0]["meal"] = "lunch"
    e = evaluate(tiny,candidate)
    assert not e.base_feasible
    assert "availability.T03.lunch" in {v["name"] for v in e.violations}


def test_daily_distinct(tiny,candidate):
    candidate.plan[2]["food_id"] = "T01"
    assert evaluate(tiny,candidate).distinct_foods == 2


def test_tolerance_and_diversity(tiny,candidate):
    tiny.config["budget_yuan"] -= 5e-7
    tiny.config["diversity_min"] = 4
    e = evaluate(tiny,candidate)
    assert e.base_feasible and not e.full_feasible and e.integer_feasible
    assert e.violations == [dict(name="diversity_min",actual=3,lower=4,upper=None,violation=1)]


def test_scenario_isolation(tiny):
    cfg = deepcopy(tiny.config)
    assert scenario(tiny,"preference",5).config["weights"]["preference"] == 5
    assert scenario(tiny,"demand",1.1).config["daily"]["protein_g"][0] == 33
    assert tiny.config == cfg


@pytest.mark.parametrize("f", list(METHODS))
def test_abc(f):
    p = build_problem("data/food_data.csv","data/nutrition_limits.json")
    record = run_case(p,f,0)
    json.dumps(record,allow_nan=False)
    e = record["evaluation"]
    assert record["active_feasible"] and e["base_feasible"]
    assert e["integer_feasible"] == (f != "lp")
    assert (e["full_feasible"] and e["integer_feasible"]) == (f in ("greedy","improved_ilp"))
    if f == "improved_ilp":
        assert record["objective"] == pytest.approx(
            e["cost_yuan"]/35+.2*e["preference_penalty"])


def test_infeasible_budget(tiny):
    r = run_case(scenario(tiny,"budget",1),"improved_ilp",0)
    assert r["status"] == "infeasible"
    assert not r["active_feasible"] and r["evaluation"]["cost_yuan"] is None


def test_small_negative(tiny,candidate):
    candidate.plan.append(dict(food_id="T01",meal="dinner",portions=-1e-7))
    assert validate_plan(tiny,candidate.plan) == []
    assert evaluate(tiny,candidate).full_feasible


def test_fractional(tiny,candidate):
    candidate.plan[0]["portions"] = .5
    e = evaluate(tiny,candidate)
    assert e.valid_input and not e.integer_feasible and e.cost_yuan == 5


@pytest.mark.parametrize("status,has", [("optimal",True),("time_limit",True),
                                         ("time_limit",False),("infeasible",False)])
def test_mock_persistence(tiny,candidate,tmp_path,monkeypatch,status,has):
    candidate.status = status
    candidate.metadata["has_incumbent"] = has
    if not has:
        candidate.plan = None
    monkeypatch.setitem(METHODS,"mock",lambda p,seed: candidate)
    record = run_case(tiny,"mock",11)
    file = tmp_path/"sample.jsonl"
    file.write_text(encode(record)+"\n",encoding="utf8")
    row = json.loads(file.read_text(encoding="utf8"))
    assert row["status"] == status and row["active_feasible"] == has
    assert row["evaluation"]["cost_yuan"] == (6 if has else None)


def test_exception(tiny,monkeypatch):
    def crash(p,seed):
        raise RuntimeError("deliberate")
    monkeypatch.setitem(METHODS,"mock",crash)
    record = run_case(tiny,"mock",0)
    assert "deliberate" in record["exception"] and not record["active_feasible"]


def test_debug_rebuild(tmp_path):
    root = run_suite("configs/debug.json",tmp_path)
    file = root/"summary/metrics.csv"
    before = file.read_bytes()
    df = rebuild(root)
    assert before == file.read_bytes()
    assert df[df.group=="failure"].cost_yuan.isna().all()
    assert df[df.value=="conflict"].rejected_n.sum() == 4
    assert df[df.group=="reference"].feasible_n.sum() == 4


def test_size_and_pairing():
    cases = load_instances("configs/test.json")
    blocks = [set(p.foods.food_id) for g,v,n,s,p,m in cases if g=="size" and n=="nominal"]
    assert list(map(len,blocks)) == [10,20,30]
    assert blocks[0] < blocks[1] < blocks[2]
    assert all(len(m)==4 for g,v,n,s,p,m in cases if g in ("budget","size","demand"))
