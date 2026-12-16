"""Serial experiment runner. All paths in records are relative to one run."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import traceback
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

import numpy as np
import pandas as pd
import pulp
from src import baseline, solvers, improved_solver
from src.contracts import NUTRIENTS, MEALS, Evaluation, to_json_safe
from src.data_loader import build_problem, validate_data
from src.evaluate import evaluate

METHODS = dict(greedy=baseline.solve_greedy, lp=solvers.solve_lp,
               ilp=solvers.solve_ilp, improved_ilp=improved_solver.solve_improved)


def encode(obj):
    return json.dumps(to_json_safe(obj), ensure_ascii=False, sort_keys=True, allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scenario(problem, factor, value, spec=None):
    p = deepcopy(problem)
    c = p.config
    if factor == "budget":
        c["budget_yuan"] = value
    elif factor == "preference":
        c["weights"]["preference"] = value
    elif factor == "diversity":
        c["diversity_min"] = value
    elif factor == "demand":
        for bounds in c["daily"].values():
            bounds[0] = round(bounds[0]*value, 8)
    elif factor == "size":
        ids = [f"F{i:02d}" for i in spec["stratified_order"][:value]]
        p.foods = p.foods[p.foods.food_id.isin(ids)].reset_index(drop=True)
        if len(p.foods) != value:
            raise ValueError("Invalid nested subset")
    elif factor == "ablation":
        if value[1] == "0":
            c["weights"]["preference"] = 0
        if value[3] == "0":
            c["diversity_min"] = 0
        c["use_preference"], c["use_diversity"] = value[1]=="1", value[3]=="1"
    elif factor == "failure":
        if value == "low_budget":
            c["budget_yuan"] = 1
        elif value == "no_breakfast":
            p.foods = p.foods[~p.foods.meal_tags.str.contains("breakfast")].reset_index(drop=True)
        elif value == "conflict":
            c["daily"]["protein_g"][0] = c["daily"]["protein_g"][1]+1
        else:
            raise ValueError(value)
    else:
        raise ValueError(factor)
    return p


def load_instances(config_path):
    spec = json.loads(Path(config_path).read_text(encoding="utf8"))
    base = build_problem(spec["data"], spec["limits"])
    cases = []

    def add(group, value, name, seed, p, methods=tuple(METHODS)):
        cases.append((group, str(value), name, seed, p, methods))

    add("reference", "base", "nominal", 0, base)
    for i, seed in enumerate([0]+spec["seeds"]):
        p = deepcopy(base)
        name = "nominal" if not i else f"price-{seed}"
        if i:
            rng = np.random.default_rng(seed)
            p.foods["price_yuan"] = (p.foods.price_yuan*rng.uniform(
                *spec["price_range"], len(p.foods))).round(2)
            add("comparison","price",name,seed,p)
            q = deepcopy(base)
            scale = rng.uniform(*spec["nutrition_range"], len(q.foods))
            for col in NUTRIENTS:
                q.foods[col] = (q.foods[col]*scale).round(5)
            add("stability","nutrition",f"nutrition-{seed}",seed,q)
        for cell in ("P0D0","P1D0","P0D1","P1D1"):
            add("ablation" if i else "reference_ablation",cell,name,seed,
                scenario(p,"ablation",cell),("improved_ilp",))
        if i <= spec["sweep_instances"]:
            for factor in ("budget","size","demand","preference","diversity"):
                for v in spec.get(factor,[]):
                    methods = ("improved_ilp",) if factor in ("preference","diversity") else tuple(METHODS)
                    add(factor,v,name,seed,scenario(p,factor,v,spec),methods)
    for failure in spec["failures"]:
        add("failure", failure, failure, 0, scenario(base,"failure",failure))
    return cases


@contextmanager
def observe(method, info):
    """CPython local events time public builders and backend calls without patching."""
    mon = getattr(sys, "monitoring", None)
    if not mon or mon.get_tool(3) is not None or method not in ("greedy","lp","ilp","improved_ilp"):
        yield
        return
    builders = {"greedy":baseline._prepare,"lp":solvers.build_lp,
                "ilp":solvers._build_pulp_base,"improved_ilp":improved_solver.build_improved}
    codes = {builders[method].__code__:"build_s"}
    if method != "greedy":
        backend = solvers.linprog if method == "lp" else pulp.LpProblem.solve
        codes[backend.__code__] = "solve_s"
    if method in ("ilp","improved_ilp"):
        codes[solvers._solve_pulp_model.__code__] = "cbc"
    starts = {}

    def enter(code, offset):
        starts[code] = perf_counter()

    def leave(code, offset, result):
        key = codes[code]
        if key == "cbc":
            info[key] = sys._getframe(1).f_locals.get("log_text")
        else:
            info[key] = perf_counter()-starts[code]

    mon.use_tool_id(3,"meal-timing")
    try:
        mon.register_callback(3,mon.events.PY_START,enter)
        mon.register_callback(3,mon.events.PY_RETURN,leave)
        for code in codes:
            mon.set_local_events(3,code,mon.events.PY_START|mon.events.PY_RETURN)
        yield
    finally:
        for code in codes:
            mon.set_local_events(3,code,0)
        for event in (mon.events.PY_START,mon.events.PY_RETURN):
            mon.register_callback(3,event,None)
        mon.free_tool_id(3)


def run_case(problem, method, seed):
    info = {"build_s":None,"solve_s":None}
    result = None
    error = None
    wall = perf_counter()
    elapsed = evaluation_time = None
    audit = Evaluation(False,False,False,False)
    try:
        validate_data(problem.foods, problem.config)
        with observe(method, info):
            start = perf_counter()
            try:
                result = METHODS[method](problem,seed=seed)
            finally:
                elapsed = perf_counter()-start
        if method == "greedy" and info["build_s"] is not None:
            info["solve_s"] = elapsed-info["build_s"]
        start = perf_counter()
        audit = evaluate(problem,result)
        evaluation_time = perf_counter()-start
    except Exception:
        error = traceback.format_exc()
    wall = perf_counter()-wall
    payload = asdict(result) if result is not None else dict(
        status="error",plan=None,objective=None,message="exception",metadata={})
    payload["reported_runtime_s"] = payload.pop("runtime_s",None)
    if payload["status"] == "error" and not error:
        error = payload["message"]
    ok = audit.full_feasible if method == "improved_ilp" else audit.base_feasible
    ok = ok and (method == "lp" or audit.integer_feasible)
    margins = {}
    if audit.nutrients:
        for k, (low,high) in problem.config["daily"].items():
            margins[k+"_above_min"] = audit.nutrients[k]-low
            margins[k+"_below_max"] = high-audit.nutrients[k]
        table = problem.foods.set_index("food_id")
        for m in MEALS:
            kcal = sum(table.at[r["food_id"],"energy_kcal"]*r["portions"]
                       for r in result.plan if r["meal"]==m)
            margins[m+"_share"] = kcal/audit.nutrients["energy_kcal"] if audit.nutrients["energy_kcal"] else None
    return to_json_safe(dict(**payload, **info, config=problem.config,
        runtime_s=elapsed, evaluate_s=evaluation_time, wall_s=wall, exception=error,
        evaluation=asdict(audit), active_feasible=ok, margins=margins,
        validation_rejected=elapsed is None and error is not None,
        requested_method=method, requested_seed=seed))


def flatten(record):
    e = record["evaluation"]
    item = {k:record[k] for k in ("run_id","group","value","instance_id","method","seed",
              "status","runtime_s","build_s","solve_s","evaluate_s","wall_s","active_feasible",
              "validation_rejected","data_sha256","config_sha256","log_path")}
    item.update({k:v for k,v in e.items() if k not in ("violations","nutrients")})
    item.update(e["nutrients"] or {})
    item.update(record["margins"])
    item["executable_full"] = e["full_feasible"] and e["integer_feasible"]
    item["violations"] = "|".join(v["name"] for v in e["violations"])
    return item


def summarize(records):
    df = pd.DataFrame(map(flatten,records))
    out = []
    for keys, block in df.groupby(["group","value","method"],sort=False):
        valid = block[block.active_feasible]
        row = dict(zip(["group","value","method"],keys))
        row.update(n=len(block), feasible_n=len(valid), failure_rate=1-len(valid)/len(block),
                   rejected_n=int(block.validation_rejected.sum()))
        for flag in ("base_feasible","full_feasible","integer_feasible","executable_full","active_feasible"):
            row[flag+"_rate"] = block[flag].mean()
        for key in ["runtime_s","cost_yuan","distinct_foods","preference_penalty",*NUTRIENTS,
                    *[k for k in block if k.endswith(("_above_min","_below_max"))]]:
            series = (block if key=="runtime_s" else valid).get(key,pd.Series(dtype=float))
            row[key] = series.mean()
            row[key+"_sd"] = series.std(ddof=1)
        out.append(row)
    return pd.DataFrame(out)


def rebuild(root):
    root = Path(root)
    records = [json.loads(line) for file in (root/"raw").glob("*.jsonl")
               for line in file.read_text(encoding="utf8").splitlines()]
    dest = root/"summary"
    dest.mkdir(exist_ok=True)
    df = pd.DataFrame(map(flatten,records))
    df.to_csv(dest/"cases.csv",index=False,encoding="utf-8-sig")
    summary = summarize(records)
    summary.to_csv(dest/"metrics.csv",index=False,encoding="utf-8-sig")
    for group, data in summary.groupby("group"):
        data.to_csv(dest/f"{group}.csv",index=False,encoding="utf-8-sig")
    pairs = []
    for group, label, ref in [("comparison","method","ilp"),("ablation","value","P0D0")]:
        for name, block in df[df.group==group].groupby("instance_id"):
            base = block[block[label]==ref].iloc[0]
            for _,r in block.iterrows():
                if r[label]==ref:
                    continue
                ok = r.active_feasible and base.active_feasible
                diff = {k:r[k]-base[k] if ok else None for k in
                        ("cost_yuan","distinct_foods","preference_penalty","runtime_s")}
                pairs.append(dict(group=group,instance_id=name,reference=ref,
                                  compared=r[label],both_feasible=ok,**diff))
    pd.DataFrame(pairs).to_csv(dest/"paired_deltas.csv",index=False,encoding="utf-8-sig")
    return summary


def run_suite(config_path,out_dir):
    start = perf_counter()
    config_path = Path(config_path)
    spec = json.loads(config_path.read_text(encoding="utf8"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid4().hex[:8]
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        root = root/run_id
    for folder in ("raw","logs","inputs","figures"):
        (root/folder).mkdir(parents=True,exist_ok=True)
    files = [config_path,Path(spec["data"]),Path(spec["limits"])]
    for file in files:
        shutil.copyfile(file,root/"inputs"/file.name)
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next((l.split(":")[-1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")),cpu)
    env = dict(run_id=run_id,split=spec["split"],git_commit=spec.get("base_commit"),
        python=platform.python_version(),system=platform.platform(),cpu=cpu,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        packages={k:version(k) for k in ("numpy","pandas","scipy","pulp","matplotlib","pytest")},
        suite_sha256=sha(config_path.read_bytes()))
    count = 0
    raw = root/"raw"/f"{run_id}.jsonl"
    with raw.open("x",encoding="utf8") as stream:
        for group,value,name,seed,p,methods in load_instances(config_path):
            data = encode(p.foods.to_dict("records")).encode()
            digest = sha(data)
            target = root/"inputs"/f"{digest}.json"
            if not target.exists():
                target.write_bytes(data)
            for method in methods:
                count += 1
                stamp = datetime.now(timezone.utc).isoformat()
                r = run_case(p,method,seed)
                log = f"logs/{count:04d}_{method}.txt"
                text = r.pop("cbc",None) or encode([r["message"],r["metadata"]])
                (root/log).write_text(text+"\n"+(r["exception"] or ""),encoding="utf8")
                r.update(env,method=method,seed=seed,instance_id=name,group=group,value=value,
                         timestamp=stamp,log_path=log,data_sha256=digest,
                         food_ids=list(p.foods.food_id),config_sha256=sha(encode(p.config).encode()))
                print(encode(r),file=stream,flush=True)
                print(count,group,value,name,method,r["status"],r["active_feasible"],flush=True)
    rebuild(root)
    hashes = {f.relative_to(root).as_posix():sha(f.read_bytes())
              for folder in ("inputs","logs","raw") for f in (root/folder).iterdir()}
    code = {str(f):sha(f.read_bytes()) for f in [*Path("src").glob("*.py"),Path(__file__)]
            if not f.is_absolute()}
    code["experiments/run_experiments.py"] = sha(Path(__file__).read_bytes())
    manifest = dict(**env,seconds=perf_counter()-start,records=count,sha256=hashes,code=code)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    return root


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config")
    cli.add_argument("--out")
    cli.add_argument("--rebuild")
    args = cli.parse_args()
    if args.rebuild:
        rebuild(args.rebuild)
    elif args.config and args.out:
        print(run_suite(args.config,args.out))
    else:
        cli.error("provide --config and --out or --rebuild")


if __name__ == "__main__":
    main()
