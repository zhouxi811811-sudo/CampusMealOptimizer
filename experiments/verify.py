"""Verify the manifest, replay each evaluation, and reconstruct metrics without solving."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.contracts import Problem, SolveResult
from src.data_loader import validate_data
from src.evaluate import evaluate
from .run_experiments import encode, sha, summarize


def verify(root):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    for folder, entries in [(root,manifest["sha256"]),(Path("."),manifest["code"])]:
        for path,digest in entries.items():
            if sha((folder/path).read_bytes()) != digest:
                raise ValueError(f"SHA256 mismatch: {path}")
    records = []
    for file in (root/"raw").glob("*.jsonl"):
        for line in file.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            records.append(r)
            if r["run_id"] != manifest["run_id"] or sha(encode(r["config"]).encode()) != r["config_sha256"]:
                raise ValueError(r["log_path"])
            data = (root/"inputs"/(r["data_sha256"]+".json")).read_bytes()
            if sha(data) != r["data_sha256"]:
                raise ValueError("Input digest mismatch")
            p = Problem(pd.DataFrame(json.loads(data)), r["config"])
            if r["validation_rejected"]:
                try:
                    validate_data(p.foods,p.config)
                except (TypeError,ValueError):
                    continue
                raise ValueError("Unexpected validation rejection")
            candidate = SolveResult(r["method"],r["status"],r["plan"],r["objective"],
                                    r["runtime_s"],r["seed"],r["message"],r["metadata"])
            if encode(asdict(evaluate(p,candidate))) != encode(r["evaluation"]):
                raise ValueError(f"Evaluation mismatch: {r['log_path']}")
    if len(records)!=manifest["records"]:
        raise ValueError("Unexpected record count")
    expected = pd.read_csv(root/"summary/metrics.csv",dtype={"value":str})
    pd.testing.assert_frame_equal(summarize(records),expected,check_dtype=False)
    print(root,len(records),"records verified; file digests, evaluations and metrics match")


if __name__=="__main__":
    for folder in sys.argv[1:] or ["results/final"]:
        verify(folder)
