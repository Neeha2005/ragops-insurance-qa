"""Fails (exit 1) if an evaluation summary falls below the thresholds in
eval/regression_thresholds.json. Used by CI as a quality regression gate.

  python eval/check_regression.py results/eval/ci/summary.json
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
summary = json.loads(pathlib.Path(sys.argv[1]).read_text())
th = json.loads((ROOT / "eval" / "regression_thresholds.json").read_text())
failed = []
for key, minimum in th.items():
    if key.startswith("_"):
        continue
    if key == "max_errors":
        if summary["n_errors"] > minimum:
            failed.append(f"errors {summary['n_errors']} > {minimum}")
        continue
    val = summary
    for part in key.split("."):
        val = val[part]
    status = "OK " if val is not None and val >= minimum else "FAIL"
    print(f"{status} {key}: {val} (min {minimum})")
    if status == "FAIL":
        failed.append(key)
if failed:
    print("Quality regression detected:", failed)
    sys.exit(1)
print("No regression.")
