#!/usr/bin/env python3
"""Share of running time spent in stopping checks (controller mode), per run.
  python3 src/analysis/check_share.py experiments/r2_revision/raw/runA_runs.jsonl ..."""
import json, sys
for p in sys.argv[1:]:
    rs = [json.loads(l) for l in open(p) if l.strip()]
    c = [r for r in rs if r["mode"] == "controller"]
    t = sum(r["wall_seconds"] for r in c); o = sum(r["check_overhead_seconds"] for r in c)
    n = sum(r["boundary_checks"] for r in c); sec = [s for r in c for s in r["check_seconds"] if s > 0.05]
    print(f"{p.split('/')[-1]}: checks take {100*o/t:.2f}% of controller running time; "
          f"{n} checks; mean {sum(sec)/max(len(sec),1):.3f} s per check that needed a forward pass ({len(sec)} of them)")
