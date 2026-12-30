#!/usr/bin/env python3
"""Entropy thresholds for the entropy-stopping alternative, chosen on entropies recorded by the controller itself on the
180 pool answers (run `pool_ent`: mode full with --log-entropy, file qa_v2_pool180.jsonl). Same rule as the other settings:
for each retention target R, the threshold that uses the fewest tokens while keeping at least R percent of the answers that
are correct at full length (answers correct at full length in this run). Checks happen at every 2nd sentence end.
Two extra thresholds are the candidates whose pool token share is nearest to 56% and 46% (the range of the learned stopper).
Run from the repository root:
  python3 src/analysis/select_r14_entropy.py --runs pool_ent_runs.jsonl --data data/qa_v2_pool180.jsonl --out experiments/r2_revision/r14_entropy_settings.json"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, "src/common")
from correctness import is_correct
ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", default="")
a = ap.parse_args()
Q = {j["id"]: j for j in map(json.loads, open(a.data))}
runs = [r for r in map(json.loads, open(a.runs)) if r["mode"] == "full" and r["id"] in Q]
CAND = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0, 2.5]
TARGETS = [98, 96, 94, 92]
items = []
for r in runs:
    q = Q[r["id"]]; mm = q.get("match_mode", "any")
    if not is_correct(r["text"], q["answers"], mm): continue
    safe = [bool(is_correct(r["text"][:o], q["answers"], mm)) for o in r["boundary_offsets"]]
    items.append((r["ent_at_boundaries"], r["boundary_tokens"], safe, r["n_tokens"]))
print(f"{len(runs)} pool answers run, {len(items)} correct at full length; {sum(len(i[0]) for i in items)} sentence ends")
def policy(H):
    ok, tok, tot = [], 0, 0
    for ent, bt, safe, n in items:
        k = next((b for b in range(len(ent)) if b % 2 == 1 and ent[b] < H), None)
        ok.append(True if k is None else safe[k]); tok += n if k is None else bt[k]; tot += n
    return 100 * np.mean(ok), 100 * tok / tot
grid = {H: policy(H) for H in CAND}
print("entropy threshold sweep on the pool (retention %, tokens %):")
print("  " + "  ".join(f"{H:g}: {v[0]:.1f}/{v[1]:.1f}" for H, v in grid.items()))
def choose(R):
    ok = [(v[1], H) for H, v in grid.items() if v[0] >= R]
    return min(ok)[1] if ok else None
out = {"levels": {}, "extra": {}}
for R in TARGETS:
    H = choose(R); out["levels"][str(R)] = H
    print(f"  {R}%: " + (f"H < {H:g}  (pool retention {grid[H][0]:.1f}%, tokens {grid[H][1]:.1f}%)" if H is not None else "target not reached on the grid; the smallest candidate (1e-05) is used"))
    if H is None: out["levels"][str(R)] = CAND[0]
for share in (56, 46):
    H = min(CAND, key=lambda h: abs(grid[h][1] - share)); out["extra"][str(share)] = H
    print(f"  extra, tokens about {share}%: H < {H:g}  (pool retention {grid[H][0]:.1f}%, tokens {grid[H][1]:.1f}%)")
if a.out: json.dump(out, open(a.out, "w"), indent=1)
