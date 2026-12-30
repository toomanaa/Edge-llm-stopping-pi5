#!/usr/bin/env python3
"""Choose settings for the Reviewer 1.4 alternatives by the SAME written rule as the main runs
(experiments/r2_revision/README.md): for each retention target R in 98/96/94/92 percent, pick the setting that uses the
fewest tokens while keeping at least R percent of the answers that are correct at full length, on the 180-answer
training pool. The held-out questions play no part. Needs no hidden states (entropy values come from the stored labels).
Run from the repository root."""
import json, sys, itertools
from collections import defaultdict
import numpy as np
sys.path.insert(0, "src/common")
from correctness import is_correct

G = {j["id"]: j for j in map(json.loads, open("data/gen_slim.jsonl"))}
idx = [json.loads(l) for l in open("data/states_index.jsonl")]
ENT = {}
for l in open("experiments/earlier_experiments/e1_v2_1074/qa_v2_labels.jsonl"):
    r = json.loads(l); ENT[(r["id"], r["boundary"])] = r["entropy_topk"]
held = set()
for f in ("data/qa_v2_dev40.jsonl", "data/qa_v2_heldout300.jsonl"):
    held |= {json.loads(l)["id"] for l in open(f)}
concept = lambda i: tuple(sorted(G[i]["answers"]))
mm = lambda i: G[i].get("match_mode", "any")
ok_full = {i: is_correct(G[i]["text"], G[i]["answers"], mm(i)) for i in G}
held_concepts = {concept(i) for i in held if i in G}
rows = [(r["id"], r["boundary"], is_correct(G[r["id"]]["text"][: r["off"]], G[r["id"]]["answers"], mm(r["id"])), r["n_tok_prefix"], r["n_tok_total"]) for r in idx]
by = defaultdict(list)
for k, r in enumerate(rows): by[r[0]].append(k)
for i in by: by[i].sort(key=lambda k: rows[k][1])
pool_ids = sorted(i for i in by if ok_full[i] and i not in held and concept(i) not in held_concepts)
print(f"pool: {len(pool_ids)} answers, {len({concept(i) for i in pool_ids})} topics")
typ = {i: G[i]["type"] for i in pool_ids}
print("pool types:", {t: sum(1 for i in pool_ids if typ[i] == t) for t in set(typ.values())})
def n_total(i): return rows[by[i][0]][4] if by.get(i) else max(1, int(len(G[i]["text"].split()) * 1.3))
def outcome(i, k):
    tot = n_total(i)
    if k is None: return (ok_full[i], tot, tot)
    return (rows[k][2], rows[k][3], tot)
def summ(o): o = np.array(o, float); return 100 * o[:, 0].mean(), 100 * o[:, 1].sum() / o[:, 2].sum()
def cap_policy(Tf, Te, ids):
    out = []
    for i in ids:
        T = Te if typ.get(i, G[i]["type"]) == "explain" else Tf
        out.append(outcome(i, next((k for k in by.get(i, []) if rows[k][3] >= T), None)))
    return out
def ent_policy(H, ids, n=2):
    out = []
    for i in ids:
        ks = by.get(i, [])
        out.append(outcome(i, next((k for j, k in enumerate(ks) if j % n == n - 1 and (i, rows[k][1]) in ENT and ENT[(i, rows[k][1])] < H), None)))
    return out
TARGETS = [98, 96, 94, 92]
def choose(grid, R):
    ok = [(v[1], str(k), k) for k, v in grid.items() if v[0] >= R]
    return min(ok)[2] if ok else None

LIM = [40, 60, 80, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 500, 600, 800]
# 0) check: reproduce the single token limit of the main runs
CAPS = [40, 60, 80, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 500, 600, 800]
g1 = {T: summ(cap_policy(T, T, pool_ids)) for T in CAPS}
print("single limit chosen:", {R: choose(g1, R) for R in TARGETS}, "(main runs used 400/350/300/250)")

# 1) task-dependent limits. Rule: the cheapest limit for each question type that keeps at least R percent OF THAT TYPE
def type_grid(t):
    ids_t = [i for i in pool_ids if typ[i] == t]
    return {T: summ([outcome(i, next((k for k in by.get(i, []) if rows[k][3] >= T), None)) for i in ids_t]) for T in LIM}, len(ids_t)
res2b = {}
print("\nper-type rule (each type must keep R percent of its own answers):")
for t in ("factual", "explain"):
    gt, n = type_grid(t)
    print(f"  {t} (n={n}):", "  ".join(f"{T}: {gt[T][0]:.1f}/{gt[T][1]:.1f}" for T in LIM))
    for R in TARGETS:
        res2b.setdefault(R, {})[t] = choose(gt, R)
for R in TARGETS: print(f"  {R}%: factual {res2b[R]['factual']}, explanation {res2b[R]['explain']}")

# 2) entropy stopping: stop at a check (every 2nd sentence end) when the top-5 entropy is below H
HS = [0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5]
g3 = {H: summ(ent_policy(H, pool_ids)) for H in HS}
print("\nentropy threshold sweep on the pool (retention %, tokens %):")
print("  " + "  ".join(f"{H}: {g3[H][0]:.1f}/{g3[H][1]:.1f}" for H in HS))
res3 = {R: choose(g3, R) for R in TARGETS}
print("entropy thresholds chosen on the pool:")
for R in TARGETS:
    h = res3[R]; print(f"  {R}%: " + (f"H < {h}  (pool retention {g3[h][0]:.1f}%, tokens {g3[h][1]:.1f}%)" if h is not None else "target not reached"))
json.dump({"task_limits": {str(R): [res2b[R]["factual"], res2b[R]["explain"]] for R in TARGETS}, "entropy": {str(R): res3[R] for R in TARGETS}}, open("experiments/r2_revision/r14_chosen_settings.json", "w"), indent=1)
