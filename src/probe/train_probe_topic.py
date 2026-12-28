#!/usr/bin/env python3
"""Topic-separated stopping probe, with the threshold and the token limit both chosen by a written rule.

Why: the probe of the first submission was trained on a random split of questions, so a topic could appear in
several wordings in both training and test data. Here the training pool holds only answers whose topic (the set of
accepted answers / required keywords) never appears in the held-out sets (the 299 live-run questions and the 39
development questions). The same probe is used for (a) the offline signal test and (b) the device run.

Written rule (fixed before looking at any held-out result):
  * The training pool is split into 5 folds BY TOPIC. Each fold is predicted by a probe trained on the other four
    (out-of-fold probabilities), so every pool answer is scored by a probe that never saw its topic.
  * For each retention target R in {98, 96, 94, 92} percent (the share of answers that are correct at full length and
    stay correct after stopping), the stopping threshold is the one that uses the fewest tokens while keeping at
    least R percent on the out-of-fold answers. The token limit is chosen the same way on the same answers.
  * The final probe is trained on the whole pool with seed 0. The held-out answers play no part in any choice.

Run from the repo root (needs states.f32 in the repo root; it is attached to release data-v1):
  python3 src/probe/train_probe_topic.py --out probe/probe_weights_topic.npz
"""
import argparse, json, sys
from collections import defaultdict
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--states", default="states.f32")
ap.add_argument("--out", default="probe/probe_weights_topic.npz")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
sys.path.insert(0, "src/common")
from correctness import is_correct

G = {j["id"]: j for j in map(json.loads, open("data/gen_slim.jsonl"))}
idx = [json.loads(l) for l in open("data/states_index.jsonl")]
X = np.fromfile(a.states, dtype=np.float32).reshape(-1, 2048)
assert len(X) == len(idx)
ENT = {}
for l in open("experiments/earlier_experiments/e1_v2_1074/qa_v2_labels.jsonl"):
    r = json.loads(l); ENT[(r["id"], r["boundary"])] = r["entropy_topk"]

held = set()
for f in ("data/qa_v2_dev40.jsonl", "data/qa_v2_heldout300.jsonl"):
    held |= {json.loads(l)["id"] for l in open(f)}
concept = lambda i: tuple(sorted(G[i]["answers"]))
mm = lambda i: G[i].get("match_mode", "any")
ok_full = {i: is_correct(G[i]["text"], G[i]["answers"], mm(i)) for i in G}
rows = []
for r in idx:
    g = G[r["id"]]
    rows.append((r["id"], r["boundary"], is_correct(g["text"][: r["off"]], g["answers"], mm(r["id"])), r["n_tok_prefix"], r["n_tok_total"]))
ids = np.array([r[0] for r in rows]); safe = np.array([r[2] for r in rows], int)
usable = np.array([ok_full[i] for i in ids]); is_held = np.array([i in held for i in ids])
held_concepts = {concept(i) for i in held if i in G}
shares = np.array([concept(i) in held_concepts for i in ids])
pool = usable & ~is_held & ~shares
pool_ids = sorted(set(ids[pool]))
print(f"training pool: {len(pool_ids)} answers, {len({concept(i) for i in pool_ids})} topics, {int(pool.sum())} boundaries "
      f"({100*(1-safe[pool].mean()):.1f}% unsafe)")

by = defaultdict(list)
for k, r in enumerate(rows): by[r[0]].append(k)
for i in by: by[i].sort(key=lambda k: rows[k][1])
nb = {i: len(v) for i, v in by.items()}
def n_total(i): return rows[by[i][0]][4] if by.get(i) else max(1, int(len(G[i]["text"].split()) * 1.3))
def outcome(i, k):
    tot = n_total(i)
    if k is None: return (ok_full[i], tot, tot)
    return (rows[k][2], rows[k][3], tot)
def probe_policy(p, thr, id_list):
    return np.array([outcome(i, next((k for j, k in enumerate(by.get(i, [])) if j % 2 == 1 and p[k] >= thr), None)) for i in id_list], float)
def cap_policy(T, id_list):
    return np.array([outcome(i, next((k for k in by.get(i, []) if rows[k][3] >= T), None)) for i in id_list], float)
def summ(o): return 100 * o[:, 0].mean(), 100 * o[:, 1].sum() / o[:, 2].sum()

def fit(mask, seed):
    sc = StandardScaler().fit(X[mask])
    clf = MLPClassifier((64,), activation="relu", max_iter=500, random_state=seed, early_stopping=True,
                        validation_fraction=0.15, n_iter_no_change=15).fit(sc.transform(X[mask]), safe[mask])
    return sc, clf
def proba(sc, clf, rows_idx): return clf.predict_proba(sc.transform(X[rows_idx]))[:, 1]

# ---- 1) topic-grouped out-of-fold probabilities on the pool ----
topics = sorted({concept(i) for i in pool_ids})
order = list(topics); np.random.default_rng(0).shuffle(order)
fold_of = {t: j % a.folds for j, t in enumerate(order)}
fold = np.array([fold_of[concept(i)] if pool[k] else -1 for k, i in enumerate(ids)])
oof = np.full(len(rows), np.nan)
for f in range(a.folds):
    tr = pool & (fold != f); te = pool & (fold == f)
    sc, clf = fit(tr, 0)
    oof[te] = proba(sc, clf, np.where(te)[0])
multi = np.array([nb[i] >= 2 and (i, rows[k][1]) in ENT for k, i in enumerate(ids)])
m = pool & multi
ent = np.array([ENT.get((ids[k], rows[k][1]), np.nan) for k in range(len(rows))])
print(f"out-of-fold AP on the pool (answers with >= 2 sentence ends): probe {average_precision_score(safe[m], oof[m]):.3f}, "
      f"entropy {average_precision_score(safe[m], -ent[m]):.3f}  ({int(m.sum())} boundaries)")

# ---- 2) choose threshold and token limit for each retention target, on the out-of-fold pool answers ----
THR = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995]
CAPS = [40, 60, 80, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 500, 600, 800]
TARGETS = [98, 96, 94, 92]
grid_p = {t: summ(probe_policy(oof, t, pool_ids)) for t in THR}
grid_c = {T: summ(cap_policy(T, pool_ids)) for T in CAPS}
print("\nout-of-fold replay on the pool (retention %, tokens % of no stopping):")
print("  probe:", "  ".join(f"{t}: {grid_p[t][0]:.1f}/{grid_p[t][1]:.1f}" for t in THR))
print("  token limit:", "  ".join(f"{T}: {grid_c[T][0]:.1f}/{grid_c[T][1]:.1f}" for T in CAPS))
def choose(grid, target):
    ok = [(v[1], k) for k, v in grid.items() if v[0] >= target]
    return min(ok)[1] if ok else None
chosen = {R: (choose(grid_p, R), choose(grid_c, R)) for R in TARGETS}
print("\nchosen on the pool (retention target -> threshold, token limit):")
for R in TARGETS: print(f"  {R}%: threshold {chosen[R][0]}, token limit {chosen[R][1]}")

# ---- 3) final probe on the whole pool, seed 0; export ----
sc, clf = fit(pool, 0)
np.savez(a.out, scaler_mean=sc.mean_, scaler_scale=sc.scale_, activation=np.array("relu"), out_activation=np.array("logistic"),
         n_layers=np.array(2), W0=clf.coefs_[0].astype(np.float32), b0=clf.intercepts_[0].astype(np.float32),
         W1=clf.coefs_[1].astype(np.float32), b1=clf.intercepts_[1].astype(np.float32))
print("\nwrote", a.out)
p_all = proba(sc, clf, np.arange(len(rows)))

# ---- 4) held-out results (after all choices) ----
held_ids = sorted(i for i in held if i in G)
tm = is_held & usable & multi
print(f"\nHELD-OUT: {len(held_ids)} answers ({sum(1 for i in held_ids if G[i]['type']=='explain')} explanation); no-stopping accuracy "
      f"{100*np.mean([ok_full[i] for i in held_ids]):.1f}%")
print(f"boundary-level AP on held-out boundaries ({int(tm.sum())}, answers with >= 2 sentence ends): probe {average_precision_score(safe[tm], p_all[tm]):.3f}, "
      f"entropy {average_precision_score(safe[tm], -ent[tm]):.3f}")
print("seed sensitivity of the final probe (information only): " +
      ", ".join(f"seed {s}: {average_precision_score(safe[tm], proba(*fit(pool, s), np.where(tm)[0])):.3f}" for s in range(5)))
capc = np.array([summ(cap_policy(T, held_ids)) for T in CAPS]); o = np.argsort(capc[:, 1])
def gap(o_):
    return o_[:, 0].mean() * 100 - np.interp(100 * o_[:, 1].sum() / o_[:, 2].sum(), capc[o, 1], capc[o, 0])
rng = np.random.default_rng(0)
def boot_gap(o_):
    g = [gap(o_[rng.integers(0, len(o_), len(o_))]) for _ in range(a.boot)]; return np.percentile(g, [2.5, 97.5])
ex = [i for i in held_ids if G[i]["type"] == "explain"]; fa = [i for i in held_ids if G[i]["type"] != "explain"]
usable_h = [i for i in held_ids if ok_full[i]]
print(f"\n{'target':>7} {'policy':<18}{'acc %':>7}{'tokens %':>10}{'retention %':>13}{'explain acc':>13}{'explain tok %':>15}{'factual acc':>13}")
for R in TARGETS:
    th, L = chosen[R]
    for name, fn in ((f"probe {th}", (lambda ids_: probe_policy(p_all, th, ids_)) if th is not None else None),
                     (f"limit {L}", (lambda ids_: cap_policy(L, ids_)) if L is not None else None)):
        if fn is None: print(f"{R:>7} {name:<18} (target not reached on the pool)"); continue
        o_all = fn(held_ids); acc, tok = summ(o_all)
        ret = 100 * fn(usable_h)[:, 0].mean()
        ea, et = summ(fn(ex)); fa_, _ = summ(fn(fa))
        extra = ""
        if name.startswith("probe"):
            lo, hi = boot_gap(o_all); extra = f"   vs token-limit curve at equal tokens: {gap(o_all):+.1f} pp (95% CI {lo:+.1f}..{hi:+.1f})"
        print(f"{R:>7} {name:<18}{acc:7.1f}{tok:10.1f}{ret:13.1f}{ea:13.1f}{et:15.1f}{fa_:13.1f}{extra}")
