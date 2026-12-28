#!/usr/bin/env python3
"""Replay of the topic-separated probe and of fixed token limits on the stored hidden states of the 338 held-out answers
(299 live-run questions + 39 development questions). Energy is approximated by the number of generated tokens.
Gap = accuracy of the learned stopper minus accuracy of the token-limit curve at the same mean tokens (linear interpolation),
with a paired bootstrap over answers (both methods are recomputed on every resample).
Run from the repo root with states.f32 in the root:  python3 src/analysis/replay_curves.py --out fig_replay_curves"""
import argparse, json, sys
from collections import defaultdict
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fig_replay_curves"); ap.add_argument("--boot", type=int, default=5000)
ap.add_argument("--probe", default="probe/probe_weights_topic.npz"); a = ap.parse_args()
sys.path.insert(0, "src/common"); from correctness import is_correct
G = {j["id"]: j for j in map(json.loads, open("data/gen_slim.jsonl"))}
idx = [json.loads(l) for l in open("data/states_index.jsonl")]
X = np.fromfile("states.f32", dtype=np.float32).reshape(-1, 2048)
d = np.load(a.probe)
def prob(x):
    z = (x - d["scaler_mean"]) / d["scaler_scale"]; h = np.maximum(z @ d["W0"] + d["b0"], 0); return 1 / (1 + np.exp(-(h @ d["W1"] + d["b1"]).ravel()))
P = prob(X)
held = set()
for f in ("data/qa_v2_dev40.jsonl", "data/qa_v2_heldout300.jsonl"): held |= {json.loads(l)["id"] for l in open(f)}
ids = sorted(i for i in held if i in G)
mm = lambda i: G[i].get("match_mode", "any")
by = defaultdict(list)
for k, r in enumerate(idx): by[r["id"]].append(k)
for i in by: by[i].sort(key=lambda k: idx[k]["boundary"])
ok_full = {i: is_correct(G[i]["text"], G[i]["answers"], mm(i)) for i in ids}
def total(i): return idx[by[i][0]]["n_tok_total"] if by.get(i) else max(1, int(len(G[i]["text"].split()) * 1.3))
def cut_ok(i, k): return is_correct(G[i]["text"][: idx[k]["off"]], G[i]["answers"], mm(i))
cache = {}
def outcome(i, k):
    if k is None: return (float(ok_full[i]), float(total(i)))
    key = (i, k)
    if key not in cache: cache[key] = float(cut_ok(i, k))
    return (cache[key], float(idx[k]["n_tok_prefix"]))
def probe_out(thr): return np.array([outcome(i, next((k for j, k in enumerate(by.get(i, [])) if j % 2 == 1 and P[k] >= thr), None)) for i in ids])
def cap_out(T): return np.array([outcome(i, next((k for k in by.get(i, []) if idx[k]["n_tok_prefix"] >= T), None)) for i in ids])
THR = [0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
CAPS = [60, 80, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 500]
PO = {t: probe_out(t) for t in THR}; CO = {T: cap_out(T) for T in CAPS}
def curve(O, keys, ix): return np.array([[100 * O[k][ix, 0].mean(), O[k][ix, 1].mean()] for k in keys])
def gap_at(thr, ix):
    c = curve(CO, CAPS, ix); o = np.argsort(c[:, 1]); p = PO[thr][ix]
    return 100 * p[:, 0].mean() - np.interp(p[:, 1].mean(), c[o, 1], c[o, 0])
n = len(ids); full = np.arange(n); rng = np.random.default_rng(1)
samples = [rng.integers(0, n, n) for _ in range(a.boot)]
print(f"{n} answers; no-stopping accuracy {100*np.mean([ok_full[i] for i in ids]):.1f}%, mean tokens {np.mean([total(i) for i in ids]):.0f}")
print("threshold: accuracy, mean tokens | gap vs token-limit curve at equal tokens (95% CI)")
res = {}
for t in THR:
    g0 = gap_at(t, full); b = [gap_at(t, s) for s in samples]; res[t] = (g0, *np.percentile(b, [2.5, 97.5]))
    print(f"  {t}: {100*PO[t][:,0].mean():.1f}%, {PO[t][:,1].mean():.0f} tok | {g0:+.1f} ({res[t][1]:+.1f} to {res[t][2]:+.1f})")
print("token limits: accuracy, mean tokens"); [print(f"  {T}: {100*CO[T][:,0].mean():.1f}%, {CO[T][:,1].mean():.0f}") for T in CAPS]
print("gap range over thresholds: %.1f to %.1f" % (min(r[0] for r in res.values()), max(r[0] for r in res.values())))
print("all intervals include zero:", all(r[1] <= 0 <= r[2] for r in res.values()))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Liberation Serif"
fig, ax = plt.subplots(figsize=(5.4, 4.0))
c = curve(CO, CAPS, full); pc = curve(PO, THR, full)
ax.plot(c[:, 1], c[:, 0], "-s", color="#eb6834", lw=2, ms=5, label="Token limit (60 to 500 tokens)")
ax.plot(pc[:, 1], pc[:, 0], "-o", color="#2a78d6", lw=2, ms=5, label="Learned stopper (threshold 0.7 to 0.999)")
k = THR.index(0.99); ax.plot([pc[k, 1]], [pc[k, 0]], "o", mfc="none", mec="#17487f", ms=13, mew=2)
ax.set_xlabel("Mean tokens generated per question"); ax.set_ylabel("Accuracy (%)"); ax.grid(alpha=.25); ax.legend(frameon=False, loc="lower right")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=160)
