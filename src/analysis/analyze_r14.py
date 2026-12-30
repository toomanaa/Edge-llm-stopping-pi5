#!/usr/bin/env python3
"""Second-round analysis (Reviewer 1.1, 1.3, 1.4): the alternatives to the learned stopper and the other quantization levels.
Reads the new runs in --dir (files <name>_runs.jsonl, <name>_power.csv) and the four main runs A-D in --ref (run{A..D}_*).
Energy = power integrated over each question's own start and end (gaps above 5 s skipped), as in analyze_revision_runs.py.
"Gap" = accuracy of the reference curve (learned stopper, or the single token limit; piecewise linear through the device points of
runs A-D and the no-stopping reference) at the SAME energy minus the accuracy of the alternative, in points, with a 95% bootstrap
interval over questions. Positive = the reference curve is more accurate. No extrapolation outside the energy range of a curve.
  python3 src/analysis/analyze_r14.py --dir r14_raw --ref experiments/r2_revision/raw --json r14_numbers.json"""
import argparse, bisect, json, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--ref", default="experiments/r2_revision/raw")
ap.add_argument("--data", default="data/qa_v2_heldout300.jsonl"); ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--json", default="")
a = ap.parse_args()
sys.path.insert(0, "src/common"); from correctness import is_correct
Q = {j["id"]: j for j in map(json.loads, open(a.data))}; IDS = sorted(Q)
STOP = ("cap", "probe_stop", "entropy_stop")
def joules_fn(path):
    P = np.loadtxt(path, delimiter=",", skiprows=1); ts, ws = P[:, 0].tolist(), P[:, 1].tolist()
    def joules(t0, t1):
        if not (ts[0] <= t0 and t1 <= ts[-1]): return float("nan")
        i = max(bisect.bisect_right(ts, t0) - 1, 0); tot = 0.0
        for k in range(i, len(ts) - 1):
            x, y = ts[k], ts[k + 1]
            if x >= t1: break
            if y <= t0 or y - x > 5: continue
            lo, hi = max(x, t0), min(y, t1)
            if hi <= lo: continue
            wa = ws[k] + (ws[k+1]-ws[k])*(lo-x)/(y-x); wb = ws[k] + (ws[k+1]-ws[k])*(hi-x)/(y-x); tot += .5*(wa+wb)*(hi-lo)
        return tot
    return joules
def load(runs_path, power_path):
    J = joules_fn(power_path); R = {}
    for l in open(runs_path):
        r = json.loads(l)
        if r["id"] not in Q: continue
        q = Q[r["id"]]
        R.setdefault(r["mode"], {})[r["id"]] = dict(ok=float(is_correct(r["text"], q["answers"], q.get("match_mode", "any"))), E=J(r["t_start"], r["t_end"]),
            tok=r["n_tokens"], stop=float(r["end_reason"] in STOP), wall=r["wall_seconds"], ovh=r.get("check_overhead_seconds", 0.0), chk=r.get("boundary_checks", 0))
    return R
def arr(R, mode, ids, key): return np.array([R[mode][i][key] for i in ids], float)
ref = {k: load(f"{a.ref}/run{k}_runs.jsonl", f"{a.ref}/run{k}_power.csv") for k in "ABCD"}
typ = np.array([Q[i]["type"] for i in IDS])
def refarr(k, mode, key): return arr(ref[k], mode, IDS, key)
full_ref = {key: (refarr("A", "full", key) + refarr("D", "full", key)) / 2 for key in ("ok", "E", "tok")}
okA_full = refarr("A", "full", "ok")      # correct at full length (the answers are the same in A and D: greedy)
# curve anchors (accuracy, energy, per question)
probe_pts = [((refarr("C", "controller", "ok") + refarr("D", "controller", "ok")) / 2, (refarr("C", "controller", "E") + refarr("D", "controller", "E")) / 2),
             (refarr("B", "controller", "ok"), refarr("B", "controller", "E")), (refarr("A", "controller", "ok"), refarr("A", "controller", "E")), (full_ref["ok"], full_ref["E"])]
limit_pts = [(refarr(k, "cap", "ok"), refarr(k, "cap", "E")) for k in "DCBA"] + [(full_ref["ok"], full_ref["E"])]
def curve_at(pts, ix, e):
    xs = np.array([p[1][ix].mean() for p in pts]); ys = np.array([p[0][ix].mean() for p in pts]); o = np.argsort(xs); xs, ys = xs[o], ys[o]
    if e < xs[0] or e > xs[-1]: return float("nan")
    return float(np.interp(e, xs, ys))
rng = np.random.default_rng(1); out = {}
def boot_gap(ix_all, acc, E, pts):
    n = len(ix_all); g0 = 100 * (curve_at(pts, ix_all, E[ix_all].mean()) - acc[ix_all].mean())
    if not np.isfinite(g0): return g0, float("nan"), float("nan")
    gs = []
    for _ in range(a.boot):
        ix = ix_all[rng.integers(0, n, n)]; g = 100 * (curve_at(pts, ix, E[ix].mean()) - acc[ix].mean())
        if np.isfinite(g): gs.append(g)
    return g0, *np.percentile(gs, [2.5, 97.5])
def summary(name, R, mode, has_ref_answers=True, gaps=True):
    ids = [i for i in IDS if i in R[mode] and np.isfinite(R[mode][i]["E"])]
    ix = np.array([IDS.index(i) for i in ids]); ok = arr(R, mode, ids, "ok"); E = arr(R, mode, ids, "E")
    tok = arr(R, mode, ids, "tok"); st = arr(R, mode, ids, "stop")
    print(f"\n== {name} [{mode}]: {len(ids)} questions ==")
    row = lambda lab, m: f"  {lab:<10} acc {100*ok[m].mean():5.1f}%  {E[m].mean():6.1f} J/q  {tok[m].mean():5.0f} tokens  stopped {100*st[m].mean():4.0f}%  n={int(m.sum())}"
    for lab, m in (("all", np.ones(len(ids), bool)), ("factual", typ[ix] == "factual"), ("explain", typ[ix] == "explain")): print(row(lab, m))
    d = dict(n=len(ids), acc=100*ok.mean(), J=E.mean(), tok=tok.mean(), stopped=100*st.mean(),
             acc_factual=100*ok[typ[ix] == "factual"].mean(), acc_explain=100*ok[typ[ix] == "explain"].mean(), J_explain=E[typ[ix] == "explain"].mean(), J_factual=E[typ[ix] == "factual"].mean())
    # versus no stopping (runs A and D average)
    n = len(ids); bi = rng.integers(0, n, size=(a.boot, n))
    da = ok - full_ref["ok"][ix]; er = E[bi].sum(1) / full_ref["E"][ix][bi].sum(1)
    print(f"  vs no stopping: accuracy {100*da.mean():+.1f} pp ({100*np.percentile(da[bi].mean(1), 2.5):+.1f} to {100*np.percentile(da[bi].mean(1), 97.5):+.1f}); energy ratio {E.sum()/full_ref['E'][ix].sum():.3f} ({np.percentile(er, 2.5):.3f} to {np.percentile(er, 97.5):.3f}); tokens {100*tok.sum()/full_ref['tok'][ix].sum():.0f}% of no stopping")
    d.update(dacc=100*da.mean(), energy_ratio=E.sum()/full_ref["E"][ix].sum(), tok_share=100*tok.sum()/full_ref["tok"][ix].sum())
    if has_ref_answers:
        use = okA_full[ix] == 1; ret = ok[use].mean() * 100
        print(f"  retention (correct at full length and still correct): {ret:.1f}% of {int(use.sum())} answers"); d["retention"] = ret
    # equal-energy gaps need full-length arrays aligned to IDS
    okF = np.full(len(IDS), np.nan); EF = np.full(len(IDS), np.nan); okF[ix] = ok; EF[ix] = E
    for lab, m in (((("probe curve", probe_pts), ("single-limit curve", limit_pts)) if gaps else ())):
        g, lo, hi = boot_gap(ix, okF, EF, m)
        msg = "outside the energy range of the curve" if not np.isfinite(g) else f"{g:+.2f} points (95% CI {lo:+.2f} to {hi:+.2f})"
        print(f"  {lab} minus this run at equal energy ({E.mean():.1f} J): {msg}"); d["gap_" + lab.split()[0]] = [g, lo, hi]
    out[name + "|" + mode] = d
# ---- low-energy comparison runs (Amendment 3): extra points of the single-limit curve and of the learned stopper's curve ----
def aligned(R, mode):
    if not all(i in R[mode] and np.isfinite(R[mode][i]["E"]) for i in IDS): return None
    return arr(R, mode, IDS, "ok"), arr(R, mode, IDS, "E")
LO = (("lo_cap60", limit_pts), ("lo_cap100", limit_pts), ("lo_probe05", probe_pts))
for name, pts in LO:
    p_ = f"{a.dir}/{name}_runs.jsonl"
    if os.path.exists(p_):
        R_ = load(p_, f"{a.dir}/{name}_power.csv"); al = aligned(R_, next(iter(R_)))
        if al is not None: pts.append(al)
# ---- the new runs, in a fixed order ----
order = ["conc1", "conc2", "lo_cap60", "lo_cap100", "lo_probe05", "ent0", "ent1", "ent2", "ent3", "ent4", "tcap98", "tcap96", "tcap94", "tcap92"]
for name in order:
    p = f"{a.dir}/{name}_runs.jsonl"
    if not os.path.exists(p): continue
    R = load(p, f"{a.dir}/{name}_power.csv"); mode = next(iter(R)); summary(name, R, mode, has_ref_answers=not name.startswith("conc"), gaps=not name.startswith("lo_"))
# ---- drift checks: first 40 questions, no stopping, against runs A and D ----
for name in ("drift0", "drift1"):
    p = f"{a.dir}/{name}_runs.jsonl"
    if not os.path.exists(p): continue
    R = load(p, f"{a.dir}/{name}_power.csv")["full"]; ids = [i for i in IDS if i in R and np.isfinite(R[i]["E"])]; ix = np.array([IDS.index(i) for i in ids])
    e_new = np.mean([R[i]["E"] for i in ids]); e_ref = full_ref["E"][ix].mean(); w_new = np.mean([R[i]["wall"] for i in ids])
    print(f"\n== {name}: {len(ids)} questions, no stopping: {e_new:.1f} J/q now vs {e_ref:.1f} J/q in runs A and D (ratio {e_new/e_ref:.3f}); same answers as before: {np.mean([R[i]['ok'] for i in ids]) == full_ref['ok'][ix].mean()}")
    out[name] = dict(J_new=e_new, J_ref=e_ref, ratio=e_new / e_ref, n=len(ids))
# ---- other quantization levels: full / controller / cap of each run, same probe, settings of run C ----
for name in ("q8_0", "q3_k_m"):
    p = f"{a.dir}/{name}_runs.jsonl"
    if not os.path.exists(p): continue
    R = load(p, f"{a.dir}/{name}_power.csv"); ids = [i for i in IDS if all(i in R[m] and np.isfinite(R[m][i]["E"]) for m in R)]; ix = np.array([IDS.index(i) for i in ids])
    print(f"\n== quantization {name}: {len(ids)} questions in all modes ==")
    n = len(ids); bi = rng.integers(0, n, size=(a.boot, n)); fo = arr(R, "full", ids, "ok"); fE = arr(R, "full", ids, "E")
    for m in R:
        ok = arr(R, m, ids, "ok"); E = arr(R, m, ids, "E"); tok = arr(R, m, ids, "tok"); st = arr(R, m, ids, "stop")
        line = f"  {m:<11} acc {100*ok.mean():5.1f}%  {E.mean():6.1f} J/q  {tok.mean():5.0f} tokens  stopped {100*st.mean():4.0f}%"
        d = dict(acc=100*ok.mean(), J=E.mean(), tok=tok.mean(), stopped=100*st.mean())
        if m != "full":
            da = ok - fo; ci = np.percentile(da[bi].mean(1), [2.5, 97.5]); er = E[bi].sum(1) / fE[bi].sum(1); ce = np.percentile(er, [2.5, 97.5])
            use = fo == 1; ret = 100 * ok[use].mean()
            line += f"\n      vs full: accuracy {100*da.mean():+.1f} pp ({100*ci[0]:+.1f} to {100*ci[1]:+.1f}); energy ratio {E.sum()/fE.sum():.3f} ({ce[0]:.3f} to {ce[1]:.3f}); retention {ret:.1f}% of {int(use.sum())}"
            d.update(dacc=100*da.mean(), energy_ratio=E.sum()/fE.sum(), retention=ret)
            if m == "controller":
                ovh = sum(R[m][i]["ovh"] for i in ids); wall = sum(R[m][i]["wall"] for i in ids); chk = sum(R[m][i]["chk"] for i in ids)
                line += f"\n      checks: {chk}, {100*ovh/wall:.2f}% of running time, {ovh/max(chk,1):.3f} s per check"; d.update(check_share=100*ovh/wall, check_s=ovh/max(chk, 1))
        print(line); out[f"{name}|{m}"] = d
# Q4_K_M reference row (runs A and D no stopping; run C controller and limit 300)
for lab, key in (("controller (0.99)", "controller"), ("cap (300)", "cap")):
    ok = refarr("C", key, "ok"); E = refarr("C", key, "E"); print(f"\nQ4_K_M reference, run C {lab}: acc {100*ok.mean():.1f}%, {E.mean():.1f} J/q; no stopping {100*full_ref['ok'].mean():.1f}%, {full_ref['E'].mean():.1f} J/q")
if a.json: json.dump(out, open(a.json, "w"), indent=1, default=float)
