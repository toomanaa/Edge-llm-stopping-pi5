#!/usr/bin/env python3
"""Build the blinded human-reading material (reviewer 2, comment 2).
Sample: 100 of the 160 explanation questions of the 299 held-out set (fixed seed).
Texts per question: the full answer, the answer after the topic-separated probe stops (threshold 0.99, device run C), and the answer cut by a fixed token limit of 250 (device run D). All texts come from the Pi runs. Duplicate texts are shown once.
Outputs: hr_out/key.json (secret), hr_out/rater_A.html, hr_out/rater_B.html, hr_out/sample_manifest.json
Run from the repo root: python3 make_human_sample.py hr_out RUNS_DIR"""
import json, random, sys, os
from collections import defaultdict
SEED = 20270101; N_SAMPLE = 100; N_SHARED = 30; THR = 0.99; CHECK_EVERY = 2
OUT = sys.argv[1] if len(sys.argv) > 1 else "hr_out"; os.makedirs(OUT, exist_ok=True)
G = {j["id"]: j for j in map(json.loads, open("data/gen_slim.jsonl"))}
held = [json.loads(l) for l in open("data/qa_v2_heldout300.jsonl")]
ex_ids = sorted(h["id"] for h in held if h["type"] == "explain")
rng = random.Random(SEED); sample = sorted(rng.sample(ex_ids, N_SAMPLE))
RUNS = sys.argv[2] if len(sys.argv) > 2 else "runs"   # folder with runC_runs.jsonl and runD_runs.jsonl
def load(f):
    d = {}
    for l in open(f):
        r = json.loads(l); d[(r["id"], r["mode"])] = r["text"].strip()
    return d
RC, RD = load(f"{RUNS}/runC_runs.jsonl"), load(f"{RUNS}/runD_runs.jsonl")
assert all(RC[(i, "controller")] == RD[(i, "controller")] for i in sample), "runs C and D must give the same probe-stopped texts"
T = 250
items = []; manifest = []
for i in sample:
    texts = {"full": RD[(i, "full")], "probe": RC[(i, "controller")], "limit": RD[(i, "cap")]}
    uniq = defaultdict(list)
    for m, t in texts.items(): uniq[t].append(m)
    for t, ms in uniq.items(): items.append({"qid": i, "question": G[i]["question"], "text": t, "methods": ms})
    manifest.append({"qid": i, "n_distinct_texts": len(uniq)})
rng2 = random.Random(SEED + 1); qs = list(sample); rng2.shuffle(qs)
shared = set(qs[:N_SHARED]); rest = qs[N_SHARED:]; A_only = set(rest[: len(rest)//2]); B_only = set(rest[len(rest)//2:])
for n, it in enumerate(items): it["item"] = None
ids = list(range(len(items))); rng2.shuffle(ids)
for n, k in enumerate(ids): items[k]["item"] = f"t{n+1:04d}"
key = {"seed": SEED, "token_limit": T, "threshold": THR, "shared": sorted(shared), "A_only": sorted(A_only), "B_only": sorted(B_only),
       "items": {it["item"]: {"qid": it["qid"], "methods": it["methods"]} for it in items}}
json.dump(key, open(f"{OUT}/key.json", "w"), indent=1); json.dump(manifest, open(f"{OUT}/sample_manifest.json", "w"), indent=1)
TEMPLATE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rater_template.html")).read()
for who, own in (("A", A_only), ("B", B_only)):
    mine = [it for it in items if it["qid"] in shared or it["qid"] in own]
    random.Random(SEED + (7 if who == "A" else 8)).shuffle(mine)
    payload = [{"item": it["item"], "question": it["question"], "text": it["text"]} for it in mine]
    html = TEMPLATE.replace("__RATER__", who).replace("__ITEMS__", json.dumps(payload).replace("</", "<\\/"))
    open(f"{OUT}/rater_{who}.html", "w").write(html); print(f"rater {who}: {len(mine)} texts, {sum(len(x['text'].split()) for x in mine)} words")
print("total distinct texts", len(items))
