#!/usr/bin/env python3
"""Check of the new controller on 3 questions (run from ~/e1 after: ./sp_controller_r14 ... --out out/selftest_runs.jsonl).
Expected: entropy mode with threshold 0 never stops and gives the same text as full; cap_task with equal limits gives the same text as cap."""
import json, sys
rows = [json.loads(l) for l in open("out/selftest_runs.jsonl")]
by = {}
for r in rows: by.setdefault(r["id"], {})[r["mode"]] = r
ok = True
for i, m in by.items():
    t = m["full"]["type"]
    e1 = m["entropy"]["text"] == m["full"]["text"]; e2 = m["cap_task"]["text"] == m["cap"]["text"]
    ents = m["entropy"]["ent_at_boundaries"]
    ok &= len(ents) == len(m["entropy"]["boundary_tokens"]) == len(m["entropy"]["boundary_offsets"])
    print(f"{i} ({t}): tokens full {m['full']['n_tokens']}, entropy-mode text same as full: {e1}, cap_task same as cap: {e2}, "
          f"sentence ends logged {len(ents)}" + (f", entropy min {min(ents):.5f} max {max(ents):.3f}" if ents else ""))
    ok &= e1 and e2 and m["entropy"]["stopped"] is False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
