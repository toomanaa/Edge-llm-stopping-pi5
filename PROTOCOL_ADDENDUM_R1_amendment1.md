# Amendment 1 to the second-round protocol addendum (30 December 2026, before any held-out run of the alternatives)

## What happened
To check the new controller code, it was run on the first three held-out questions (modes `full`, `cap`, `cap_task`, `entropy` with threshold 0).
One explanation answer had 17 sentence ends. The lowest entropy among them was 0.033. The stored entropy values used to choose the entropy
thresholds (section A3) would predict that about a quarter of sentence ends are below 0.02. Only these entropy values were looked at;
no accuracy or energy of any new run exists yet and no held-out result was used to change a setting.

## Why it matters
The stored values belong to the token nearest to each sentence end, found by character position; the controller uses the exact token.
The two differ, so thresholds chosen from the stored values do not transfer to the device.

## Change
The entropy thresholds of section A3 are set again by the same rule, but on entropies recorded by the controller itself on the 180 pool answers
(run `pool_ent`: mode `full` with `--log-entropy` on `qa_v2_pool180.jsonl`, the pool answers' questions; no held-out question is involved).
- Rule: unchanged (the threshold that uses the fewest tokens while keeping at least R percent of the answers that are correct at full length; checks at every 2nd sentence end).
- Candidate thresholds: 0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2.5.
- If no candidate reaches a target, the run for that level uses the smallest candidate (0.00001) and the target is reported as not reached.
- The two extra thresholds are the candidates whose pool token share is nearest to 56% and 46% (the range covered by the learned stopper).
- Script: `src/analysis/select_r14_entropy.py`; its output and the chosen values will be committed before any entropy run on the held-out questions starts.
The table in section A3 of `PROTOCOL_ADDENDUM_R1.md` is superseded; it stays in the history of the repository.
Sections A1, A2, B and the analysis plan are unchanged.

## Order of the runs
Part A (`run_r14.sh`): `pool_ent`, `drift0`, `conc1`, `conc2`, `tcap98`, `tcap96`, `tcap94`, `tcap92`.
Part B (after the thresholds are committed): the entropy runs and `drift1`.
The controller also records, at every sentence end, the token count and the character offset (`boundary_tokens`, `boundary_offsets`), needed by the script above.
