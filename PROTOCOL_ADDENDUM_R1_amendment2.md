# Amendment 2 to the second-round protocol addendum (30 December 2026, before any entropy run on the held-out questions)

## Entropy thresholds
The pool run (`pool_ent`: mode `full` with `--log-entropy` on the 180 pool questions, `r14_raw/pool_ent_runs.jsonl`) is finished.
- The device answers are identical to the stored answers (180 of 180), so the pool and its labels are the same as before.
- The controller recorded 2,430 sentence ends. Entropy at sentence ends: median 0.73; 3.5% are below 0.02 and none are below 0.0001
  (the stored values used before suggested 7.4% below 0.0001 and 27% below 0.02, so the earlier thresholds would have stopped almost nothing).
- The rule of Amendment 1 was applied by `src/analysis/select_r14_entropy.py` (output: `r14_entropy_selection_output.txt`, values: `r14_entropy_settings.json`):

| Level | H | Pool retention | Pool token share |
|---|---|---|---|
| 98% | 0.02 | 98.3% | 91.1% |
| 96% | 0.05 | 97.8% | 82.3% |
| 94% | 0.05 (same as 96%, one run) | 97.8% | 82.3% |
| 92% | 0.1 | 93.9% | 73.0% |
| extra, nearest to 56% of tokens | 0.2 | 88.9% | 61.4% |
| extra, nearest to 46% of tokens | 0.5 | 76.7% | 40.5% |

The candidate list is coarse, so the two extra thresholds end up at 61% and 41% of the tokens; the rule is applied as written.

## Run order (script `r14_scripts/run_r14b.sh`)
Part B: entropy runs with H = 0.1, 0.2, 0.05, 0.5, 0.02 (in that order), then the second drift check (`drift1`).
Part C (Reviewer 1.1, after part B): Q8_0 and Q3_K_M, each with modes `full`, `controller` and `cap`, threshold 0.99 and limit 300 (the settings of run C), the probe not retrained.
The `cap` mode, which was optional in the first addendum, is included because the time allows it.
The script waits for the end of part A and for a file that is created only after these settings are on GitHub.

## Analysis script
`src/analysis/analyze_r14.py` (accuracy, energy, tokens, share stopped, answers kept, equal-energy gaps against the learned stopper's curve and the single-limit curve, drift checks, quantization runs, check cost) is committed before any of these results exist. It was tested on copies of runs A to D.
