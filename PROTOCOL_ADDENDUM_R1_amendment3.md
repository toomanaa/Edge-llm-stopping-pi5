# Amendment 3 to the second-round protocol addendum (30 December 2026, before the runs it adds)

## What is known when this is written
Part A has produced the drift check and the two concise-prompting runs (raw files in `r14_raw/`). Nothing else of the new held-out runs is known.
- Drift check (first 40 questions, no stopping): 116.1 J per question now, 116.3 J in runs A and D (ratio 0.998); same answers.
- Concise prompting W1 ("Keep your answer short"): 65.2% accuracy, 36.2 J per question, 58 tokens per answer.
- Concise prompting W2 ("Answer in at most two sentences"): 64.5% accuracy, 32.7 J per question, 51 tokens per answer.

## Why a change is needed
Both concise runs use far less energy (33 to 36 J) than the lowest point of the learned stopper (73 J) or of the single token limit (82 J).
Without points of the same kind at similar energy they cannot be compared at equal energy; the analysis would only say "outside the range".

## Added runs (one run each, the 299 held-out questions, same setup as before)
| Name | Setting | Pool token share | Reason |
|---|---|---|---|
| lo_cap60 | single token limit 60 | 17.3% | lower than both concise runs |
| lo_cap100 | single token limit 100 | 25.7% | higher than both concise runs (they used 23% and 21% of the tokens) |
| lo_probe05 | probe threshold 0.5, check every 2nd sentence end | 27.0% | lowest threshold of the original candidate list |

All three settings are on the candidate lists of `PROTOCOL.md`. They were chosen using only the token share of the concise runs, not any accuracy of a run with these settings, which is not known yet.
The probe's lowest candidate threshold is not low enough to reach the energy of the concise runs; if it stays above them, the comparison with the probe curve is reported as outside its range, and no extrapolation is made.

## Analysis
These three runs are added as extra anchor points of the single-token-limit curve and of the learned stopper's curve. The equal-energy gaps for the concise runs are then computed as in the addendum.
All three runs are reported whatever they show.

## Order (script `r14_scripts/run_r14d.sh`)
After part C (the quantization runs). The script waits for the end of part C and for a signal file that is created after this amendment is on GitHub.
