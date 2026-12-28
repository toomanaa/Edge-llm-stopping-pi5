# Protocol for the revision experiments (written 27 December 2026, before the device results)

## Goal
Measure on the Raspberry Pi 5 how output-side stopping and a fixed token limit trade energy against quality at several
prespecified quality levels, using the same probe for the offline signal test and for the device runs.

## Probe
- `probe/probe_weights_topic.npz` / `probe_topic.txt`, trained by `src/probe/train_probe_topic.py`.
- Training pool: 180 answers (71 topics). No topic of the 299 held-out questions or the 39 development questions is in the pool.
- Output of the training run: `probe/train_topic_output.txt`.

## Choice rule (fixed before any held-out result was looked at)
- The pool is split into 5 folds by topic. Each fold is scored by a probe trained on the other four.
- For each retention target R in {98, 96, 94, 92}% (share of answers correct at full length that stay correct after stopping),
  the probe threshold and the token limit are each the setting that uses the fewest tokens while keeping at least R%
  on the out-of-fold pool answers.
- Candidate thresholds: 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995.
- Candidate token limits: 40, 60, 80, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 500, 600, 800.

## Chosen settings
| Run | Target | Probe threshold | Token limit | Modes |
|---|---|---|---|---|
| A | 98% | 0.999 | 400 | full, controller, cap |
| B | 96% | 0.995 | 350 | controller, cap |
| C | 94% | 0.99 | 300 | controller, cap |
| D | 92% | 0.99 | 250 | full, controller, cap |

## Device runs
- Questions: the 299 held-out questions (`data/qa_v2_heldout300.jsonl`), each setting run once. No setting is changed or rerun after the results are seen.
- Same Pi 5, model (Llama-3.2-1B-Instruct Q4_K_M), llama.cpp build, 20 Hz power logger and temperature log as the earlier runs.
- Check every 2nd sentence end; stop at EOS or 800 tokens; greedy decoding.
- Full runs in A and D are a drift check: the two should agree.

## Analysis
- Energy per question, accuracy, and paired differences (probe vs token limit, each vs no stopping) with 95% bootstrap intervals over questions.
- Factual and explanation questions are reported separately.
- A difference whose interval includes zero is reported as "no difference detected", with the interval. It is not called equivalence.
- Results are reported for all four runs, whatever they show.

## Known limits
- Accuracy is scored by the automatic keyword checker. A blinded human reading of a sample of explanation answers is a separate step (see the human assessment protocol).
- One model, one quantization, one device in the main runs.
