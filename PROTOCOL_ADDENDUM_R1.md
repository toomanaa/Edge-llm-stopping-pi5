# Protocol addendum for the second review round (written 30 December 2026, before any of these device runs)

This addendum covers Reviewer 1, points 1 (other quantization levels) and 4 (other lightweight alternatives).
It follows the same rules as `PROTOCOL.md`: the settings are fixed here, before any held-out result of these runs exists;
every run is done once; no setting is changed or rerun after its results are seen; all runs are reported.

## Where the settings come from
Only the 180-answer training pool (71 topics, none of them in the 299 held-out or 39 development questions) and the stored
answers were used. `src/analysis/select_r14_settings.py` reproduces the choices; its output is in
`experiments/r2_revision/r14_selection_output.txt`. As a check, the script first reproduces the single token limits of the main
runs (400, 350, 300, 250 for the 98, 96, 94, 92 percent levels). The retention targets are the same four levels as before:
the share of answers that are correct at full length and stay correct after stopping.

## A. Alternatives to the learned stopper (Reviewer 1, point 4)
All on the 299 held-out questions (the file `data/qa_v2_heldout300.jsonl` of the repository, which has 299 lines: 139 factual and 160 explanation; on the Pi it is named `qa_v2_heldout299.jsonl`), Raspberry Pi 5, same model file, llama.cpp build, 20 Hz power logger and
temperature log as the main runs. Run scripts: `experiments/r2_revision/r14_scripts/` (`run_r14.sh`, `run_r11.sh`, `selftest_r14.py`). Controller: `src/controller/sp_controller_r14.cpp` (modes `full`, `controller` and `cap` unchanged; new modes `entropy` and `cap_task`; new options `--system` and `--user-suffix`).

### A1. Concise prompting (no stopping)
Two wordings, both run, none chosen afterwards:
- W1, system prompt: `You are a helpful assistant. Answer the user's question clearly and correctly. Keep your answer short.`
- W2, text added after each question: ` Answer in at most two sentences.`
Mode `full`, up to 800 tokens, greedy.

### A2. Task-dependent token limits
One limit for factual questions and one for explanation questions (the `type` field of the data file). The limit of each type is the
setting with the fewest tokens that keeps at least R percent of that type's pool answers (candidates as in `PROTOCOL.md`).
The stop rule is the one of the token limit: stop at the first sentence end after the limit.

| Level | Factual limit | Explanation limit |
|---|---|---|
| 98% | 60 | 400 |
| 96% | 40 | 350 |
| 94% | 40 | 300 |
| 92% | 40 | 250 |

### A3. Entropy-based stopping with measured energy
At every 2nd sentence end (as for the probe), the controller stops if the entropy of the 5 most likely next tokens, at the token that
carries the sentence end, is below H. Entropy is in natural logarithms; the probabilities come from the softmax over the whole vocabulary
and are not renormalised (the same definition as the stored `entropy_topk` used for the replays). No second forward pass is needed.
H for each level is the threshold that uses the fewest tokens while keeping at least R percent on the pool (the candidate thresholds are listed in `select_r14_settings.py`):

| Level | H |
|---|---|
| 98% | 0.00002 |
| 96% | 0.0001 |
| 94% | 0.0001 (same as 96%, one run) |
| 92% | 0.0002 |
| extra | 0.005 |
| extra | 0.02 |

The two extra thresholds were added from the pool sweep (where the entropy rule uses about 56% and 46% of the tokens) so that the entropy curve
covers the same energy range as the learned stopper. They were not chosen from held-out data.
Known difference: the stored entropy values used for the choice belong to the token nearest to each sentence end (found by character position);
the controller uses the exact token. The thresholds are not adjusted for this.

### Runs and order (estimated Pi time; the real times may differ by about 20%)
| Name | What | Est. minutes |
|---|---|---|
| drift0 | first 40 questions, `full` (drift check) | 13 |
| conc1, conc2 | concise prompting W1, W2 | 60 |
| ent1, ent2, ent3, ent4 | entropy H = 0.0001, 0.0002, 0.005, 0.02 | 256 |
| tcap98, tcap96, tcap94, tcap92 | task-dependent limits | 268 |
| ent0 | entropy H = 0.00002 (98% level) | 89 |
| drift1 | first 40 questions, `full` again | 13 |

Energy reference for no stopping: 137.6 J per question and 76.6% accuracy (runs A and D of the main experiment).
The drift checks repeat the first 40 questions of that reference at the start and at the end of the session; their energy is compared with the same 40 questions in runs A and D.
No correction is applied to the energies; any difference is reported next to the results.

## B. Other quantization levels (Reviewer 1, point 1)
- Models: Llama-3.2-1B-Instruct in Q8_0 and in Q3_K_M (same base model, llama.cpp quantization, one source for both files; file name, size and SHA-256 are recorded in the results README).
  The existing Q4_K_M runs are the third level.
- The learned stopper is **not retrained**: it is the probe trained on the Q4_K_M hidden states (`probe_topic.txt`), so the test also shows whether the probe survives a change of quantization.
- Settings are those of run C (the 94% level): threshold 0.99, check every 2nd sentence end, token limit 300.
- Questions: the same 299. Modes `full` and `controller` for each quantization, one run each; the `cap` mode (limit 300) is added if time allows. Each run repeats `full` back to back, so every quantization has its own no-stopping reference.
- Reported: accuracy and energy without stopping; accuracy, energy and share stopped with the probe; the share of answers that were correct at full length and stayed correct; the time per check.
- Known limit: the probe was trained on Q4_K_M states, so a drop at another level is a result about this probe, not about stopping in general.

## Analysis (fixed before the runs)
- Per run: accuracy, energy per question, tokens, share stopped; factual and explanation questions separately. Energy is the power integrated over the question's own start and end (as in `analyze_revision_runs.py`).
- Differences with 95% bootstrap intervals over questions (paired).
- Comparison at equal energy: the accuracy of each alternative minus the accuracy of the learned stopper's curve (A to D, linear interpolation) at the same energy, and minus the single token-limit curve; 95% intervals by bootstrap over questions, as in `equal_energy_gaps.txt`.
- A difference whose interval includes zero is called "no difference detected", never equivalence.
- All runs are reported, whatever they show. If a run fails (crash, throttling, power loss) it is rerun with the same settings and both attempts are kept in the repository.
- Exploratory and labelled as such: a replay of the entropy rule over all thresholds using the entropies the controller recorded at every sentence end during the device runs.
