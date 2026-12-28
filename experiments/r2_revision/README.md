# Revision experiments: four quality levels, topic-separated probe

Paper: Sections 3.4, 6.3, 6.4 and the token-limit, deployment and unfamiliar-prompt sections of the revised version.
The protocol was written before the runs: see `PROTOCOL.md` in the repository root.
These runs replace the first-submission energy results in `experiments/c1_energy_savings/`, which are kept for the record
(they used an earlier probe, `probe_v3`, one token limit of 210 tokens, and a board that was hotter than in these runs).

## What was done
- **Probe.** One probe, trained once on 180 answers from 71 topics (2,430 sentence ends). No topic appears in any evaluation question.
  `src/probe/train_probe_topic.py` has the written rule; the output is in `probe/train_topic_output.txt`; the file read by the controller is `probe/probe_topic.txt`.
- **Quality levels (fixed before any held-out result).** For each level R in 98, 96, 94, 92 percent, the cheapest threshold and the cheapest
  token limit that keep at least R percent of the answers that are correct at full length (topic-grouped 5-fold, out-of-fold scores):
  98: threshold 0.999 / limit 400; 96: 0.995 / 350; 94: 0.99 / 300; 92: 0.99 / 250.
- **Device runs.** Raspberry Pi 5, 299 held-out questions, modes `full`, `controller` and `cap`, back to back, power logged at 20 Hz.
  Run A = 98% level, B = 96%, C = 94%, D = 92%. Each run repeats `full`, so A and D give two no-stopping measurements (136.7 and 138.6 J per question; the average, 137.6 J, is the reference).
  Controller: `src/controller/sp_controller.cpp` (built as `sp_controller_c2`).
- **Run A file.** The file on the Pi that run A used contained one extra question that had been removed from the question set. Its three lines (and its line in `runA_stderr.txt`) were deleted. All analyses use the 299 questions.
- All temperatures stayed below 81 C and every throttle reading was 0x0 (`run*_temp.csv`).

## Command used on the Pi (from `~/e1`), shown for run D
```
nohup ./sp_controller_c2 --model models/llama-3.2-1b-instruct-q4_k_m.gguf --data qa_v2_heldout300.jsonl --out out/runD_runs.jsonl \
  --modes full,controller,cap --threshold 0.99 --check-every-n 2 --cap-tokens 250 --probe probe_topic.txt > out/runD_stderr.txt 2>&1 &
```
The other runs differ only in `--threshold` and `--cap-tokens` (see the levels above) and the output names.

## Files
- `raw/`: `run{A,B,C,D}_runs.jsonl` (one line per question and mode), `_power.csv`, `_temp.csv`, `_logger.log`, `_stderr.txt`.
- `results/`: `run*_analysis.txt` and `run*_numbers.json` (accuracy and energy per run, by question type, paired bootstrap), `equal_energy_gaps.txt` and
  `fig_energy_accuracy.{pdf,png}` (accuracy against energy; gaps at equal energy), `replay_curves_output.txt` and `fig_c3_curves.{pdf,png}`
  (replay of stored answers over the whole range of settings; needs `states.f32` from the release), `check_share.txt` (share of running time spent in checks).
- `fail_open/`: the 100 unfamiliar prompts run again with the new probe (threshold 0.99): `fo_runs.jsonl`, output and figure.

## Reproduce (no hardware needed; from the repository root)
```
for L in A B C D; do python3 src/analysis/analyze_revision_runs.py --runs experiments/r2_revision/raw/run${L}_runs.jsonl \
   --power experiments/r2_revision/raw/run${L}_power.csv --label $L; done
python3 src/analysis/revision_curves.py --dir experiments/r2_revision/raw --out experiments/r2_revision/results/fig_energy_accuracy
python3 src/analysis/replay_curves.py --out experiments/r2_revision/results/fig_c3_curves --probe probe/probe_weights_topic.npz   # needs states.f32 in the root
python3 src/analysis/check_share.py experiments/r2_revision/raw/run{A,B,C,D}_runs.jsonl
python3 src/analysis/failopen_analysis.py --runs experiments/r2_revision/fail_open/fo_runs.jsonl --prompts data/failopen_prompts.jsonl \
   --indomain experiments/r2_revision/raw/runC_runs.jsonl --outdir experiments/r2_revision/fail_open
```

## What the numbers say (299 held-out questions)
No stopping: 76.6% correct, 137.6 J per question. Learned stopper: 73.6, 70.9, 69.9, 69.9% at 89.6, 78.9, 73.3, 73.8 J. Token limit: 75.6, 74.9, 73.9, 71.9% at 115.7, 107.0, 94.5, 82.3 J.
At equal energy the accuracy difference (learned stopper minus token limit) is -0.2, 0.0, -0.3 and -0.4 points, and every 95% interval includes zero.
That is no detected difference, not proof of equivalence.

## Human reading of answers
`HUMAN_ASSESSMENT_PROTOCOL.md` (repository root) describes the blinded reading by two raters. `src/analysis/human_reading/` has the sampling script and the page template.
The key that links texts to methods, the ratings and the analysis are added after both raters have finished.

## Added for the second review round
- `profile/`: speed and memory of the model on the Pi 5 (`pi_profile.py`, its printed output).
- `results/metrics_table.{txt,tex}`: tokens, time, tokens per second, energy per token and energy-delay product for all runs (`src/analysis/metrics_table.py`).
