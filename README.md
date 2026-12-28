# Edge LLM stopping: measured energy of early stopping on a Raspberry Pi 5

Code, data and results for the paper on stopping LLM generation early on edge hardware.
The model is Llama-3.2-1B-Instruct (Q4_K_M) running on llama.cpp. Energy was measured with a power meter on a Raspberry Pi 5; the battery test used a Raspberry Pi 4.

A small probe reads the model's hidden state at sentence ends and decides whether the answer so far is already enough. The controller is written in C++ on top of llama.cpp and checks every second sentence end in a single pass.

## Main results (revised version)

The main results come from four new device runs with a topic-separated probe, at four quality levels fixed in advance.
See `experiments/r2_revision/` (start with its README) and `PROTOCOL.md`.

| What | Result | Where |
|---|---|---|
| Energy saved by the learned stopper on the Pi 5 | 25% to 34% less than no stopping (4 levels); accuracy 76.6% -> 73.6 to 69.9% | `experiments/r2_revision/` |
| Learned stopper against a tuned token limit | at equal energy, accuracy difference within 0.4 points at all levels; no difference detected (intervals include zero) | `experiments/r2_revision/results/` |
| Cost of a stopping check | 2.2 to 2.5% of running time, about 0.12 s per check | `experiments/r2_revision/results/check_share.txt`, `experiments/c2_check_cost/` |
| Headroom of semantic stopping (oracle, automatic checker) | 42.5% of tokens vs 5.6% for the best token limit that loses no accuracy | `experiments/c4_semantic_potential/` |
| Battery test on a Raspberry Pi 4 (earlier probe) | 875 vs 493 answers per charge | `experiments/c5_deployment/battery/` |
| 100 prompts unlike the training data | 42 stopped early; for 31 of these more than half of the words were cut | `experiments/r2_revision/fail_open/` |
| Human reading of answers | protocol in `HUMAN_ASSESSMENT_PROTOCOL.md`; results added after the reading | `src/analysis/human_reading/` |

**First submission.** The folders `c1_energy_savings`, `c3_cap_comparison`, `c5_deployment` (except the battery test) and `fail_open` hold the results of the first
submission (earlier probe `probe_v3`, one token limit of 210 tokens, hotter board). They are kept for the record and are no longer the main results.
The source used for the first-submission main run is `src/controller/sp_controller_main_run.cpp`; `src/controller/DIFF_main_run_vs_final.txt` shows that
`full`, `controller` and `cap` behave the same in the final source and that only the two overhead-measurement modes and timing fields were added.

## Layout

```
data/                 questions (39 dev, 299 held-out, the 1,071-question set), 100 unfamiliar prompts, generated answers, sentence-end index
src/controller/       sp_controller.cpp (single-pass controller; modes full, controller, cap, check_single, check_reencode), probe.hpp
src/probe/            hidden-state extraction, probe training and export
src/common/           answer checker (correctness.py), power logger
src/analysis/         analysis and figure scripts (run from the repo root)
probe/                probe weights (`probe_topic` is the one used in the revised paper; v3 is the first-submission probe) and the output of the training runs
experiments/          one folder per contribution, with raw files and results
environment/          pinned versions and setup notes
docs/                 measurement notes
```

## Reproduce Contribution 1 (no hardware needed)

From the repo root, with Python 3, numpy, scipy, matplotlib and scikit-learn:

```
python3 src/analysis/analyze_runs.py --runs experiments/c1_energy_savings/raw/run300_runs.jsonl \
   --power experiments/c1_energy_savings/raw/run300_power.csv --data data/qa_v2_heldout300.jsonl --correctness src/common
python3 src/analysis/make_fig_c1.py          # table numbers and the figure
python3 src/analysis/c1_integrity_checks.py  # consistency, power-log and temperature checks
```

## Large files

Two kinds of large files are attached to the release `data-v1` of this repository instead of the folders:
- the meter files of the battery test (12 files, about 460 MB)
- `states.f32` (about 80 MB, hidden states of all stored answers). Some analysis scripts (`price_policy.py`, `variants.py`, `shift.py`, `hopeless.py`) read it from the repo root. It can also be regenerated with `src/probe/extract_states.cpp`.

Checksums of the files in this repository are in `SHA256SUMS.txt`. Check them on Linux or macOS with `sha256sum -c SHA256SUMS.txt`. Checksums of the release files are in `SHA256SUMS_meter.txt`, which is attached to the release.

## Model

Llama-3.2-1B-Instruct, Q4_K_M, file `llama-3.2-1b-instruct-q4_k_m.gguf`
SHA-256: `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`

## License
See `LICENSE`.
