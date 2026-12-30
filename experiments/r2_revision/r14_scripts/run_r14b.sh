#!/bin/bash
# Part B (entropy runs, thresholds from the pool run) and part C (Reviewer 1.1: other quantization levels).
# Start it while part A is still running; it waits for the line "PART A DONE" in out/r14_master.log AND for the file ~/e1/GO_PART_B
# (create that file with `touch ~/e1/GO_PART_B` only after the settings have been pushed to GitHub).
#   nohup bash ~/e1/run_r14b.sh > ~/e1/out/r14b_master.log 2>&1 &
cd ~/e1 || exit 1
source ~/e1/run_r14.sh --source-only
echo "$(date) waiting for part A and for GO_PART_B"
while ! grep -q "PART A DONE" out/r14_master.log 2>/dev/null || [ ! -f GO_PART_B ]; do sleep 60; done
echo "$(date) starting part B"
run_one ent2   --modes entropy --entropy-threshold 0.1
run_one ent3   --modes entropy --entropy-threshold 0.2
run_one ent1   --modes entropy --entropy-threshold 0.05
run_one ent4   --modes entropy --entropy-threshold 0.5
run_one ent0   --modes entropy --entropy-threshold 0.02
run_one drift1 --modes full --limit 40
echo "$(date) PART B DONE"
# Part C: same probe (not retrained), settings of run C (threshold 0.99, limit 300), modes full, controller and cap
MODEL=models/llama-3.2-1b-instruct-q8_0.gguf   run_one q8_0   --modes full,controller,cap --threshold 0.99 --cap-tokens 300
MODEL=models/llama-3.2-1b-instruct-q3_k_m.gguf run_one q3_k_m --modes full,controller,cap --threshold 0.99 --cap-tokens 300
echo "$(date) PART C DONE"
