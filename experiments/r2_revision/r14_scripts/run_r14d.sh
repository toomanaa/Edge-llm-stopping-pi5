#!/bin/bash
# Low-energy comparison runs (Amendment 3). Waits for "PART C DONE" in out/r14b_master.log AND for the file ~/e1/GO_LO
# (create it with `touch ~/e1/GO_LO` only after Amendment 3 is on GitHub).
#   nohup bash ~/e1/run_r14d.sh > ~/e1/out/r14d_master.log 2>&1 &
cd ~/e1 || exit 1
source ~/e1/run_r14.sh --source-only
echo "$(date) waiting for part C and for GO_LO"
while ! grep -q "PART C DONE" out/r14b_master.log 2>/dev/null || [ ! -f GO_LO ]; do sleep 60; done
echo "$(date) starting low-energy runs"
run_one lo_cap60   --modes cap --cap-tokens 60
run_one lo_cap100  --modes cap --cap-tokens 100
run_one lo_probe05 --modes controller --threshold 0.5
echo "$(date) LOW RUNS DONE"
