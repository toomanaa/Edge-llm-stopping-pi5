#!/bin/bash
# Reviewer 1.4 runs, part A (see PROTOCOL_ADDENDUM_R1.md and its amendment). Start from anywhere:
#   nohup bash ~/e1/run_r14.sh > ~/e1/out/r14_master.log 2>&1 &
# A run that finished leaves out/<name>.done and is skipped if the script is started again.
# A run that did not finish is deleted and done again from the start.
cd ~/e1 || exit 1
mkdir -p out
MODEL=${MODEL:-models/llama-3.2-1b-instruct-q4_k_m.gguf}
DATA=${DATA:-qa_v2_heldout299.jsonl}
BIN=./sp_controller_r14
PROBE=probe_topic.txt
run_one () {
  name=$1; shift
  if [ -f out/${name}.done ]; then echo "$(date) skip $name (already done)"; return; fi
  rm -f out/${name}_runs.jsonl out/${name}_power.csv out/${name}_temp.csv out/${name}_stderr.txt out/${name}_logger.log
  echo "$(date) start $name"
  python3 power_logger.py --out out/${name}_power.csv --hz 20 > out/${name}_logger.log 2>&1 &
  LP=$!
  ( while true; do echo "$(date +%s) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"; sleep 5; done ) > out/${name}_temp.csv 2>&1 &
  TP=$!
  sleep 30
  $BIN --model $MODEL --data $DATA --out out/${name}_runs.jsonl --probe $PROBE --check-every-n 2 "$@" > out/${name}_stderr.txt 2>&1
  rc=$?
  kill $LP $TP 2>/dev/null; wait $LP $TP 2>/dev/null
  echo "$(date) end $name exit=$rc lines=$(wc -l < out/${name}_runs.jsonl)"
  if [ $rc -eq 0 ]; then touch out/${name}.done; else echo "FAILED $name"; fi
  sleep 60
}
if [ "$1" != "--source-only" ]; then
# Part A. The entropy runs (part B) are started later, after the entropy thresholds have been set from the pool run.
DATA=qa_v2_pool180.jsonl run_one pool_ent --modes full --log-entropy
run_one drift0 --modes full --limit 40
run_one conc1  --modes full --system "You are a helpful assistant. Answer the user's question clearly and correctly. Keep your answer short."
run_one conc2  --modes full --user-suffix " Answer in at most two sentences."
run_one tcap98 --modes cap_task --cap-factual 60 --cap-explain 400
run_one tcap96 --modes cap_task --cap-factual 40 --cap-explain 350
run_one tcap94 --modes cap_task --cap-factual 40 --cap-explain 300
run_one tcap92 --modes cap_task --cap-factual 40 --cap-explain 250
echo "$(date) PART A DONE"
fi
