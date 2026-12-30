#!/bin/bash
# Reviewer 1.1 runs: other quantization levels, same probe (not retrained), settings of run C (threshold 0.99, limit 300).
# Start after the two model files are in ~/e1/models/ :
#   nohup bash ~/e1/run_r11.sh > ~/e1/out/r11_master.log 2>&1 &
# Pass "withcap" as the first argument to also run the token-limit mode (adds about 2.7 hours).
cd ~/e1 || exit 1
source ~/e1/run_r14.sh --source-only
MODES=full,controller
[ "$1" = "withcap" ] && MODES=full,controller,cap
MODEL=models/llama-3.2-1b-instruct-q8_0.gguf   run_one q8_0   --modes $MODES --threshold 0.99 --cap-tokens 300
MODEL=models/llama-3.2-1b-instruct-q3_k_m.gguf run_one q3_k_m --modes $MODES --threshold 0.99 --cap-tokens 300
echo "$(date) ALL DONE (R1.1)"
