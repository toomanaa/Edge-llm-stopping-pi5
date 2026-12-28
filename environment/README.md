# Environment

- Board: Raspberry Pi 5 (power read with `vcgencmd pmic_read_adc`, logged at 20 Hz by `src/common/power_logger.py`).
- llama.cpp pinned to commit `89e0aa6fd362617d9073e0dafc18e41241521572`
  (download the tarball of that commit; build with cmake, then compile the controller):

```
g++ -O2 -std=c++17 src/controller/sp_controller.cpp -o sp_controller \
  -I llama.cpp/include -I llama.cpp/ggml/include -I llama.cpp/vendor \
  -L llama.cpp/build/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$HOME/e1/llama.cpp/build/bin
```

- Model: `llama-3.2-1b-instruct-q4_k_m.gguf`. SHA-256: `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`; file size 807,694,464 bytes.
- Python: numpy, scipy, scikit-learn, matplotlib (analysis); `python3-sklearn` on the Pi for probe training.
- `setup_pi.sh`: earlier setup script, kept for reference.

## Measured system details (Raspberry Pi 5, used for all main runs)

| Item | Value |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.1, 8 GB RAM, 2 GB swap (not used) |
| CPU | 4 x Cortex-A76 (Armv8.2, NEON with dot-product `asimddp`), up to 2.4 GHz, `ondemand` governor, L2 2 MiB, L3 2 MiB |
| System | Debian GNU/Linux 13 (trixie), kernel 6.18.50+rpt-rpi-2712, aarch64 |
| Runtime | llama.cpp commit `89e0aa6fd362617d9073e0dafc18e41241521572`, CMake build type Release, `GGML_NATIVE=ON`, no extra compiler flags |
| Run settings | 4 threads, context 2048, batch 512, greedy decoding, limit 800 tokens |
| Speed and memory | see `experiments/r2_revision/profile/pi_profile_output.txt` (made with `pi_profile.py` through `llama-server`) |
