#!/usr/bin/env python3
"""Speed, CPU and memory profile of the model on the Pi, through a running llama-server (port 8089).
Measures, for two prompt lengths (about 40 and 130 tokens) and 128 generated tokens, with 8 repeats each:
  - time to first token (prompt processing time), time per output token, tokens per second (the server's own timings)
  - CPU use of the server process (percent of one core; 400 = all four cores busy)
  - peak and current resident memory of the server process (VmHWM, VmRSS)
Start the server first:  ./llama.cpp/build/bin/llama-server -m models/llama-3.2-1b-instruct-q4_k_m.gguf -t 4 -c 2048 --port 8089"""
import json, os, subprocess, time, urllib.request, statistics as st
URL = "http://127.0.0.1:8089/completion"
pid = int(subprocess.check_output(["pgrep", "-n", "llama-server"]).split()[0])
tck = os.sysconf("SC_CLK_TCK")
def cpu_seconds():
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / tck
def status(key):
    for l in open(f"/proc/{pid}/status"):
        if l.startswith(key): return int(l.split()[1]) / 1024.0   # MiB
def temp():
    try: return subprocess.check_output(["vcgencmd", "measure_temp"], text=True).strip()
    except Exception: return ""
def ask(prompt, n=128):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": False, "ignore_eos": True}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())
base = "Explain in a few clear sentences why the sky looks blue during the day and red at sunset. "
prompts = {"short": base, "long": base * 4 + "Then compare it with the colour of the sea."}
ask(base, 16)  # warm-up
rows = []; t0 = time.time(); c0 = cpu_seconds()
for name, p in prompts.items():
    for k in range(8):
        r = ask(p); t = r["timings"]
        rows.append(dict(prompt=name, prompt_tokens=t["prompt_n"], ttft_ms=t["prompt_ms"], prompt_tok_s=t["prompt_per_second"],
                         out_tokens=t["predicted_n"], ms_per_token=t["predicted_per_token_ms"], tok_s=t["predicted_per_second"], temp=temp()))
        time.sleep(2)
wall = time.time() - t0; cpu = cpu_seconds() - c0
res = dict(cpu_percent_of_one_core=100 * cpu / wall, vm_peak_MiB=status("VmHWM"), vm_now_MiB=status("VmRSS"), rows=rows)
json.dump(res, open("out/profile.json", "w"), indent=1)
def ms(v): return f"{st.mean(v):.2f} +/- {st.stdev(v):.2f}"
for name in prompts:
    x = [r for r in rows if r["prompt"] == name]
    print(f"{name}: prompt {x[0]['prompt_tokens']} tokens | time to first token {ms([r['ttft_ms'] for r in x])} ms | "
          f"prompt speed {ms([r['prompt_tok_s'] for r in x])} tok/s | time per output token {ms([r['ms_per_token'] for r in x])} ms | "
          f"output speed {ms([r['tok_s'] for r in x])} tok/s")
print(f"CPU use of the server: {res['cpu_percent_of_one_core']:.0f}% of one core (400% = all four cores)")
print(f"memory of the server: peak {res['vm_peak_MiB']:.0f} MiB, now {res['vm_now_MiB']:.0f} MiB")
print("last temperature:", rows[-1]["temp"])
