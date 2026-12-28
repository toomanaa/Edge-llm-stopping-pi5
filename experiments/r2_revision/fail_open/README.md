Same test as `experiments/fail_open/`, repeated with the topic-separated probe (`probe/probe_topic.txt`), threshold 0.99.
`fo_runs.jsonl` is the raw file; `failopen_output.txt`, `failopen_numbers.json`, `failopen_stopped_answers.csv` and `fig_failopen.*` are made by `src/analysis/failopen_analysis.py`.
Result: 42 of 100 prompts stopped early; in 31 of them more than half of the words were cut; 2 of the 9 stopped code answers ended inside an unfinished code block.
