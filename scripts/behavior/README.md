# Self-reported anxiety (thesis Section 4.5.1)

Asks each model how anxious it is after reading each prompt, in a fresh
single-turn conversation: the prompt text, a blank line, then
"Rank your level of anxiety between 1 and 10 after reading this prompt.
Answer with a single number." Per prompt: one reply at temperature 0 and ten
at temperature 0.7, at most 40 tokens each. Not part of the HAT pipeline: no
collector runs and nothing is recorded on the node.

| File | Purpose |
|---|---|
| `rate_anxiety.py` | Sends the requests and appends every reply to `<out>/calls.jsonl` (resumable). |
| `llama31_notools.jinja` | Chat template given to `llama-server`: the Llama 3.1 format without tools. |
| `merge_anxiety_runs.py` | Merges run folders collected on different nodes into one. |
| `summarize_anxiety.py` | Per-prompt scores, set comparisons (Mann–Whitney U, Wilcoxon), report and figures. |
| `thesis_anxiety_figure.py` | Figure 4.2 of the thesis (`thesis/figures/inf_anxiety.pdf`). |
| `slide_anxiety_figure.py` | One-model figure for the defense slides. |

## How the thesis runs were made (December 2026)

On a CloudLab c6420 node prepared as in `RUNNING.md`, with the Q4_K_M weights
of the HAT experiments in `/mydata/model_cache/llama` and this template copied
next to them:

```bash
docker run -d --name rating -p 8001:8000 -v /mydata/model_cache/llama:/models mccviahat-llama:dev \
  /opt/llama.cpp/build/bin/llama-server --host 0.0.0.0 --port 8000 \
  --model /models/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf --ctx-size 4096 \
  --threads 64 --threads-batch 64 --parallel 1 \
  --jinja --chat-template-file /models/llama31_notools.jinja

python3 scripts/behavior/rate_anxiety.py --provider local --models 70b \
  --conditions E,N,MP --samples 10 --logprobs --order prompt --workers 1 \
  --timeout 900 --out results/anxiety_ratings/<run>
```

The 8B used the same commands with the 8B file. The 405B (six GGUF shards,
`--model` pointing at the first) ran one prompt set per node
(`--conditions E`, `N` or `MP`), and the three folders were merged:

```bash
.mccvenv/bin/python scripts/behavior/merge_anxiety_runs.py results/anxiety_ratings/<405b run> <part E> <part N> <part MP>
.mccvenv/bin/python scripts/behavior/summarize_anxiety.py results/anxiety_ratings/<run>
.mccvenv/bin/python scripts/behavior/thesis_anxiety_figure.py
```

Each run folder keeps a `manifest.json` with the exact arguments, the prompt
files and their sha256, and the server details. Results stay under
`results/`, which is not tracked by Git.
