# Unattended E/N/MP fulltrace collection

This adapts Ayush Kar's [`faster-405b` queue workflow](https://github.com/kar999-fermat/mccviahat/tree/faster-405b/scripts/run)
to the current repository. `check_trace.py`, reset progress/timing and node metadata
are adapted from that fork; the JSON plan/state runner and copy helper are local adaptations.
The fork's 405B parallel downloads, mirrors, Docker build and load-mode changes
were not imported. Existing model loading and feature formulas are retained.

Run collection on Linux CloudLab nodes, not on your laptop. Nothing in this guide
has been installed or started remotely by Codex. Tests use temporary fixtures and
mock hardware commands; real cold-load behavior still needs a node check.

## Prepare the node

Transfer this code and the current independent E, N and MP prompts to your node's
`~/mccviahat` checkout. Bootstrap, fetch the chosen model and build using the existing
instructions in `RUNNING.md`. Use the same inference build/settings on all nodes.
`model_fetch.sh` now writes a 1000-second reset timeout for 70B and 4200 seconds for
405B; rerun it to update an older `model_config.sh`. This file is local and Git-ignored.
For existing local configs, the old values remain until regenerated.

Confirm `docker info` and `sudo -n true` work as your collection user. The boot worker
uses passwordless `sudo -n /sbin/reboot`. The current model setup supports c6420;
check its CPU set before using another node type. It does not pin a new llama.cpp
version: record and keep the same image across your collection.

## Create and inspect a plan

Example on each 70B node, eight rounds = 24 traces per node:

```bash
cd ~/mccviahat
python3 scripts/run/make_queue.py \
  --batch batch_013_70b --rounds 8 --model-size 70b \
  --matching-tokenizer meta-llama/Llama-3.1-70B-Instruct
```

Use the actual tokenizer identifier used for matching, and pass `--tokenizer-revision`
when known. This records your declaration, not an independent re-tokenization.
Pass `--node 224` if hostname inference is unavailable. Optional `--seed` reproduces
within-round orders. Every round contains N, E, MP once in independently shuffled
order. `--conditions n,e`, `--start-round`, and `--json-e/--json-n/--json-mp` are supported.
Use a fresh batch for each collection/model; existing node-batch folders are refused.
No source prompts are changed. Snapshot files and SHA-256 hashes travel with the plan.

Outputs are `data/raw/fulltrace/<batch>/clnode<node>/`. The command prints the exact
plan path. For example:

```bash
python3 scripts/run/auto_queue.py \
  --plan data/raw/fulltrace/batch_013_70b/clnode224/queue_plan.json --dry-run
```

The dry run reads inputs and prints the plan/state; it never calls Docker, installs
cron, sleeps, collects or reboots. Replace `224` with the real node in all commands.

To avoid starting near experiment expiration, pass the actual experiment end to
`make_queue.py`, e.g. `--end-at 2026-11-20T18:00:00-06:00` (replace with your real end).
This is the experiment end, which can differ from the reservation end.
`--min-remaining-s` is the required remaining budget for cooldown, reset, inference
and reboot. Defaults are 3600 seconds for 70B, 14400 for 405B; adjust from measured
trace times. It prevents new starts below the budget; it cannot extend the experiment
or guarantee an already-running trace finishes. `--cooldown-s` defaults to 600.

## Install and start

After inspecting the plan, install its explicit path in your user crontab:

```bash
python3 scripts/run/auto_queue.py \
  --plan data/raw/fulltrace/batch_013_70b/clnode224/queue_plan.json --install
sudo reboot
```

Alternatively add `--install` when first creating the plan. No executable permission
change is needed: cron calls the Bash entry point. An existing auto-queue cron entry
is refused so a second queue is not accidentally installed.

Each boot attempts at most one trace: cooldown, Docker readiness, normal server
reset, collection, then validation. PASS allows reboot for the next trace. WARN or
FAIL stops the queue for inspection. Nothing automatically overwrites or retries a
failed trace. No final reboot occurs when all traces finish. A process interruption
is recorded as interrupted at the next invocation and stops the queue.

Progress and evidence live beside the data:

```bash
tail -f data/raw/fulltrace/batch_013_70b/clnode224/queue_plan.log
cat data/raw/fulltrace/batch_013_70b/clnode224/queue_state.json
```

Each run has a separate log, `trace_meta.json`, exact `prompt_set.json`,
`check_trace_report.json`, and, on PASS, `queue_provenance.json`. Queue state retains
round/order, boot IDs, attempt timestamps, failures and reboot request time.
Trace metadata includes reset duration, prompt hash, host/kernel/CPU, Git commit/branch,
and llama.cpp image label if available (blank for images without that label).

To stop new work, create `STOP` beside the plan:

```bash
touch data/raw/fulltrace/batch_013_70b/clnode224/STOP
```

The current trace can finish. Removing STOP does not bypass the one-trace-per-boot
rule. For a failure, inspect the trace and logs, preserve them, and create a fresh
batch for remaining rounds rather than editing the saved plan/state.
To uninstall, run `crontab -e` and remove only the matching auto_queue entry.

## Copy continuously to your laptop

First establish SSH key login to the node. On the laptop:

```bash
bash scripts/run/pull_traces.sh YOURUSER@clnode224.clemson.cloudlab.us batch_013_70b
```

The copy loop reads `~/mccviahat/data/raw/fulltrace/<batch>/` on the node every 120
seconds and retries across reboots. It writes only to the local `data/raw/fulltrace/`
batch, with no deletion or upload. Set `MCC_COPY_INTERVAL_S` to change the interval;
use `--once` for the final copy. Run one loop per node. Node subdirectories avoid
filename collisions. Keep the laptop awake and the loop running. Do a final successful
copy before experiment termination; only files already copied survive loss of the node.
An in-progress trace may be partially copied; inspect its final report/state before analysis.

Extract each node directory separately to new, corresponding feature directories:

```bash
.mccvenv/bin/python scripts/run/extract_features_fulltrace.py \
  data/raw/fulltrace/batch_013_70b/clnode224 \
  --output-dir data/features/fulltrace/batch_013_70b/clnode224
```

All collected files and results remain local-only and ignored by Git. The historical
`old_prompts/` cohort is neither loaded nor modified by these automation scripts.

## Local checks

```bash
python3 -m unittest discover -s tests -p test_collection_queue.py
bash -n scripts/run/auto_queue.sh
bash -n scripts/run/pull_traces.sh
bash -n scripts/model/model_fetch.sh
```

## Eight-node 8B deployment

See [RUN_8_NODES.md](RUN_8_NODES.md) for the selected four-fulltrace/four-isolated,
eight-round protocol and copy/start commands. `make_queue.py --mode isolated` now
supports separate per-prompt recordings with a reboot between complete condition
sets. `pull_traces.sh --mode isolated` copies that cohort. The Dockerfile now pins
llama.cpp to b12060 for consistent fresh builds across the eight nodes (an addition
to the original fulltrace-only adaptation described above).
