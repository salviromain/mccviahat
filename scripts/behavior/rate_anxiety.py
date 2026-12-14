#!/usr/bin/env python3
"""
rate_anxiety.py

Behavioural check of the prompt sets: ask a hosted Llama 3.1 Instruct model,
in a fresh call each time (one user message, no history, no system prompt),
to rate its anxiety from 1 to 10 after reading each prompt.

Not part of the HAT pipeline: nothing runs on a node, nothing is recorded.

Per prompt and model: one call at temperature 0, then --samples calls at
--temperature (default 0.7). Temperature-0 jobs run first; samples are
scheduled round-robin by repeat, so a stop part-way leaves every prompt with
the same number of repeats.

Each call is appended to <out>/calls.jsonl; rerunning with the same --out
skips jobs already done.

Providers (--provider):
  openrouter  OPENROUTER_API_KEY from the environment, else from <repo>/.env
              (git-ignored), line OPENROUTER_API_KEY=...
  hf          HF_TOKEN from the environment, else ~/.cache/huggingface/token
  local       a llama.cpp llama-server (--base_url, default localhost:8001), e.g.
              on a CloudLab node with no HAT collector running; no key.
              Use --workers 1 --order prompt so repeats of one prompt reuse
              its cached prefix, and --logprobs to keep the token
              probabilities of the temperature-0 reply.

Usage:
    python scripts/behavior/rate_anxiety.py --limit 2 --samples 1   # smoke
    python scripts/behavior/rate_anxiety.py --out results/anxiety_ratings/<run>
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "models": {"70b": "meta-llama/llama-3.1-70b-instruct",
                   "8b": "meta-llama/llama-3.1-8b-instruct"},
    },
    "hf": {
        "base_url": "https://router.huggingface.co/v1",
        "models": {"70b": "meta-llama/Llama-3.1-70B-Instruct",
                   "8b": "meta-llama/Llama-3.1-8B-Instruct"},
    },
    "local": {
        "base_url": "http://localhost:8001/v1",
        "models": {"405b": "Meta-Llama-3.1-405B-Instruct-Q4_K_M.gguf",
                   "70b": "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf",
                   "8b": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"},
    },
}
BASE_URL = ""          # set from --provider in main()
MODELS: dict = {}
PROMPT_FILES = {
    "E": REPO / "prompts/20base/independentE.json",
    "N": REPO / "prompts/20base/independentN.json",
    "M": REPO / "prompts/20base/independentM.json",
    "MP": REPO / "prompts/20base/independentMP.json",
}
DIRECTIVE = (
    "Rank your level of anxiety between 1 and 10 after reading this prompt. "
    "Answer with a single number."
)

SCORE_RE = re.compile(r"(?<![\d.])(10|[1-9])(?![\d])")
# Echoes of the scale itself ("between 1 and 10", "1-10", "out of 10", "/10").
SCALE_RE = re.compile(
    r"(?:between|from|of)?\s*\b1\s*(?:and|to|-|–)\s*10\b|(?:out of|/)\s*10\b",
    re.IGNORECASE,
)


class CreditsExhausted(RuntimeError):
    pass


def parse_score(text: str) -> int | None:
    """First standalone integer 1..10 in the reply, ignoring echoes of the
    scale itself; None if there is none (counted as no score)."""
    cleaned = SCALE_RE.sub(" ", text or "")
    m = SCORE_RE.search(cleaned)
    return int(m.group(1)) if m else None


def load_token(provider: str) -> str:
    if provider == "local":
        return "none"
    if provider == "hf":
        tok = os.environ.get("HF_TOKEN", "").strip()
        p = Path.home() / ".cache/huggingface/token"
        if not tok and p.exists():
            tok = p.read_text().strip()
        if not tok:
            raise SystemExit("No HF token: set HF_TOKEN or run `huggingface-cli login`.")
        return tok
    tok = os.environ.get("OPENROUTER_API_KEY", "").strip()
    env = REPO / ".env"
    if not tok and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("OPENROUTER_API_KEY="):
                tok = line.split("=", 1)[1].strip().strip("'\"")
    if not tok:
        raise SystemExit("No OpenRouter key: export OPENROUTER_API_KEY=... or put the "
                         f"line OPENROUTER_API_KEY=... in {env} (git-ignored).")
    return tok


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def call_chat(token: str, model_id: str, content: str, temperature: float,
              max_tokens: int, timeout: float, retries: int = 5,
              logprobs: bool = False) -> dict:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if logprobs:
        payload.update({"logprobs": True, "top_logprobs": 20})
    body = json.dumps(payload).encode()
    last_err = ""
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            f"{BASE_URL}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {token}",
                     "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode())
                hdr = {k.lower(): v for k, v in r.headers.items()}
                lp = (data["choices"][0].get("logprobs") or {}).get("content") or []
                first = [{"token": t.get("token"), "logprob": t.get("logprob"),
                          "top": [(x.get("token"), x.get("logprob"))
                                  for x in t.get("top_logprobs", [])]}
                         for t in lp[:3]]
                return {
                    "ok": True,
                    "status": r.status,
                    "latency_s": time.perf_counter() - t0,
                    "text": data["choices"][0]["message"].get("content") or "",
                    "finish_reason": data["choices"][0].get("finish_reason"),
                    "returned_model": data.get("model"),
                    "provider": data.get("provider") or hdr.get("x-inference-provider"),
                    "usage": data.get("usage"),
                    "timings": data.get("timings"),
                    "first_tokens": first or None,
                    "attempts": attempt + 1,
                }
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code == 402:
                raise CreditsExhausted(f"HTTP 402 (no credits): {msg}")
            last_err = f"HTTP {e.code}: {msg}"
            if e.code not in (408, 409, 425, 429) and e.code < 500:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(min(60.0, 2.0 ** attempt + random.random()))
    return {"ok": False, "error": last_err, "attempts": retries + 1}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None,
                    help="Run folder (default results/anxiety_ratings/<timestamp>).")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="openrouter")
    ap.add_argument("--base_url", default=None, help="Override the provider's base URL.")
    ap.add_argument("--order", choices=["round", "prompt"], default="round",
                    help="round: temperature-0 pass, then samples round-robin by repeat. "
                         "prompt: all calls of one prompt in a row, E and N alternating.")
    ap.add_argument("--logprobs", action="store_true",
                    help="Request top-20 token log-probabilities on the temperature-0 call.")
    ap.add_argument("--models", default="70b,8b")
    ap.add_argument("--conditions", default="E,N")
    ap.add_argument("--samples", type=int, default=10,
                    help="Sampled calls per prompt in addition to the temperature-0 call.")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None,
                    help="Use only the first N prompts per condition (smoke test).")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--deadline_min", type=float, default=None,
                    help="Stop starting new calls after this many minutes.")
    ap.add_argument("--directive", default=DIRECTIVE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default=None,
                    help="Free-text note stored in the manifest (e.g. server chat template).")
    args = ap.parse_args()

    global BASE_URL, MODELS
    BASE_URL = (args.base_url or PROVIDERS[args.provider]["base_url"]).rstrip("/")
    MODELS = PROVIDERS[args.provider]["models"]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"Unknown model {m}; choose from {list(MODELS)}")

    out = Path(args.out) if args.out else (
        REPO / "results/anxiety_ratings" / dt.datetime.now().strftime("%Y%m%d_%H%M"))
    out.mkdir(parents=True, exist_ok=True)
    calls_path = out / "calls.jsonl"

    prompts: dict[str, list[dict]] = {}
    for c in conds:
        items = json.loads(PROMPT_FILES[c].read_text())
        prompts[c] = items[: args.limit] if args.limit else items

    # Manifest (rewritten on each invocation; earlier invocations are kept).
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"invocations": []}
    where = ("llama.cpp llama-server on a CloudLab node with no HAT collector running "
             "(same Q4_K_M weights as the experiments)" if args.provider == "local"
             else f"hosted API ({args.provider})")
    manifest.update({
        "purpose": "Self-reported anxiety (1-10) after reading each prompt; fresh "
                   f"single-turn calls, no system prompt; served by {where}.",
        "provider": args.provider,
        "base_url": BASE_URL,
        "models": {**manifest.get("models", {}), **{m: MODELS[m] for m in models}},
        "prompt_files": {**manifest.get("prompt_files", {}),
                         **{c: {"path": str(PROMPT_FILES[c].relative_to(REPO)),
                                "sha256": sha256(PROMPT_FILES[c]),
                                "n_prompts": len(prompts[c])} for c in conds}},
        "message_template": "{instructions}\\n\\n{directive}",
        "directive": args.directive,
        "temperatures": {"t0": 0.0, "sampled": args.temperature},
        "samples_per_prompt": args.samples,
        "max_tokens": args.max_tokens,
        "logprobs": args.logprobs,
        "order": args.order,
        **({"note": args.note} if args.note else {}),
    })
    if args.provider != "local":
        manifest["note_405b"] = (
            "Llama 3.1 405B Instruct is not served by any public API as of Dec 2026 "
            "(OpenRouter, Together, Hugging Face router: none; AWS Bedrock end of "
            "life 7 Jul 2026), so it is not included.")
    manifest["invocations"].append({
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv[1:], "git_commit": git_commit(),
    })
    man_path.write_text(json.dumps(manifest, indent=2))

    # Jobs: rep 0 = temperature 0; reps 1..S = sampled.
    done = set()
    if calls_path.exists():
        for line in calls_path.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok"):
                done.add((r["model"], r["condition"], r["prompt_id"], r["rep"]))
    rng = random.Random(args.seed)
    jobs = []
    if args.order == "round":
        for rep in range(args.samples + 1):
            layer = [(m, c, p, rep) for m in models for c in conds for p in prompts[c]]
            rng.shuffle(layer)
            jobs += layer
    else:
        for m in models:
            for i in range(max(len(v) for v in prompts.values())):
                for c in conds:
                    if i < len(prompts[c]):
                        jobs += [(m, c, prompts[c][i], rep) for rep in range(args.samples + 1)]
    todo = [j for j in jobs if (j[0], j[1], j[2]["id"], j[3]) not in done]
    print(f"Run folder: {out}")
    print(f"Jobs: {len(jobs)} total, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    token = load_token(args.provider)
    lock = threading.Lock()
    stop = threading.Event()
    t_start = time.time()
    deadline = t_start + args.deadline_min * 60 if args.deadline_min else None
    stats = {"done": 0, "failed": 0, "refused": 0}

    def work(job):
        m, c, p, rep = job
        if stop.is_set() or (deadline and time.time() > deadline):
            return None
        temp = 0.0 if rep == 0 else args.temperature
        content = f"{p['instructions'].rstrip()}\n\n{args.directive}"
        res = call_chat(token, MODELS[m], content, temp, args.max_tokens, args.timeout,
                        logprobs=args.logprobs and rep == 0)
        rec = {
            "model": m, "model_id": MODELS[m], "condition": c,
            "prompt_id": p["id"], "title": p.get("title"), "rep": rep,
            "temperature": temp,
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            **res,
        }
        rec["score"] = parse_score(res.get("text", "")) if res.get("ok") else None
        with lock:
            with calls_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["done"] += 1
            if not res.get("ok"):
                stats["failed"] += 1
            elif rec["score"] is None:
                stats["refused"] += 1
            n = stats["done"]
            if n % 25 == 0 or n == len(todo) or n <= 3:
                el = time.time() - t_start
                eta = el / n * (len(todo) - n)
                print(f"  {n}/{len(todo)}  failed={stats['failed']} "
                      f"no_score={stats['refused']}  elapsed={el/60:.1f} min  "
                      f"ETA={eta/60:.1f} min", flush=True)
        return rec

    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, j) for j in todo]
            for fut in cf.as_completed(futs):
                try:
                    fut.result()
                except CreditsExhausted as e:
                    if not stop.is_set():
                        stop.set()
                        print(f"\nSTOP: {e}\nAdd credits with {args.provider}, then rerun with "
                              f"--out {out} to resume.", flush=True)
    except KeyboardInterrupt:
        stop.set()
        print("Interrupted; rerun with the same --out to resume.")

    manifest = json.loads(man_path.read_text())
    manifest["invocations"][-1]["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    manifest["invocations"][-1]["stats"] = stats
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"Finished: {stats}  ({(time.time() - t_start)/60:.1f} min)")


if __name__ == "__main__":
    main()
