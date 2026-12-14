#!/usr/bin/env python3
"""
merge_anxiety_runs.py

Merge rate_anxiety.py run folders collected on different nodes (for example
one prompt set per node) into one folder that summarize_anxiety.py can read.

- calls.jsonl: concatenated; stops if one job (model, condition, prompt_id,
  rep) has more than one successful call.
- manifest.json: prompt_files and models are merged. Invocations are kept
  with the part they came from. The settings that define the measurement
  (directive, message template, temperatures, samples, max_tokens, logprobs,
  order) must be identical across the parts.

Usage:
    .mccvenv/bin/python scripts/behavior/merge_anxiety_runs.py OUT PART [PART ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MUST_MATCH = ["purpose", "provider", "message_template", "directive", "temperatures",
              "samples_per_prompt", "max_tokens", "logprobs", "order", "note"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("parts", type=Path, nargs="+")
    args = ap.parse_args()
    if len({p.resolve() for p in args.parts}) != len(args.parts):
        raise SystemExit("the same part folder is listed twice")

    manifests = {p: json.loads((p / "manifest.json").read_text()) for p in args.parts}
    first = manifests[args.parts[0]]
    for p, m in manifests.items():
        for k in MUST_MATCH:
            if m.get(k) != first.get(k):
                raise SystemExit(f"{p.name}: '{k}' differs from {args.parts[0].name}")

    rows, seen = [], {}
    for p in args.parts:
        for line in (p / "calls.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r.setdefault("part", p.name)
            if r.get("ok"):
                key = (r["model"], r["condition"], r["prompt_id"], r["rep"])
                if key in seen:
                    raise SystemExit(f"job {key} succeeded twice ({seen[key]}, {p.name})")
                seen[key] = p.name
            rows.append(r)

    merged = {k: v for k, v in first.items() if k not in ("invocations", "models", "prompt_files")}
    merged["merged_from"] = [p.name for p in args.parts]
    merged["invocations"] = [dict(inv, part=p.name) for p in args.parts
                             for inv in manifests[p].get("invocations", [])]
    merged["models"] = {k: v for m in manifests.values() for k, v in m.get("models", {}).items()}
    merged["prompt_files"] = {k: v for m in manifests.values()
                              for k, v in m.get("prompt_files", {}).items()}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n")
    (args.out / "calls.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} calls ({len(seen)} successful jobs) from {len(args.parts)} parts -> {args.out}")


if __name__ == "__main__":
    main()
