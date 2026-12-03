#!/usr/bin/env python3
"""Validate an automated isolated condition set (each prompt has its own trace)."""
import csv
import hashlib
import json
import sys
from pathlib import Path

REQUIRED = ['perf_stat.csv', 'perf_stat.txt', 'proc_sample.csv', 'collector_meta.json', 'trial_meta.json']


def check(run_dir):
    try:
        meta = json.loads((run_dir / 'isolated_run_meta.json').read_text())
        prompt_bytes = (run_dir / 'prompt_set.json').read_bytes()
        digest = hashlib.sha256(prompt_bytes).hexdigest()
        prompts = json.loads(prompt_bytes)
        if digest != meta['prompt_sha256'] or meta['mode'] != 'isolated':
            return 'FAIL', ['Prompt hash or mode mismatch']
        selected = prompts[meta['start_index']:meta['start_index']+meta['n_prompts']]
        if not selected or len(selected) != meta['n_prompts']:
            return 'FAIL', ['Prompt count mismatch']
        expected = []
        warns = []
        for i, prompt in enumerate(selected, meta['start_index']):
            label = meta['label'] or prompt['condition']
            folder = run_dir / label / f"p{prompt.get('mixed_index', i):04d}"
            expected.append(folder)
            for name in REQUIRED:
                p = folder / name
                if not p.is_file() or p.stat().st_size == 0:
                    return 'FAIL', [f'Missing/empty: {p.relative_to(run_dir)}']
            trial = json.loads((folder / 'trial_meta.json').read_text())
            if not trial.get('ok') or trial['prompt_index'] != i or trial['label'] != label or trial['model_size'] != meta['model_size'] or trial['prompt_sha256'] != digest:
                return 'FAIL', [f'Identity/failure/provenance mismatch: {folder.name}']
            with (folder / 'proc_sample.csv').open() as f:
                rows = list(csv.DictReader(f))
            if not rows:
                return 'FAIL', [f'No process samples: {folder.name}']
            during = [r for r in rows if int(r['timestamp_ns']) <= trial['t_request_end_ns']]
            if not during:
                return 'FAIL', [f'No process sample within request: {folder.name}']
            growth = (int(during[-1]['proc_rss_pages']) - int(rows[0]['proc_rss_pages']))*4096/1e9
            if growth > 2:
                warns.append(f'{folder.name}: server RAM grew {growth:.1f} GB during prompt')
        if len(expected) != len(set(expected)) or set(run_dir.glob('*/p*')) != set(expected):
            return 'FAIL', ['Unexpected or duplicate prompt directories']
        return ('WARN' if warns else 'PASS'), warns + [f'{len(expected)}/{meta["n_prompts"]} prompts validated']
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return 'FAIL', [f'Cannot validate isolated set: {exc}']


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python3 scripts/run/check_isolated.py CONDITION_SET_DIR ...')
    failed = False
    for arg in sys.argv[1:]:
        status, notes = check(Path(arg))
        print(f'[{status}] {arg}: {notes}')
        failed |= status == 'FAIL'
    raise SystemExit(int(failed))
