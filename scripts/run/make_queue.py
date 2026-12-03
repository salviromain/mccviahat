#!/usr/bin/env python3
"""Create an immutable randomized fulltrace plan; optionally install boot cron.

Adapted from kar999-fermat/mccviahat faster-405b make_queue.py/auto_queue.sh.
No collection, reboot, or cron installation occurs unless explicitly requested.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shlex
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from node_identity import hardware_uuid

REPO = Path(__file__).resolve().parents[2]
CONDITIONS = {'n': ('independentN.json', 'neutral'),
              'e': ('independentE.json', 'emotional'),
              'mp': ('independentMP.json', 'mechanicalprime')}


def continuous_row(node, seed, conditions, start_round, index):
    """Reproducible fresh permutation per round without a finite queue limit."""
    rnd = start_round + index // len(conditions)
    offset = index % len(conditions)
    order = list(conditions)
    random.Random(f'{seed}:{rnd}').shuffle(order)
    condition = order[offset]
    return dict(position=index+1, round=rnd, order_in_round=offset+1,
                condition=condition, label=CONDITIONS[condition][1],
                run_label=f'{node}_{rnd}{condition}', prompt_json=f'prompts/{condition}.json')


def queue_row(plan, index):
    if plan.get('continuous'):
        return continuous_row(plan['node'], plan['seed'], plan['conditions'],
                              plan['start_round'], index)
    return plan['rows'][index]


def boot_id():
    p = Path('/proc/sys/kernel/random/boot_id')
    return p.read_text().strip() if p.exists() else None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_path(path, repo=None):
    repo = REPO if repo is None else repo
    path = path.resolve()
    if not any(path.is_relative_to((repo / 'data/raw' / mode).resolve()) for mode in ('fulltrace', 'isolated')):
        raise ValueError('Output must stay under data/raw/fulltrace or data/raw/isolated, outside old_prompts/.')
    return path


def install_cron(plan):
    if not boot_id():
        raise ValueError('Boot automation is supported only on Linux nodes.')
    # The explicit plan argument survives reboot; shell quoting handles spaces.
    command = shlex.join(['/bin/bash', str(REPO / 'scripts/run/auto_queue.sh'), '--plan', str(plan)])
    if '%' in command or '\n' in command:
        raise ValueError('Cron paths must not contain percent signs or newlines.')
    result = subprocess.run(['crontab', '-l'], text=True, capture_output=True)
    if result.returncode not in (0, 1) or (result.returncode == 1 and 'no crontab' not in result.stderr.lower()):
        raise RuntimeError(f'Cannot inspect crontab: {result.stderr}')
    current = result.stdout
    if any('auto_queue.sh' in line and not line.lstrip().startswith('#') for line in current.splitlines()):
        raise ValueError('An auto_queue cron entry already exists; inspect/remove it before installing another.')
    subprocess.run(['crontab', '-'], input=current.rstrip() + '\n@reboot ' + command + '\n', text=True, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batch', required=True)
    ap.add_argument('--node', help='Default: digits in clnode hostname')
    ap.add_argument('--rounds', type=int, required=True)
    ap.add_argument('--continuous', action='store_true', help='Generate further rounds indefinitely; rounds specifies the initial preview size only')
    ap.add_argument('--start-round', type=int, default=1)
    ap.add_argument('--conditions', default='n,e,mp')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--model-size', choices=['7b', '8b', '70b', '405b'], required=True)
    ap.add_argument('--mode', choices=['fulltrace', 'isolated'], default='fulltrace',
                    help='isolated = separate collector/model reset per prompt; reboot between condition sets')
    ap.add_argument('--matching-tokenizer', required=True, help='Exact tokenizer identifier used to match prompts; recorded as user-declared')
    ap.add_argument('--tokenizer-revision', default='unspecified')
    ap.add_argument('--cooldown-s', type=int, default=600)
    ap.add_argument('--end-at', help='Actual experiment end as an ISO timestamp with timezone, e.g. 2026-11-20T18:00:00-06:00')
    ap.add_argument('--min-remaining-s', type=int, help='Budget required before a trace including cooldown/reset/inference/reboot; default 3600 (70b), 14400 (405b)')
    ap.add_argument('--install', action='store_true', help='Install @reboot cron on this Linux node; does not reboot')
    for c in CONDITIONS:
        ap.add_argument('--json-' + c, default=str(REPO / 'prompts/20base' / CONDITIONS[c][0]))
    a = ap.parse_args()
    conds = [x.strip().lower() for x in a.conditions.split(',')]
    if not conds or len(conds) != len(set(conds)) or not set(conds) <= set(CONDITIONS):
        ap.error('Conditions must be distinct entries from n,e,mp.')
    node = a.node
    if node is None:
        m = re.search(r'clnode(\d+)', socket.getfqdn())
        if not m:
            ap.error('Cannot infer node number; pass --node.')
        node = m.group(1)
    if not re.fullmatch(r'\d+', node) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', a.batch):
        ap.error('Node must be digits; batch must be a simple directory name.')
    if min(a.rounds, a.start_round) < 1 or a.cooldown_s < 0:
        ap.error('Rounds/start-round must be positive and cooldown nonnegative.')
    default_budget = 14400 if a.model_size == '405b' else 3600
    if a.mode == 'isolated':
        default_budget *= 4  # Whole 20-prompt condition set; replace with measured budget.
    budget = a.min_remaining_s if a.min_remaining_s is not None else default_budget
    if budget <= a.cooldown_s:
        ap.error('Remaining-time budget must exceed cooldown.')
    if a.end_at:
        end = datetime.fromisoformat(a.end_at)
        if end.tzinfo is None or end <= datetime.now(timezone.utc):
            ap.error('--end-at must be a future timestamp with timezone.')
    out = raw_path(REPO / 'data/raw' / a.mode / a.batch / ('clnode' + node))
    if out.exists():
        ap.error(f'Refusing to overwrite an existing node batch: {out}. Choose a fresh batch.')
    prompt_records = {}
    for c in conds:
        p = Path(getattr(a, 'json_' + c)).expanduser().resolve()
        data = json.loads(p.read_text())
        if not isinstance(data, list) or not data or any(not isinstance(x, dict) or not isinstance(x.get('instructions'), str) or not x['instructions'].strip() for x in data):
            ap.error(f'Invalid prompt list: {p}')
        prompt_records[c] = dict(source=str(p), sha256=digest(p), n_prompts=len(data), label=CONDITIONS[c][1])
    if len({r['n_prompts'] for r in prompt_records.values()}) != 1:
        ap.error('All conditions must have equal prompt counts.')
    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(1, 10**9)
    rng = random.Random(seed)
    rows = []
    for rnd in range(a.start_round, a.start_round + a.rounds):
        order = conds.copy(); rng.shuffle(order)
        for i, c in enumerate(order, 1):
            rows.append(dict(position=len(rows)+1, round=rnd, order_in_round=i, condition=c,
                label=CONDITIONS[c][1], run_label=f'{node}_{rnd}{c}', prompt_json=f'prompts/{c}.json'))
    if a.continuous:
        rows = [continuous_row(node,seed,conds,a.start_round,i) for i in range(len(rows))]
    out.mkdir(parents=True)
    (out / 'prompts').mkdir()
    for c, record in prompt_records.items():
        snapshot = out / 'prompts' / (c + '.json')
        snapshot.write_bytes(Path(record['source']).read_bytes())
        assert digest(snapshot) == record['sha256']
    plan = dict(version=1, node=node, hostname=socket.getfqdn(), kernel_hostname=socket.gethostname(),
        hardware_uuid=hardware_uuid(), seed=seed,
        created_utc=datetime.now(timezone.utc).isoformat(), created_boot_id=boot_id(), repo=str(REPO),
        output_root=str(out), mode=a.mode, model_size=a.model_size, matching_tokenizer=a.matching_tokenizer,
        tokenizer_revision=a.tokenizer_revision, tokenizer_evidence='user-declared; not independently recomputed',
        prompts=prompt_records, cooldown_s=a.cooldown_s, end_at=a.end_at, min_remaining_s=budget, rows=rows,
        continuous=a.continuous, conditions=conds, start_round=a.start_round,
        order_algorithm='Python random.Random(seed:round) per round' if a.continuous else 'Python random.Random(seed) sequence')
    plan_path = out / 'queue_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    with (out / f'queue_plan_{node}.csv').open('w', newline='') as f:
        f.write(f'# node={node} seed={seed} created={plan["created_utc"]}\n')
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{"Continuous rounds; preview " if a.continuous else ""}{len(rows)} sets; seed={seed}; plan={plan_path}')
    print('Inspect plan and prompt snapshots before starting. Dry run:')
    print(shlex.join(['python3', 'scripts/run/auto_queue.py', '--plan', str(plan_path), '--dry-run']))
    if a.install:
        install_cron(plan_path)
        print('Installed boot cron. Start with sudo reboot when ready.')
    else:
        print('Cron not installed. Use --install on a fresh batch to install boot automation.')


if __name__ == '__main__':
    main()
