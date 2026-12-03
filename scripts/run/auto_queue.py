#!/usr/bin/env python3
"""Run at most one trace per boot. Failed/interrupted queues stop for inspection.

Based on Ayush Kar's faster-405b boot queue workflow. Plan files are JSON data,
never shell commands. --dry-run reads only, with no Docker/cron/reboot activity.
"""
import argparse
import fcntl
import hashlib
import json
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from make_queue import REPO, boot_id, digest, raw_path, install_cron, queue_row
from run_prompts_fulltrace import load_model_config
from check_trace import check
from check_isolated import check as check_isolated
from node_identity import hardware_uuid


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def save(path, state):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(state, f, indent=2); f.write('\n'); f.flush()
        import os
        os.fsync(f.fileno())
    temp.replace(path)


def validate_host(plan_path, plan):
    """Prefer physical identity; CloudLab can change both hostname forms."""
    binding_path = plan_path.parent / 'host_identity.json'
    binding = json.loads(binding_path.read_text()) if binding_path.exists() else None
    if binding is not None and binding['plan_sha256'] != digest(plan_path):
        raise ValueError('Host identity binding does not match this plan.')
    expected_hardware = plan.get('hardware_uuid') or (binding or {}).get('hardware_uuid')
    if expected_hardware:
        if hardware_uuid() != expected_hardware:
            raise ValueError('Physical node UUID differs from the verified plan identity.')
        return
    kernel_hostname = plan.get('kernel_hostname')
    if kernel_hostname is not None:
        if kernel_hostname != socket.gethostname():
            raise ValueError('This plan belongs to a different host (kernel hostname mismatch).')
        return
    # Existing immutable plans can be bound by an explicitly verified sidecar.
    # Never learn a new host identity automatically during a reboot.
    if binding is not None:
        if binding['kernel_hostname'] != socket.gethostname():
            raise ValueError('This plan belongs to a different host (identity binding mismatch).')
        return
    if plan['hostname'] != socket.getfqdn():
        raise ValueError('This plan belongs to a different host; verify its stable hostname before binding it.')


def validate(plan_path, plan):
    out = raw_path(Path(plan['output_root']))
    mode = plan.get('mode', 'fulltrace')
    if mode not in ('fulltrace', 'isolated') or not out.is_relative_to((REPO / 'data/raw' / mode).resolve()):
        raise ValueError('Mode does not match raw-data directory.')
    if plan_path.parent != out or Path(plan['repo']).resolve() != REPO:
        raise ValueError('Plan belongs to another repository/output directory.')
    validate_host(plan_path, plan)
    labels = [r['run_label'] for r in plan['rows']]
    if len(labels) != len(set(labels)) or not labels:
        raise ValueError('Duplicate or empty plan.')
    import re
    for row in plan['rows']:
        if not re.fullmatch(r'\d+_\d+(?:e|n|mp)', row['run_label']):
            raise ValueError('Invalid run label.')
        prompt = (out / row['prompt_json']).resolve()
        if not prompt.is_relative_to(out / 'prompts') or digest(prompt) != plan['prompts'][row['condition']]['sha256']:
            raise ValueError('Prompt snapshot differs from the saved hash.')
    return out


def run_one(plan_path, dry_run=False):
    plan_path = plan_path.resolve()
    plan = json.loads(plan_path.read_text())
    out = validate(plan_path, plan)
    state_path = out / 'queue_state.json'
    if dry_run:
        print(json.dumps(dict(plan=plan, state=json.loads(state_path.read_text()) if state_path.exists() else None), indent=2))
        return
    boot = boot_id()
    if not boot or boot == plan['created_boot_id']:
        raise ValueError('A Linux reboot after plan creation is required before collection.')
    # Lock lasts through reboot request; a second cron/manual worker cannot claim work.
    with (out / '.queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another worker holds this queue lock.'); return
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(
            plan_sha256=digest(plan_path), next=0, status='pending', last_boot=None, history=[])
        if state['plan_sha256'] != digest(plan_path):
            raise ValueError('Plan changed after first execution.')
        if state['status'] in ('running', 'failed', 'interrupted'):
            if state['status'] == 'running':
                state.update(status='interrupted', interrupted_utc=utcnow()); save(state_path, state)
            print('Queue stopped after a failed/interrupted trace. Inspect data; create a fresh batch to retry.'); return
        if (out / 'STOP').exists() or (not plan.get('continuous') and state['next'] >= len(plan['rows'])):
            print('Queue stopped or complete.'); return
        if state['last_boot'] == boot:
            print('Already attempted a trace this boot. A reboot is required.'); return
        if plan['end_at'] and (datetime.fromisoformat(plan['end_at']) - datetime.now(timezone.utc)).total_seconds() < plan['min_remaining_s']:
            print('Insufficient time before experiment end. Queue left pending.'); return
        cfg_path = REPO / 'scripts/model/model_config.sh'
        if not cfg_path.is_file():
            raise ValueError('Model config missing; run model_fetch.sh first.')
        cfg = load_model_config(str(cfg_path))
        if cfg['MODEL_SIZE'] != plan['model_size']:
            raise ValueError('Configured inference model differs from planned model.')
        row = queue_row(plan,state['next'])
        run_dir = out / row['run_label']
        if run_dir.exists():
            raise ValueError(f'Refusing to overwrite {run_dir}')
        entry = dict(**row, boot_id=boot, claimed_utc=utcnow(), status='running')
        entry['model_config_sha256'] = digest(cfg_path)
        state['history'].append(entry)
        state.update(status='running', last_boot=boot)
        save(state_path, state)  # Claim durably before starting; never auto-retry.
        try:
            print(f'{utcnow()} cooldown {plan["cooldown_s"]}s; next {row["run_label"]}', flush=True)
            time.sleep(plan['cooldown_s'])
            if plan['end_at'] and (datetime.fromisoformat(plan['end_at']) - datetime.now(timezone.utc)).total_seconds() < plan['min_remaining_s'] - plan['cooldown_s']:
                state.update(status='pending'); entry['status']='deferred'; save(state_path, state); return
            if (out / 'STOP').exists():
                state.update(status='pending'); entry['status']='cancelled'; save(state_path, state); return
            for attempt in range(30):
                if subprocess.run(['docker', 'info'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode == 0:
                    break
                time.sleep(10)
            else:
                raise RuntimeError('Docker did not become ready.')
            with (out / (row['run_label'] + '.log')).open('a') as log:
                script = 'run_prompts_isolated.py' if plan.get('mode') == 'isolated' else 'run_prompts_fulltrace.py'
                subprocess.run([sys.executable, str(REPO / 'scripts/run' / script),
                    '--json', str(out / row['prompt_json']), '--label', row['label'],
                    '--run_label', row['run_label'], '--output-root', str(out)],
                    cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            status, notes = check_isolated(run_dir) if plan.get('mode') == 'isolated' else check(run_dir)
            (run_dir / 'check_trace_report.json').write_text(json.dumps(dict(status=status, notes=notes), indent=2)+'\n')
            if status != 'PASS':
                raise RuntimeError(f'Trace check returned {status}: {notes}')
            (run_dir / 'queue_provenance.json').write_text(json.dumps(dict(
                plan_sha256=state['plan_sha256'], node=plan['node'], seed=plan['seed'], **row,
                mode=plan.get('mode', 'fulltrace'),
                matching_tokenizer=plan['matching_tokenizer'], tokenizer_revision=plan['tokenizer_revision'],
                tokenizer_evidence=plan['tokenizer_evidence'], prompt_sha256=plan['prompts'][row['condition']]['sha256']), indent=2)+'\n')
            entry.update(status='PASS', finished_utc=utcnow())
            state.update(next=state['next']+1, status='pending' if plan.get('continuous') or state['next']+1<len(plan['rows']) else 'complete')
            save(state_path, state)
        except Exception as exc:
            entry.update(status='failed', error=str(exc), finished_utc=utcnow())
            state.update(status='failed'); save(state_path, state)
            raise
        if state['status'] == 'pending' and not (out / 'STOP').exists():
            state['reboot_requested_utc'] = utcnow(); save(state_path, state)
            subprocess.run(['sudo', '-n', '/sbin/reboot'], check=True)
        print(f'{utcnow()} status={state["status"]}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--install', action='store_true', help='Install boot cron for an inspected existing plan; do not run it')
    args = ap.parse_args()
    if args.install:
        plan = json.loads(args.plan.read_text())
        validate(args.plan.resolve(), plan)
        install_cron(args.plan.resolve())
        print('Boot cron installed. Start with sudo reboot when ready.')
        return
    run_one(args.plan, args.dry_run)


if __name__ == '__main__':
    main()
