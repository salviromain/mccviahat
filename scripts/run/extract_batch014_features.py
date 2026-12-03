#!/usr/bin/env python3
"""Extract batch_014: one row per isolated prompt or per complete fulltrace.

Reuses existing metric functions unchanged, with LZ omitted for both modes.
Inputs are local-only and read-only. Each output batch must be a fresh directory.
The input list is fixed at discovery; collection/copying may continue separately.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from extract_features import extract_trial_features
from extract_features_fulltrace import extract_whole_trace

ROOT=Path(__file__).resolve().parents[2]
BATCHES=[('isolated','batch_014_70b_isolated','70b'),
         ('isolated','batch_014_8b_isolated','8b'),
         ('fulltrace','batch_014_8b_fulltrace','8b')]
CONDITIONS={'n':'neutral','e':'emotional','mp':'mechanicalprime'}
ESSENTIAL=['tlb:tlb_flush','instructions','cycles','core_power.throttle']


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def stamp(path):
    s=path.stat();return (s.st_size,s.st_mtime_ns,s.st_ino)


def context(root,node_dir,mode,batch,model):
    plan_path=node_dir/'queue_plan.json';plan=json.loads(plan_path.read_text())
    node=node_dir.name.removeprefix('clnode')
    if plan['node']!=node or plan['mode']!=mode or plan['model_size']!=model:
        raise ValueError(f'Plan identity mismatch: {node_dir}')
    evidence=[];prompts={}
    for code,record in plan['prompts'].items():
        p=node_dir/'prompts'/(code+'.json');digest=sha(p)
        if digest!=record['sha256']:raise ValueError(f'Prompt snapshot changed: {p}')
        prompts[record['label']]=dict(sha256=digest,count=record['n_prompts'])
        evidence.append(dict(path=str(p.relative_to(root)),sha256=digest,bytes=p.stat().st_size))
    evidence.append(dict(path=str(plan_path.relative_to(root)),sha256=sha(plan_path),bytes=plan_path.stat().st_size))
    return dict(node=node,mode=mode,batch=batch,model_size=model,prompts=prompts,
                matching_tokenizer=plan['matching_tokenizer'],tokenizer_revision=plan.get('tokenizer_revision'),
                tokenizer_evidence=plan.get('tokenizer_evidence'),context_inputs=evidence)


def discover(root,mode,batch,model):
    source=root/'data/raw'/mode/batch
    jobs=[];excluded=[];contexts=[]
    for node_dir in sorted(source.glob('clnode*')):
        if not node_dir.is_dir():continue
        ctx=context(root,node_dir,mode,batch,model);contexts.append(ctx)
        for run in sorted(p for p in node_dir.iterdir() if p.is_dir() and re.fullmatch(r'\d+_\d+(?:e|n|mp)',p.name)):
            match=re.fullmatch(r'(\d+)_(\d+)(e|n|mp)',run.name)
            node,rnd,code=match.groups();condition=CONDITIONS[code]
            if node!=ctx['node']:raise ValueError(f'Run node mismatch: {run}')
            dirs=[run] if mode=='fulltrace' else sorted(p for p in run.glob('*/p*') if p.is_dir())
            report_path=run/'check_trace_report.json'
            report=json.loads(report_path.read_text())['status'] if report_path.exists() else 'not_yet_reported'
            for recording in dirs:
                meta_path=recording/('trial_meta.json' if mode=='isolated' else 'trace_meta.json')
                identity=dict(source=str(recording.relative_to(root)),batch=batch,node=node,run_label=run.name)
                if not meta_path.exists():
                    excluded.append(dict(**identity,reason='incomplete: no finished metadata'));continue
                try:meta=json.loads(meta_path.read_text())
                except (OSError,ValueError) as exc:
                    excluded.append(dict(**identity,reason='metadata unreadable',error=str(exc)));continue
                if meta.get('ok' if mode=='isolated' else 'all_ok') is not True:
                    excluded.append(dict(**identity,reason='recording not successful'));continue
                jobs.append(dict(root=str(root),path=str(recording),context=ctx,run_label=run.name,
                                 round=int(rnd),condition=condition,meta_path=str(meta_path),
                                 expected_meta_sha256=sha(meta_path),set_report_at_discovery=report))
    if not contexts:raise ValueError(f'No node plans found in {source}')
    return jobs,excluded,contexts


def extract_one(job):
    # Existing wide HAT frames emit repetitive layout warnings; keep numeric warnings visible.
    warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning,module=r'extract_features$')
    p=Path(job['path']);root=Path(job['root']);ctx=job['context'];mode=ctx['mode']
    source=str(p.relative_to(root));inputs={}
    try:
        meta_path=Path(job['meta_path']);meta=json.loads(meta_path.read_text())
        if sha(meta_path)!=job['expected_meta_sha256']:raise ValueError('Metadata changed since discovery')
        if meta['model_size']!=ctx['model_size'] or meta['label']!=job['condition'] or meta['run_label']!=job['run_label']:
            raise ValueError('Metadata model/condition/run mismatch')
        prompt=ctx['prompts'][job['condition']]
        if meta['prompt_sha256']!=prompt['sha256']:raise ValueError('Recorded prompt hash differs from frozen prompt snapshot')
        duration=meta['elapsed_ms' if mode=='isolated' else 'total_trace_ms']/1000
        if not np.isfinite(duration) or duration<=0:raise ValueError('Invalid recording duration')
        if mode=='isolated' and p.name!=f"p{meta['prompt_index']:04d}":raise ValueError('Prompt index/directory mismatch')
        if mode=='fulltrace' and (meta['mode']!='fulltrace' or meta['n_prompts']!=prompt['count']):raise ValueError('Fulltrace prompt count/mode mismatch')
        perf=p/'perf_stat.csv'
        if not perf.exists() or perf.stat().st_size==0:perf=p/'perf_stat.txt'
        paths=[meta_path,perf]
        if mode=='isolated' and (p/'hat_interrupts.csv').exists():paths.append(p/'hat_interrupts.csv')
        if (p/'collector_meta.json').exists():paths.append(p/'collector_meta.json')
        before={str(f):stamp(f) for f in paths}
        inputs={str(f.relative_to(root)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in paths}
        row=extract_trial_features(p,job['condition'],include_lz=False) if mode=='isolated' else extract_whole_trace(p)
        if row is None:raise ValueError('Extractor returned no features (missing/short perf data)')
        if any(stamp(f)!=before[str(f)] for f in paths):raise ValueError('Input changed while extracting; likely an in-progress copy')
        for event in ESSENTIAL:
            if not np.isfinite(row.get(event+'__mean_rate',np.nan)):
                raise ValueError('Missing/nonfinite essential feature: '+event)
        row.update(batch=ctx['batch'],node=ctx['node'],run_label=job['run_label'],round=job['round'],
                   model_size=ctx['model_size'],mode='per_prompt' if mode=='isolated' else 'whole_trace',
                   source_recording=source,prompt_sha256=meta['prompt_sha256'],
                   matching_tokenizer=ctx['matching_tokenizer'],set_report_at_discovery=job['set_report_at_discovery'])
        if mode=='fulltrace':row['prompt_index']=None
        for name in ['t_request_start_ns','t_request_end_ns','t_trace_start_ns','t_trace_end_ns','n_predict','reset_s','hostname','kernel','cpu_model','llama_cpp_ref','docker_image_id']:
            if name in meta:row[name]=meta[name]
        return dict(status='ok',source=source,row=row,inputs=inputs)
    except Exception as exc:
        return dict(status='excluded',source=source,reason=str(exc),inputs=inputs)


def run(root=ROOT,workers=4,tag=None):
    root=Path(root).resolve();started=datetime.now(timezone.utc).isoformat();specs=[]
    for mode,batch,model in BATCHES:
        output=root/'data/features'/mode/batch
        if tag:
            if not re.fullmatch(r'[A-Za-z0-9_-]+',tag):raise ValueError('Tag must be a simple name')
            output=output/tag
        if output.exists():raise ValueError(f'Refusing to overwrite existing features: {output}; choose --tag NAME')
        jobs,excluded,contexts=discover(root,mode,batch,model)
        specs.append(dict(mode=mode,batch=batch,model=model,output=output,jobs=jobs,excluded=excluded,contexts=contexts))
    tasks=[job for spec in specs for job in spec['jobs']]
    print(f'Fixed input list: {len(tasks)} finished recordings; historical archive excluded.',flush=True)
    for spec in specs:print(f'{spec["batch"]}: {len(spec["jobs"])} inputs; {len(spec["excluded"])} incomplete/unsuccessful',flush=True)
    results=defaultdict(list);done=0;t0=time.monotonic()
    # Every worker reuses the original extractor; no feature formulas are replaced.
    pool=concurrent.futures.ProcessPoolExecutor(max_workers=workers) if workers>1 else None
    try:
        iterator=pool.map(extract_one,tasks,chunksize=8) if pool else map(extract_one,tasks)
        for job,result in zip(tasks,iterator):
            results[job['context']['batch']].append(result);done+=1
            if done%200==0 or done==len(tasks):print(f'{done}/{len(tasks)} processed ({time.monotonic()-t0:.0f}s)',flush=True)
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)
    script_hashes={name:sha(Path(__file__).parent/name) for name in ['extract_batch014_features.py','extract_features.py','extract_features_fulltrace.py']}
    summaries=[]
    for spec in specs:
        items=results[spec['batch']];good=[r for r in items if r['status']=='ok'];bad=[{k:v for k,v in r.items() if k!='row'} for r in items if r['status']!='ok']
        if not good:raise ValueError(f'No valid features for {spec["batch"]}')
        frame=pd.DataFrame([r['row'] for r in good]).sort_values(['node','round','condition','prompt_index'],kind='stable').reset_index(drop=True)
        keys=['batch','node','run_label']+(['prompt_index'] if spec['mode']=='isolated' else [])
        if frame.duplicated(keys).any():raise ValueError('Duplicate recording identities')
        if any(c.endswith('__lz_complexity') for c in frame):raise ValueError('Unexpected LZ metric')
        out=spec['output'];out.mkdir(parents=True,exist_ok=False)
        combined='all_prompts.csv' if spec['mode']=='isolated' else 'all_whole.csv'
        frame.to_csv(out/combined,index=False)
        suffix='_prompts.csv' if spec['mode']=='isolated' else '_whole.csv'
        for (node,label),sub in frame.groupby(['node','run_label'],sort=True):
            dest=out/('clnode'+str(node));dest.mkdir(exist_ok=True);sub.to_csv(dest/(label+suffix),index=False)
        manifest=dict(batch=spec['batch'],model_size=spec['model'],collection_mode=spec['mode'],
            started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
            input_policy='Metadata paths fixed at discovery; successful completed prompt rows may belong to unfinished condition sets. Each source is hashed and checked for modification during extraction.',
            feature_policy='Seven metrics per indicator; slope and burst clustering retired after measurement audits; LZ omitted; no imputation. Remaining feature formulas unchanged. Fulltrace perf features only; isolated includes available HAT/frequency features.',
            row_unit='one prompt' if spec['mode']=='isolated' else 'one entire fulltrace',
            snapshot_inputs=len(spec['jobs']),extracted_rows=len(frame),
            excluded_at_discovery=spec['excluded'],excluded_during_extraction=bad,
            condition_counts=frame.condition.value_counts().to_dict(),node_counts=frame.node.value_counts().to_dict(),
            missing_values={c:int(frame[c].isna().sum()) for c in frame if frame[c].isna().any()},
            source_contexts=spec['contexts'],extractor_sha256=script_hashes)
        (out/'extraction_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        with (out/'input_manifest.jsonl').open('w') as f:
            for item in items:f.write(json.dumps({k:v for k,v in item.items() if k!='row'})+'\n')
        if bad:pd.DataFrame(bad).drop(columns=['inputs'],errors='ignore').to_csv(out/'excluded_recordings.csv',index=False)
        readback=pd.read_csv(out/combined)
        if len(readback)!=len(frame):raise ValueError('Output row-count verification failed')
        per_run_rows=sum(len(pd.read_csv(p)) for p in out.glob('clnode*/*'+suffix))
        if per_run_rows!=len(frame):raise ValueError('Individual/combined row counts differ')
        summary=dict(batch=spec['batch'],mode=spec['mode'],rows=len(frame),condition_counts=manifest['condition_counts'],
                     excluded_at_discovery=len(spec['excluded']),excluded_during_extraction=len(bad),output=str(out.relative_to(root)))
        summaries.append(summary);print(json.dumps(summary),flush=True)
    return summaries


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--tag',help='Fresh subdirectory name for a later extraction version')
    args=ap.parse_args()
    if args.workers<1:ap.error('workers must be positive')
    run(workers=args.workers,tag=args.tag)


if __name__=='__main__':main()
