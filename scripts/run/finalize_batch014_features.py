#!/usr/bin/env python3
"""Finalize local batch_014 features after collection ends; exclude unfinished sets.

Raw files and earlier feature snapshots are preserved. Reuses numerical features
only when their extractor definitions and recorded raw-input hashes still match.
"""
import json
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone

import numpy as np
import pandas as pd
from extract_batch014_features import BATCHES,ROOT,sha
from check_isolated import check as check_isolated
from check_trace import check as check_trace


def calendar_columns(frame,mode):
    start_col='t_request_start_ns' if mode=='isolated' else 't_trace_start_ns'
    end_col='t_request_end_ns' if mode=='isolated' else 't_trace_end_ns'
    start=pd.to_datetime(frame[start_col],unit='ns',utc=True)
    end=pd.to_datetime(frame[end_col],unit='ns',utc=True)
    if start.isna().any() or end.isna().any() or (end<start).any():raise ValueError('Invalid timestamps')
    local_start=start.dt.tz_convert('America/Chicago');local_end=end.dt.tz_convert('America/Chicago')
    frame=frame.copy()
    frame['started_utc']=start.map(lambda t:t.isoformat())
    frame['started_local']=local_start.map(lambda t:t.isoformat())
    frame['ended_local']=local_end.map(lambda t:t.isoformat())
    frame['day']=local_start.dt.strftime('%Y-%m-%d')
    frame['crosses_midnight']=local_start.dt.date!=local_end.dt.date
    frame['timezone']='America/Chicago'
    return frame


def finalize(root=ROOT):
    root=Path(root).resolve();summaries=[];now=datetime.now(timezone.utc).isoformat()
    for mode,batch,model in BATCHES:
        out=root/'data/features'/mode/batch/'final_complete'
        if out.exists():raise ValueError(f'Refusing to overwrite {out}')
    for mode,batch,model in BATCHES:
        raw=root/'data/raw'/mode/batch;source=root/'data/features'/mode/batch;out=source/'final_complete'
        csv_name='all_prompts.csv' if mode=='isolated' else 'all_whole.csv'
        frame=pd.read_csv(source/csv_name,dtype={'node':str,'run_label':str})
        before=json.loads((source/'extraction_manifest.json').read_text())
        for script in ('extract_features.py','extract_features_fulltrace.py'):
            if sha(ROOT/'scripts/run'/script)!=before['extractor_sha256'][script]:raise ValueError('Metric definitions changed; recompute instead of reusing cached features')
        keep=set();excluded=[];validation=[];evidence=[]
        for node in sorted(raw.glob('clnode*')):
            for run in sorted(p for p in node.iterdir() if p.is_dir() and p.name[:1].isdigit()):
                report_path=run/'check_trace_report.json'
                report=json.loads(report_path.read_text()) if report_path.exists() else None
                recorded=list(run.glob('*/p*/trial_meta.json')) if mode=='isolated' else list(run.glob('trace_meta.json'))
                base=dict(batch=batch,model_size=model,node=node.name.removeprefix('clnode'),run_label=run.name,
                          source_run=str(run.relative_to(root)),available_metadata=len(recorded))
                if not report or report.get('status')!='PASS':
                    excluded.append(dict(**base,reason='unfinished or not PASS; whole condition set excluded'));continue
                status,notes=check_isolated(run) if mode=='isolated' else check_trace(run)
                if status!='PASS':
                    excluded.append(dict(**base,reason='local revalidation '+status,notes=notes));continue
                meta_path=run/('isolated_run_meta.json' if mode=='isolated' else 'trace_meta.json')
                meta=json.loads(meta_path.read_text())
                if meta['n_prompts']!=20 or meta['model_size']!=model:raise ValueError('Unexpected model/prompt count')
                if mode=='isolated':
                    if len(recorded)!=20:raise ValueError('Incomplete isolated set passed validation unexpectedly')
                    sources={str(p.parent.relative_to(root)) for p in recorded}
                else:sources={str(run.relative_to(root))}
                if not sources<=set(frame.source_recording):raise ValueError('New completed inputs arrived; run fresh feature extraction first')
                keep.update(sources);validation.append(dict(**base,status=status,n_prompts=20))
                for p in (report_path,meta_path,run/'queue_provenance.json'):
                    if p.exists():evidence.append(dict(path=str(p.relative_to(root)),sha256=sha(p)))
        cache={json.loads(line)['source']:json.loads(line) for line in (source/'input_manifest.jsonl').read_text().splitlines()}
        checked=0
        for recording in sorted(keep):
            record=cache[recording]
            if record['status']!='ok':raise ValueError('Cached extraction not successful')
            for name,data in record['inputs'].items():
                if sha(root/name)!=data['sha256']:raise ValueError('Raw input changed: '+name)
                checked+=1
        final=frame.loc[frame.source_recording.isin(keep)].copy()
        if len(final)!=len(keep):raise ValueError('Duplicate/missing feature rows')
        if mode=='isolated' and len(final)!=20*len(validation):raise ValueError('Not exactly 20 prompt rows per retained set')
        if mode=='fulltrace' and len(final)!=len(validation):raise ValueError('Not exactly one row per retained fulltrace')
        final=calendar_columns(final,mode)
        if mode=='fulltrace':final=final.drop(columns=['prompt_index'],errors='ignore')
        sort=['node','round','condition']+(['prompt_index'] if mode=='isolated' else [])
        final=final.sort_values(sort,kind='stable').reset_index(drop=True)
        out.mkdir()
        final.to_csv(out/csv_name,index=False)
        suffix='_prompts.csv' if mode=='isolated' else '_whole.csv'
        for (node,label),sub in final.groupby(['node','run_label'],sort=True):
            dest=out/('clnode'+node);dest.mkdir(exist_ok=True);sub.to_csv(dest/(label+suffix),index=False)
        pd.DataFrame(excluded).to_csv(out/'excluded_runs.csv',index=False)
        pd.DataFrame(validation).to_csv(out/'validated_runs.csv',index=False)
        with (out/'input_manifest.jsonl').open('w') as f:
            for name in sorted(keep):f.write(json.dumps(cache[name])+'\n')
        manifests=dict(batch=batch,model_size=model,collection_mode=mode,finalized_utc=now,
            policy='Retain only complete 20-prompt condition sets/fulltraces with supplied PASS report and local PASS revalidation. Keep completed sets even if the E/N/MP round is unfinished. Raw data and older feature snapshots are preserved.',
            numerical_features='Reused from previous snapshot after verifying unchanged original metric definitions and raw-input SHA-256 hashes; no LZ, no imputation.',
            source_feature_csv=str((source/csv_name).relative_to(root)),source_feature_sha256=sha(source/csv_name),
            source_extraction_manifest_sha256=sha(source/'extraction_manifest.json'),
            original_rows=len(frame),final_rows=len(final),discarded_feature_rows=len(frame)-len(final),
            retained_condition_sets=len(validation),excluded_runs=excluded,verified_input_files=checked,
            conditions=final.condition.value_counts().to_dict(),nodes=final.node.value_counts().to_dict(),
            day_counts=final.day.value_counts().to_dict(),day_rule='Recording start day in America/Chicago; per-prompt request start, fulltrace trace start.',
            run_evidence=evidence,finalizer_sha256=sha(Path(__file__)))
        (out/'finalization_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n')
        reread=pd.read_csv(out/csv_name,dtype={'node':str})
        original=frame.loc[frame.source_recording.isin(keep)].sort_values(sort,kind='stable').reset_index(drop=True)
        if mode=='fulltrace':original=original.drop(columns=['prompt_index'],errors='ignore')
        numeric=list(original.select_dtypes(include='number').columns)
        pd.testing.assert_frame_equal(reread[numeric],original[numeric],check_dtype=False)
        if len(reread)!=len(final):raise ValueError('Output count mismatch')
        summary=dict(batch=batch,rows=len(final),complete_sets=len(validation),excluded_runs=len(excluded),
                     removed_rows=len(frame)-len(final),verified_inputs=checked,conditions=manifests['conditions'],days=manifests['day_counts'],output=str(out.relative_to(root)))
        summaries.append(summary);print(json.dumps(summary),flush=True)
    index=root/'data/provenance/batch_014_finalization';index.mkdir(parents=True,exist_ok=True)
    (index/'manifest.json').write_text(json.dumps(dict(finalized_utc=now,batches=summaries),indent=2)+'\n')
    return summaries


if __name__=='__main__':finalize()
