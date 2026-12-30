"""Validate locally or replay a prepared trace on the configured PD engine."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import time
from workload.trace import records, validate, sha
from workload.replay import replay


def main():
    p=argparse.ArgumentParser()
    p.add_argument('workload',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--tokenizer',type=Path,help='Optional local tokenizer for full retokenization validation')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--results',type=Path)
    a=p.parse_args()
    if a.limit<0: p.error('--limit must be >= 0')
    cfg=json.loads(a.config.read_text(encoding='utf-8')) if a.config else None
    m=json.loads((a.workload/'manifest.json').read_text(encoding='utf-8'))
    tokenizer=None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    report=validate(a.workload,tokenizer,cfg)
    print(json.dumps(report),flush=True)
    if a.validate_only: return
    if not cfg or not a.results: p.error('Real replay requires --config and --results')
    if cfg['model_id']!='Qwen/Qwen2.5-7B-Instruct' or not re.fullmatch('[0-9a-f]{40}',cfg.get('revision') or ''):
        raise ValueError('Use the fixed Qwen model revision')
    model_path=Path(cfg['model_path'])
    if model_path.name!=cfg['revision'] or model_path.parent.name!='snapshots':
        raise ValueError('Use snapshots/<revision> on BOTH nodes')
    for name,digest in m['tokenizer_sha256'].items():
        if sha(model_path/name)!=digest: raise ValueError(f'Model/tokenizer file mismatch: {name}')
    if not cfg.get('ray_address'): raise ValueError('Explicit ray_address required')
    a.results.mkdir(parents=True,exist_ok=False)
    import transformers
    if transformers.__version__!=m['transformers_version']: raise ValueError('Transformers version mismatch')
    import ray
    from distserve.config import (ModelConfig,ParallelConfig,DisaggParallelConfig,CacheConfig,
                                 ContextStageSchedConfig,DecodingStageSchedConfig)
    from distserve.engine import LLMEngine
    from distserve.request import SamplingParams
    ray.init(address=cfg['ray_address'])
    engine=None
    try:
        model=ModelConfig(str(model_path),tokenizer=str(model_path),dtype='fp16')
        context=cfg['max_context']
        if not 16<=context<=model.get_max_model_len(): raise ValueError('Invalid context limit')
        w=cfg.get('workload',{})
        pre_batch=w.get('prefill_batch_size',1); dec_batch=w.get('decode_batch_size',1)
        if type(pre_batch) is not int or type(dec_batch) is not int or min(pre_batch,dec_batch)<1:
            raise ValueError('Invalid batch sizes')
        engine=LLMEngine(model,DisaggParallelConfig(ParallelConfig(2),ParallelConfig(2),cfg['cross_node']),
                        CacheConfig(16,(context+15)//16,gpu_memory_utilization=0.8,cpu_swap_space=0),
                        ContextStageSchedConfig('fcfs',pre_batch,context*pre_batch),
                        DecodingStageSchedConfig('fcfs',dec_batch,context*dec_batch))
        summary={'status':'running','config':cfg,'workload_manifest':m,'limit':a.limit,
                 'validation':report,'successful':0,'failed':0,'output_tokens':0}
        (a.results/'run.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        async def run():
            await asyncio.wait_for(engine.initialize(),timeout=cfg['cross_node']['timeout_s']*3)
            replay_started=time.perf_counter()
            loops=asyncio.create_task(engine.start_all_event_loops())
            with (a.results/'requests.jsonl').open('w',encoding='utf-8') as out:
                def emit(result):
                    out.write(json.dumps(result)+'\n'); out.flush()
                    key='successful' if result['status']=='ok' else 'failed'; summary[key]+=1
                    summary['output_tokens']+=result.get('output_tokens',0)
                job=asyncio.create_task(replay(engine,records(a.workload,a.limit),SamplingParams,emit,
                    timeout_s=w.get('request_timeout_s',180),max_pending=w.get('max_pending',4096)))
                try:
                    done,_=await asyncio.wait([loops,job],return_when=asyncio.FIRST_COMPLETED)
                    if loops in done:
                        await loops
                        raise RuntimeError('Engine loops ended unexpectedly')
                    await job
                finally:
                    job.cancel(); loops.cancel()
                    await asyncio.gather(job,loops,return_exceptions=True)
                    summary['replay_elapsed_s']=time.perf_counter()-replay_started
        started=time.perf_counter()
        try:
            asyncio.run(run()); summary['status']='complete'
        except BaseException as e:
            summary['status']='failed'; summary['error']=repr(e); raise
        finally:
            summary['elapsed_including_initialization_s']=time.perf_counter()-started
            duration=summary.get('replay_elapsed_s',0)
            summary['request_throughput_rps']=summary['successful']/duration if duration else None
            summary['token_throughput_tps']=summary['output_tokens']/duration if duration else None
            summary['planned_requests']=min(a.limit,m['count']) if a.limit else m['count']
            summary['uncompleted_requests']=summary['planned_requests']-summary['successful']
            metrics={key:[] for key in ['ttft_s','tpot_s','e2e_s','dispatch_lag_s','prefill_queue_s',
                                       'prefill_s','migration_wait_s','kv_transfer_s','decode_queue_s']}
            result_path=a.results/'requests.jsonl'
            if result_path.exists():
                with result_path.open(encoding='utf-8') as f:
                    for line in f:
                        result=json.loads(line)
                        if result['status']=='ok':
                            for key,values in metrics.items():
                                if result.get(key) is not None: values.append(result[key])
            summary['latency']={}
            for key,values in metrics.items():
                values.sort()
                if values:
                    summary['latency'][key]={'mean':sum(values)/len(values),
                        'p50':values[int((len(values)-1)*.50)],'p95':values[int((len(values)-1)*.95)],
                        'p99':values[int((len(values)-1)*.99)]}
            (a.results/'run.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    finally:
        if engine is not None:
            for stage in (engine.context_engine,engine.decoding_engine):
                for workers in stage.workers:
                    for worker in workers: ray.kill(worker)
                for group in stage.placement_groups:
                    ray.util.remove_placement_group(group)
        ray.shutdown()


if __name__=='__main__': main()
