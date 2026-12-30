"""Replay real prepared records with a fake engine and virtual clock; NOT inference."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from workload.trace import records, validate
from workload.replay import replay


def main():
    p=argparse.ArgumentParser(); p.add_argument('workload',type=Path)
    p.add_argument('--count',type=int,default=128); p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.count<1: p.error('count must be positive')
    validation=validate(a.workload); now=[0.]; results=[]; called=[]
    async def sleep(delay):
        now[0]+=delay
        await asyncio.sleep(0)
    class Engine:
        async def generate(self,**kw):
            if not kw['prompt_token_ids'] or not kw['prompt'] or kw['sampling_params']['max_tokens']<1:
                raise ValueError('Invalid engine input')
            called.append(kw['request_id'])
            yield SimpleNamespace(is_finished=True)
    asyncio.run(replay(Engine(),records(a.workload,a.count),lambda **kw:kw,results.append,
                       clock=lambda:now[0],sleep=sleep))
    expected=min(a.count,validation['validated_requests'])
    if called!=list(range(expected)) or len(results)!=expected or any(x['status']!='ok' for x in results):
        raise AssertionError('Replay contract failed')
    report={'mode':'CPU fake engine, virtual time; no model inference','requests':expected,
            'passed':True,'validation':validation}
    a.report.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report))


if __name__=='__main__': main()
