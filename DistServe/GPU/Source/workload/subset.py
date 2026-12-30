"""Make a small immutable prefix for staged server acceptance tests."""
import argparse
import json
from pathlib import Path
from workload.trace import records, validate, sha


def main():
    p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=128); a=p.parse_args()
    if a.count<1: p.error('count must be positive')
    validate(a.source)
    m=json.loads((a.source/'manifest.json').read_text()); parent=m['trace_sha256']
    a.output.mkdir(parents=True,exist_ok=False)
    n=0; last=None
    with (a.output/'requests.jsonl').open('w',encoding='utf-8',newline='\n') as f:
        for r in records(a.source,a.count):
            f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n'); n+=1; last=r
    m.update(count=n,trace_sha256=sha(a.output/'requests.jsonl'),parent_trace_sha256=parent)
    m['statistics']={'accepted':n,'duration_s':last['arrival_time_s'],
                     'actual_rate_rps':n/last['arrival_time_s'],'subset':'prefix; original arrival offsets preserved'}
    (a.output/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    print(json.dumps(validate(a.output)))


if __name__=='__main__': main()
