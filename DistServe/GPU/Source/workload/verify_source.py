"""Independently rebuild sampled requests from raw records and the pinned tokenizer."""
import argparse
import json
from pathlib import Path
import random
from workload.trace import records, validate
from workload.prepare import extract


def main():
    p=argparse.ArgumentParser(); p.add_argument('workload',type=Path); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--count',type=int,default=128); p.add_argument('--report',type=Path,required=True); a=p.parse_args()
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    v=validate(a.workload)
    chosen=set(random.Random(42).sample(range(v['validated_requests']),min(a.count,v['validated_requests'])))
    selected=[r for r in records(a.workload) if r['request_id'] in chosen]
    tokenizer=AutoTokenizer.from_pretrained(a.root/'tokenizer',local_files_only=True)
    checked=0
    for name in sorted({r['source_file'] for r in selected}):
        table=pq.read_table(a.root/'raw'/name,columns=['conversation','conversation_hash'])
        for r in selected:
            if r['source_file']!=name: continue
            raw=table.slice(r['source_row'],1).to_pylist()[0]
            (messages,reference),reason=extract(raw['conversation'])
            assert reason is None and raw['conversation_hash']==r['source_record_id']
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
            assert prompt==r['prompt'] and ids==r['prompt_token_ids']
            assert len(tokenizer.encode(reference,add_special_tokens=False))==r['max_new_tokens']
            checked+=1
    report={'passed':True,'source_requests_rebuilt':checked,'sampling_seed':42,
            'checks':['source row/hash','last-user history','chat template text','chat template token IDs','reference length']}
    a.report.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report))


if __name__=='__main__': main()
