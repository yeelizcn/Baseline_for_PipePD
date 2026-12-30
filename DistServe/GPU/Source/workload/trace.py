"""Portable JSONL contract. Validation never imports Ray, Torch or CUDA."""
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def records(directory, limit=0):
    with (Path(directory)/'requests.jsonl').open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            yield json.loads(line)


def validate(directory, tokenizer=None, deployment=None):
    directory=Path(directory)
    m=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if m['schema_version'] != 1 or m['trace_file'] != 'requests.jsonl':
        raise ValueError('Unsupported trace schema')
    if sha(directory/'requests.jsonl') != m['trace_sha256']:
        raise ValueError('Trace checksum mismatch')
    if deployment:
        for left,right in [('model_id','model_id'),('model_revision','revision')]:
            if m[left]!=deployment[right]: raise ValueError('Model revision mismatch')
        if m['max_context']>deployment['max_context']:
            raise ValueError('Workload exceeds deployment context')
    if tokenizer is not None:
        import transformers
        if transformers.__version__ != m['transformers_version']:
            raise ValueError('Tokenizer library version mismatch')
    sources={f['path']:i for i,f in enumerate(m['source_files'])}
    previous=0.; count=0; previous_source=(-1,-1)
    for r in records(directory):
        ids=r['prompt_token_ids']; ni=r['input_token_length']; no=r['max_new_tokens']
        if r['request_id'] != count: raise ValueError('Noncontiguous or duplicate request ID')
        if r['source_file'] not in sources or type(r['source_row']) is not int or r['source_row']<0:
            raise ValueError('Invalid source location')
        location=(sources[r['source_file']],r['source_row'])
        if location<=previous_source: raise ValueError('Repeated or unordered source location')
        previous_source=location
        if not isinstance(r['source_record_id'],str) or not r['source_record_id']:
            raise ValueError('Invalid source record ID')
        if r['preprocess_version']!=m['preprocess_version']: raise ValueError('Preprocess version mismatch')
        if not isinstance(r['prompt'],str) or not r['prompt']: raise ValueError('Empty prompt')
        if not ids or any(type(x) is not int or x<0 for x in ids): raise ValueError('Invalid token IDs')
        if type(no) is not int or no<1 or ni!=len(ids) or no!=r['output_token_length']:
            raise ValueError('Invalid lengths')
        if ni>m['max_input'] or no>m['max_output'] or ni+no>m['max_context']:
            raise ValueError('Context overflow')
        t=r['arrival_time_s']; gap=r['interarrival_time_s']
        if not math.isfinite(t) or not math.isfinite(gap) or t<=previous or gap<=0:
            raise ValueError('Invalid arrival time')
        if not math.isclose(t-previous,gap,rel_tol=1e-7,abs_tol=1e-9): raise ValueError('Interval mismatch')
        if r['arrival_rate_rps']!=m['rate_rps'] or r['dataset_revision']!=m['dataset_revision']:
            raise ValueError('Trace provenance mismatch')
        if tokenizer is not None:
            if tokenizer.encode(r['prompt'],add_special_tokens=False)!=ids:
                raise ValueError(f'Token mismatch at request {count}')
        previous=t; count+=1
    if count!=m['count'] or not count: raise ValueError('Row count mismatch')
    return {'validated_requests':count,'trace_sha256':m['trace_sha256'],
            'duration_s':previous,'retokenized':tokenizer is not None}
