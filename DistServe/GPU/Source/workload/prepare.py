"""Prepare immutable, tokenized WildChat JSONL without importing GPU code."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import os

MODEL = 'Qwen/Qwen2.5-7B-Instruct'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
VERSION = 'wildchat-v1'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def extract(messages):
    if not messages:
        return None, 'empty_conversation'
    for i, m in enumerate(messages):
        if m.get('role') not in ('user', 'assistant', 'system'):
            return None, 'unsupported_role'
        if m['role'] == 'system' and i != 0:
            return None, 'nonleading_system'
        if not isinstance(m.get('content'), str) or not m['content'].strip():
            return None, 'empty_or_nontext_message'
    users = [i for i, m in enumerate(messages) if m['role'] == 'user']
    if not users:
        return None, 'no_user'
    last = users[-1]
    if last + 1 >= len(messages) or messages[last + 1]['role'] != 'assistant':
        return None, 'no_reference'
    history = [{'role': m['role'], 'content': m['content']} for m in messages[:last+1]]
    conversational = [m['role'] for m in history if m['role'] != 'system']
    if any(role != ('user' if i % 2 == 0 else 'assistant') for i, role in enumerate(conversational)):
        return None, 'nonalternating_history'
    return (history, messages[last+1]['content']), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-context', type=int, default=2048)
    p.add_argument('--max-input', type=int, default=1536)
    p.add_argument('--max-output', type=int, default=512)
    p.add_argument('--rate', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='Accepted requests; 0 processes all records')
    a = p.parse_args()
    os.environ.setdefault('HF_HOME',str(a.root/'hf_cache_baseline'))
    os.environ.setdefault('RAYON_NUM_THREADS','4')
    import numpy as np
    import pyarrow.parquet as pq
    import transformers
    from scipy import stats
    if transformers.__version__ != '4.44.2':
        raise RuntimeError('Use the baseline Transformers 4.44.2 environment')
    if not np.isfinite(a.rate) or a.rate <= 0 or min(a.max_context,a.max_input,a.max_output) < 1 or a.limit < 0:
        raise ValueError('Invalid limits or rate')
    lock=json.loads((a.root/'model_lock.json').read_text())
    if lock != {'model_id':MODEL,'revision':REVISION}:
        raise ValueError('Local model lock differs from the approved revision')
    a.output.mkdir(parents=True, exist_ok=False)
    source = json.loads((a.root/'source_manifest.json').read_text())
    files = [f for f in source['files'] if f['path'].endswith('.parquet')]
    for f in files:
        path = a.root/'raw'/f['path']
        if path.stat().st_size != f['size'] or sha(path) != f['lfs']['oid']:
            raise ValueError(f'Source checksum mismatch: {path}')
    tokenizer = transformers.AutoTokenizer.from_pretrained(a.root/'tokenizer', local_files_only=True)
    rng = np.random.default_rng(a.seed)
    reasons = Counter(); n = 0; scanned = 0; arrival = 0.; gaps=[]; lengths=[]; before=[]
    trace = a.output/'requests.jsonl'
    with trace.open('w', encoding='utf-8', newline='\n') as out:
        for f in files:
            row = 0
            for batch in pq.ParquetFile(a.root/'raw'/f['path']).iter_batches(batch_size=128, columns=['conversation','conversation_hash']):
                candidates=[]; prompts=[]; refs=[]
                conversations=batch.column(0)
                offsets=conversations.offsets.to_pylist()
                contents=conversations.values.field('content').to_pylist()
                roles=conversations.values.field('role').to_pylist()
                hashes=batch.column(1).to_pylist()
                minimal_records=({'conversation_hash':h,'conversation':[
                    {'role':roles[j],'content':contents[j]} for j in range(offsets[i],offsets[i+1])]}
                    for i,h in enumerate(hashes))
                for record in minimal_records:
                    scanned += 1; source_row = row; row += 1
                    result, reason = extract(record['conversation'])
                    if reason:
                        reasons[reason] += 1; continue
                    messages, reference = result
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    prompts.append(prompt); refs.append(reference)
                    candidates.append((source_row, record['conversation_hash']))
                if not candidates:
                    continue
                encoded = tokenizer(prompts, add_special_tokens=False, truncation=False)['input_ids']
                outputs = tokenizer(refs, add_special_tokens=False, truncation=False)['input_ids']
                for (source_row, source_id), prompt, ids, response_ids in zip(candidates, prompts, encoded, outputs):
                    ni, no = len(ids), len(response_ids); before.append((ni,no))
                    reason = ('empty_tokens' if min(ni,no)<1 else 'input_too_long' if ni>a.max_input else
                              'output_too_long' if no>a.max_output else 'context_exceeded' if ni+no>a.max_context else None)
                    if reason:
                        reasons[reason]+=1; continue
                    gap=float(rng.exponential(1/a.rate)); arrival+=gap
                    record={'request_id':n,'source_record_id':source_id,'source_file':f['path'], 'source_row':source_row,
                            'prompt':prompt,'prompt_token_ids':ids,'input_token_length':ni,'output_token_length':no,
                            'max_new_tokens':no,'arrival_time_s':arrival,'interarrival_time_s':gap,
                            'arrival_rate_rps':a.rate,'dataset_revision':source['revision'],'preprocess_version':VERSION}
                    out.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
                    gaps.append(gap); lengths.append((ni,no)); n+=1
                    if a.limit and n>=a.limit: break
                if a.limit and n>=a.limit: break
            print(f"{f['path']}: scanned={scanned}, accepted={n}",flush=True)
            if a.limit and n>=a.limit: break
    if not n: raise ValueError('No valid requests')
    def describe(values):
        x=np.asarray(values)
        return {'min':float(x.min()),'mean':float(x.mean()),'p50':float(np.percentile(x,50)),
                'p95':float(np.percentile(x,95)),'p99':float(np.percentile(x,99)),'max':float(x.max())}
    g=np.asarray(gaps); ks=stats.kstest(g,'expon',args=(0,1/a.rate))
    statistics={'scanned':scanned,'accepted':n,'filtered':dict(reasons),'duration_s':arrival,
                'actual_rate_rps':n/arrival,'interval_s':describe(gaps),
                'input_tokens':describe([x[0] for x in lengths]),'output_tokens':describe([x[1] for x in lengths]),
                'prefilter_input_tokens':describe([x[0] for x in before]),'prefilter_output_tokens':describe([x[1] for x in before]),
                'exponential_ks_pvalue':float(ks.pvalue)}
    manifest={'schema_version':1,'model_id':MODEL,'model_revision':REVISION,'dataset_revision':source['revision'],
              'transformers_version':transformers.__version__,'python_version':platform.python_version(),
              'preprocess_version':VERSION,'script_sha256':sha(__file__),'seed':a.seed,'rate_rps':a.rate,
              'max_context':a.max_context,'max_input':a.max_input,'max_output':a.max_output,'count':n,
              'trace_file':trace.name,'trace_sha256':sha(trace),'source_files':files,
              'tokenizer_sha256':{f.name:sha(f) for f in (a.root/'tokenizer').glob('*') if f.is_file()},
              'policy':{'order':'source shard/row; no shuffle','duplicates':'retain; source_file + source_row is unique',
                        'extraction':'last user with complete preceding history; immediate assistant reference',
                        'special_messages':'leading system retained; empty/nontext/unsupported/nonalternating rejected',
                        'refusals':'retained; no semantic refusal classifier','long_sequences':'skip, never truncate',
                        'reference_text':'not exported; length only','output_budget':'reference token count; EOS may stop early',
                        'arrival':'independent exponential gaps generated AFTER filtering; first arrival > 0'},
              'statistics':statistics}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (a.output/'statistics.json').write_text(json.dumps(statistics,indent=2),encoding='utf-8')
    print(json.dumps(statistics,indent=2),flush=True)


if __name__ == '__main__':
    main()
