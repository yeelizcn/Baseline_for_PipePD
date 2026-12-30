"""Download only the approved tokenizer/config, never model weights."""
import argparse
import json
from pathlib import Path
from workload.prepare import MODEL, REVISION


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); a=p.parse_args()
    from huggingface_hub import snapshot_download
    a.root.mkdir(parents=True,exist_ok=True)
    lock=a.root/'model_lock.json'
    expected={'model_id':MODEL,'revision':REVISION}
    if lock.exists() and json.loads(lock.read_text())!=expected:
        raise ValueError('Existing model lock differs')
    snapshot_download(MODEL,revision=REVISION,local_dir=a.root/'tokenizer',
                      allow_patterns=['tokenizer*','vocab.json','merges.txt','config.json','chat_template*'])
    lock.write_text(json.dumps(expected,indent=2),encoding='utf-8')


if __name__=='__main__': main()
