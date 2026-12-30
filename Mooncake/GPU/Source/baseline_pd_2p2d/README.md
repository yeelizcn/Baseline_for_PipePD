# Mooncake Qwen2.5-7B 2P+2D smoke baseline

This directory contains the reproducible single-server smoke configuration used
on the Ubuntu 18.04 RTX 3090 host. The host is too old for current Mooncake
wheels, so the services run in the pre-existing container image
`flexmoe/mooncake:vllm0.9.1-mc0.3.6-20261101_064644`.

Topology:

- Prefill: host GPUs 0,1; tensor parallel size 2; port 8010.
- Decode: host GPUs 2,3; tensor parallel size 2; port 8020.
- Proxy: port 8000.
- KV transport: `MooncakeConnector`, TCP, HTTP metadata on port 8080. The
  metadata service maps the logical P/D segment names to Mooncake's dynamically
  selected handshake ports.
- Model: `Qwen/Qwen2.5-7B-Instruct`, revision
  `a09a35458c702b33eeacc393d103063234e8bc28`, FP16, 2048-token context.

Inside the container, copy these files to `/workspace/scripts`, then run:

```bash
bash /workspace/scripts/start_pd.sh
python3 /workspace/scripts/replay_wildchat.py \
  /workspace/wildchat_sample_128 \
  --count 3 \
  --max-tokens-cap 16 \
  --output /workspace/results/wildchat_smoke.jsonl
```

`create_container.sh` is an optional host-side launcher. Set
`HOST_WORKSPACE`, `HOST_MODEL`, and (when needed) `HOST_GPU_IDS` rather than
editing server-specific paths into the script. After replay, use
`validate_run.py` to require a real KV send/receive and reject Decode fallback.

The decode log must contain both a successful Mooncake receive and the message
that prompt model forwarding was skipped. A successful HTTP response alone is
not sufficient, because vLLM can fall back to recomputing the prompt on Decode.

Stop the services with:

```bash
bash /workspace/scripts/stop_pd.sh
```
