# WildChat 数据准备与回放

本地先完成数据处理，再将处理目录上传服务器。原始数据不需要上传。模型固定为 `Qwen/Qwen2.5-7B-Instruct`，revision 为 `a09a35458c702b33eeacc393d103063234e8bc28`；本地和服务器均使用 Transformers 4.44.2。下面的命令从 DistServe 仓库根目录运行。

## 数据规则

每条有效会话生成一个请求：最后一个 user 及其完整历史作为输入，紧随其后的 assistant 文本只用于统计参考输出 token 数，不进入 prompt。保留重复 conversation_hash，使用源文件和行号定位，连续整数 request_id 唯一标识。按用户确认的规则，含空消息的会话跳过；不按语义筛除拒答。原始全量检查仅发现 user/assistant 两类角色。预处理器还会拒绝未知角色、非文本内容、非交替历史；支持保留开头 system。

当前可运行配置取上下文 2048、输入上限 1536、参考输出上限 512；超出任一限制即跳过，不截断。三项限制均可调整后重新生成。该筛选会改变原始长度分布，不能将处理后的性能结果称为全量 WildChat 性能。生成预算等于参考输出 token 数；模型遇到 EOS 可提前结束，所以实际输出可能更短。

在过滤后的序列上独立采样指数间隔，rate=1 req/s、seed=42，第一条请求也有正间隔。相对秒数累加，保持源分片和源行顺序，不洗牌。原始时间戳保持在 raw 文件中，不作为到达时间。旧 `poisson/arrivals.parquet` 是未过滤会话的时间索引，不是此入口使用的 workload。

## 本地处理和检查

使用独立 Python 3.12 环境安装 `workload/requirements.txt`，不要升级服务器的 Torch/CUDA。

```powershell
python -m workload.prepare --root .\dataset --output .\dataset\processed_rps1_seed42 --rate 1 --seed 42
```

输出目录必须不存在，防止覆盖已有实验。程序重新校验全部源分片，产出 requests.jsonl、manifest.json、statistics.json。manifest 保存文件哈希、模型版本、tokenizer 哈希、脚本哈希、限制、种子、筛选规则和统计。`--limit N` 可提前停止生成，仅用于开发试验；正式产物默认扫描全量。

```powershell
python -m deployment.run_workload <处理目录> --validate-only --config deployment/two-node.example.json
python -m deployment.run_workload <处理目录> --validate-only --tokenizer .\dataset\tokenizer
python -m workload.subset <处理目录> <新的小样本目录> --count 128
python -m workload.cpu_replay <小样本目录> --count 128 --report <报告.json>
python -m unittest discover -s tests -p test_workload.py -v
```

第一条校验全部行、哈希、唯一 ID、上下文、版本和严格递增的到达时间。第二条还重新分词比较所有 token ID。CPU 回放使用虚拟时间和假引擎，仅验证请求衔接，不产生推理性能结果。

## 服务器入口

上传处理目录中的 requests.jsonl 和 manifest.json（可同时上传 statistics.json），以及本次仓库代码。先完成 deployment/README.md 的双节点 smoke 与数值验收。配置中保留相同模型 revision、两端一致的 snapshots/<revision> 路径，并填写实际 NodeID、Ray 地址和 NCCL 地址。

```bash
python -m deployment.run_workload /path/to/small_workload --validate-only --config deployment/two-node.local.json
python -m deployment.run_workload /path/to/small_workload --config deployment/two-node.local.json --limit 1 --results /path/to/new_results_one
python -m deployment.run_workload /path/to/small_workload --config deployment/two-node.local.json --limit 10 --results /path/to/new_results_ten
```

逐步验收后才能增加数量，`--limit 0` 表示整份 trace。1 req/s 的完整 trace 可能运行数天；本地生成数据不会自动启动 GPU 实验。前缀样本保留原到达偏移和间隔。

回放使用单调时钟，按 trace 到达时间提交独立任务，不等待前一个响应才发出下一个。调度策略仍是 FCFS；两个阶段 batch size 默认保持 smoke 的 1，可在 `workload` 配置中显式调整，不宣称最优。达到 max_pending 时终止并标记失败，不靠限流悄悄改变泊松负载。请求超时或引擎循环失败会中止运行并清理本次 Worker，不能把取消请求视为服务器已支持完善的请求撤销。

入口直接调用 LLMEngine.generate，传入预先分词的 token IDs、prompt、唯一 request_id 和 SamplingParams。运行前核对本地模型配置及 tokenizer 文件哈希，服务器不重新下载 WildChat。

每次结果目录必须全新。逐请求记录计划到达、实际派发及延迟、TTFT、TPOT、E2E、输入/实际输出 token 数和引擎 lifetime events；TPOT 在只有一个输出 token 时为 null。主报告标记 complete/failed，记录配置、workload manifest 和错误。真实 GPU、NCCL、模型输出正确性尚需服务器验收，CPU 检查不替代这些结果。

补充：回放入口根据原引擎控制端 lifetime events 计算 Prefill 排队、Prefill、迁移等待、KV 传输和 Decode 排队的区间耗时；缺失或逆序事件返回 null。这些是控制端观测区间，不等同 CUDA kernel 计时。
