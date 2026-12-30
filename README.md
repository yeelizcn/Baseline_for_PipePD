# PipePD Baselines

按项目与硬件平台管理源码。下表中的结果来自历史小样本功能验证，不是吞吐对比，也不代表论文性能复现。

| 项目 | GPU | Ascend（昇腾） |
| --- | --- | --- |
| DistServe | [单机四卡源码](DistServe/GPU/Source/) · e968718 | [版本说明](DistServe/Ascend/) |
| Mooncake | [源码](Mooncake/GPU/Source/) · d49cef4 + [2P2D 脚本](Mooncake/GPU/Source/baseline_pd_2p2d/) | [预留目录](Mooncake/Ascend/) |

## 版本边界

- DistServe：单机 Prefill 和 Decode 各 TP=2，NCCL 传输 KV。短中英文与参考输出对齐，真实请求单条及十条通过。长输入出现分叉，128 条回放在完成 58 条后超时。以此为准，子目录中的早期部署说明只作参考。公开版使用通用路径，需按实际环境设置 `NODE_IP` 和 `MODEL_PATH`。
- Mooncake：单机两端各 TP=2，经 TCP 传输 KV。历史预验证一次，主测三条成功。源码声明 0.3.14，历史运行环境为 0.3.6；未验证从此源码构建。上游 pybind11 子模块内容不在快照中。
- 公开仓库不提供模型、请求与 trace、原始实验记录、机器配置、冻结包及历史备份。两条路线的生成上限和计时口径尚未统一。第三方源码按各子目录的许可证使用。
