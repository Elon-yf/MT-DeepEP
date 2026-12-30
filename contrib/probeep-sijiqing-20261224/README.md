# ProbeEP / 四季青代码整理快照（2026-12-24）

这份目录把当前可审阅的 ProbeEP 实验代码、MT-DeepEP 上游基线和镜像交接证据放在一个位置。它是源码与文档快照，不是运行数据归档；模型、凭据、容器层、日志和预测器权重均不进入 Git。

**MUSA-90035（已暂停，完整设计推算未完成）** · [PR结构与数据继承提示词](GOAL_INHERITANCE_README.md) · [Goal分析执行提示词](GOAL_HANDOFF_PROMPT.md) · [性能交接](goal-inheritance/MUSA-90035/verified-20261230/HANDOFF.md) · [13 阶段工作表](goal-inheritance/MUSA-90035/verified-20261230/核心表.md) · [逐项推导](goal-inheritance/MUSA-90035/verified-20261230/推导.md)

## 目录

- `sources/probeep-r277ab-qwen-20261204/`：本地 R277AB Qwen ProbeEP 适配副本。主要内容：
  - `adapter/`：SGLang/BF16 服务入口、EP2 连接、批次归属、竞争和预测接入。
  - `probeep_runtime/`：预测桥、热点门控、放置/准入、专家搬运、MUSA FFN/Prefill、追踪与审计运行时。
  - `scripts/`：Qwen 构建、启动、逐层审计、准确率审计、C32 对比与重放脚本。
  - `tests/`：EP2 交接、预测、队列排空、逐层追踪、批次消费和异步热点测试。
  - `README.md`：原始副本的运行来源、证据路径和已知边界。
- `sources/MT-DeepEP-upstream/`：从 `yingzhou-bjtu/MT-DeepEP` 获取的上游源码基线，快照提交为 `ca030a01450309bc4345ade8d143596e853f6068`。
- `evidence/image-transfer.md`：固定运行镜像的摘要与历史跨机传输校验。
- `evidence/image-transfer-live-20261224.md`、`evidence/image22-live-facts.txt`：本轮22实时Docker核验回执。
- `UPPER_BOUND_REFERENCE_MAP.md`：16份参考论文原文的用途和不可外推边界；它是论文索引，不覆盖最新上界结论。
- `goal-inheritance/raw-replay-archive/`：Qwen4 原始回放完整压缩归档的4个 GitHub 分片；clone 后按目录内 README 重组。

## 来源与范围

- 本分支内可读的 ProbeEP 源码入口是 `sources/probeep-r277ab-qwen-20261204/`；上游基线入口是 `sources/MT-DeepEP-upstream/`。
- 现在可审阅的 DIY 离线分析和 Qwen4 原始回放归档分片都在 `goal-inheritance/`，完整相对路径见 [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)。
- 本快照排除了 `__pycache__`、`.pytest_cache`、`.git`、模型文件、容器层、凭据和预测器权重；原始回放以压缩归档分片进入 GitHub；完整解包根目录为2,285,339,345字节、17,421个文件，其中 `sources/04-qwen4-replay/` 子树为2,196,699,819字节、16,152个文件。

## 如何阅读

1. 先把 [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md) 交给 Agent，恢复 clone 后的 PR 结构、数据入口和外部运行依赖。
2. 再把 [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md) 交给 Agent，按其中的 canonical override 继续 Goal 分析；结构索引仍见 [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)。
3. 需要看实现时，进入 `sources/probeep-r277ab-qwen-20261204/`，再从 `adapter/serve_bf16.py`、`adapter/predicted_batch.py`、`probeep_runtime/sglang_prefill.py`、`probeep_runtime/qwen_learned_bridge.py` 阅读调用链。
4. 对照 `sources/MT-DeepEP-upstream/` 查看上游 DeepEP 的 dispatch/combine 与编译配置；它不是 ProbeEP 改动的替代品。

## 上界分析参考原文（16 PDF）

这些是本 Goal 用来提炼“理论优化上界、ProbeEP 作用上界、预期净收益和 TTFT 贡献”的**参考论文原文**，全部已经随 PR 上传到 `goal-inheritance/MUSA-90035/papers/`。它们不是 ProbeEP 主论文，也不等于对应机制已经在当前代码中实现。逐篇的作用和不可外推边界见 [`UPPER_BOUND_REFERENCE_MAP.md`](UPPER_BOUND_REFERENCE_MAP.md)。最新上界结论以 `goal-inheritance/MUSA-90035/assessment/derivation.md`、`stage-boundaries-proposal.md` 和 `reach.md` 为准。

| PDF | 上界分析落点 |
|---|---|
| `probe.pdf`、`albus.pdf` | 预测/联合放置、权重预搬、双缓冲和等待窗口 |
| `sem.pdf`、`swift.pdf` | Attention-TP Token 重排和 Dispatch/Combine 通信量条件 |
| `tempo.pdf`、`libra.pdf`、`expertflow.pdf` | 来源亲和、副本消费和逐层/多层预测提前量 |
| `free.pdf`、`iser.pdf` | 按时就绪的搬运窗口与并发复制干扰惩罚 |
| `promoe.pdf`、`smoe.pdf` | 真实路由后的队列纠偏和误预测补救边界 |
| `adap.pdf`、`craft.pdf`、`slim.pdf` | 命中价值、有限副本预算和联合动作的组合收益 |
| `echo.pdf`、`fast.pdf` | 排队/TTFT 基线分离和共享网络收发瓶颈 |

`eplb.md`、`lplb.md` 是基线说明文件；当前交接包不把它们冒充论文。主论文 PDF 也不属于本次“参考 PDF 原文”交付范围。

## 验证状态

- 快照文件已在本机完成清单和哈希核对；未修改原始运行目录。
- 上游仓库工作树干净，基线提交为 `ca030a01450309bc4345ade8d143596e853f6068`。
- 镜像证据见 `evidence/image-transfer.md`。历史记录显示镜像曾在22完成 `installed_on_22`；本轮重新连接22时因严格 host-key 校验失败，未绕过校验，也未声称本轮重新传输成功。

## Goal 继承入口（2026-12-30）

这次分支更新新增了可从 clone 根目录直接读取的 Goal 数据和交接文档：

- [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md)：给 Agent 的 PR 结构、数据继承和外部依赖提示词。
- [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)：所有已上传 DIY 数据的 clone 相对路径。
- [`UPPER_BOUND_REFERENCE_MAP.md`](UPPER_BOUND_REFERENCE_MAP.md)：上界分析参考 PDF 的文件名、作用、原文边界和不可外推项。
- [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)：给 Agent 的 MUSA-90035 Goal 分析执行提示词。
- `goal-inheritance/`：已上传的约71MiB（74.7MB）Goal、verified、assessment、full-audit和设计材料。

GitHub 分支已经包含约2.2GB Qwen4原始回放的完整压缩归档分片；模型层、容器层、凭据和预测器权重是明确排除的外部依赖，不进入分支。此前Qwen4-35B-A3B模型路径记录为`/data/10.121.37.13/yf-moe/lab/models/Qwen4-35B-A3B-c93e56b8`，运行时视图为`/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view`。四季青22迁移仍未完成验收。

## Qwen4 原始回放已上传到 GitHub

之前未完成的原始回放现在已经上传到本分支，形式是4个小于100MB的压缩归档分片。入口是 [`goal-inheritance/raw-replay-archive/README.md`](goal-inheritance/raw-replay-archive/README.md)，其中有重组命令、分片大小和归档 SHA256。

重组后的归档：`330,401,573`字节，SHA256为`381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582`。完整解包根目录为`goal-inheritance-20261230/`（`2,285,339,345`字节、`17,421`个文件）；其中Qwen4原始回放子树为`2,196,699,819`字节、`16,152`个文件，入口是`goal-inheritance-20261230/sources/04-qwen4-replay/`。

四季青22仍未同步成功。绝对目标路径是`/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/`，当前只有两个0字节`.partial`残留；不要把它们当成有效数据。

## 提交链与接手基线

这个 PR 不是只提交了一个表格。接手 Agent 应把分支最新 HEAD 作为整体快照，下面是从上游 `ca030a01450309bc4345ade8d143596e853f6068` 到当前数据包的提交链：

| 提交 | 内容 |
|---|---|
| `ac2008b47d6a1606dc4c4d816f81f2036187dcbe` | 整理 ProbeEP/四季青源码快照和上游基线 |
| `8e5df58a1805666f5693e6d40aa8340babd167e4` | 记录 host 22 镜像传输与实时核验事实 |
| `dea614bbb8c6dd589efae0197078bc4aa366cad2` | 加入 Goal 继承 README、交接提示词和数据入口 |
| `5ed11db0e2fceeb9de4a34b15f0a5ab7c6e03e75` | 把路径改成 clone 可用的相对路径，并加入 DIY Goal/verified/full-audit/design 数据 |
| `f701fa7073897fbbbdd0325a17f07dfb125e6fef` | 补充上界分析参考 PDF 映射、提交链说明和接手提示词入口；用 `git log -1 --format='%H %s'` 读取精确 SHA |
| 本次文档交接 | 核验结果、交接提示词与阶段耗时对照；撤回旧主表对完整方案上界的解释；清单以 Git 实际文件为准 |

不要 cherry-pick 其中某一个旧提交来代替完整快照；直接 clone `probeep/sijiqing-sync-20261224`，先把 `GOAL_INHERITANCE_README.md` 交给 Agent，再把 `GOAL_HANDOFF_PROMPT.md` 交给 Agent。
