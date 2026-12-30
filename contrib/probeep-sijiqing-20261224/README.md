# ProbeEP / 四季青代码整理快照（2026-12-24）

这份目录把当前可审阅的 ProbeEP 实验代码、MT-DeepEP 上游基线和镜像交接证据放在一个位置。它是源码与文档快照，不是运行数据归档；模型、凭据、容器层、日志和预测器权重均不进入 Git。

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

## 来源与范围

- 本分支内可读的 ProbeEP 源码入口是 `sources/probeep-r277ab-qwen-20261204/`；上游基线入口是 `sources/MT-DeepEP-upstream/`。
- 历史四季青运行输出和原始回放不随源码快照进入 Git；现在可审阅的 DIY 离线分析已经放在 `goal-inheritance/`，完整相对路径见 [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)。
- 本快照排除了 `__pycache__`、`.pytest_cache`、`.git`、模型文件、容器层、凭据和预测器权重；约2.2GB原始回放仍在外部数据迁移流程中。

## 如何阅读

1. 先读本文件、[`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md) 和 [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md)。
2. 再读 `goal-inheritance/MUSA-90035/verified-20261230/README.md`、`核心表.md`、`推导.md`，恢复 Goal 结论和证据边界。
3. 需要看实现时，进入 `sources/probeep-r277ab-qwen-20261204/`，再从 `adapter/serve_bf16.py`、`adapter/predicted_batch.py`、`probeep_runtime/sglang_prefill.py`、`probeep_runtime/qwen_learned_bridge.py` 阅读调用链。
4. 对照 `sources/MT-DeepEP-upstream/` 查看上游 DeepEP 的 dispatch/combine 与编译配置；它不是 ProbeEP 改动的替代品。

## 验证状态

- 快照文件已在本机完成清单和哈希核对；未修改原始运行目录。
- 上游仓库工作树干净，基线提交为 `ca030a01450309bc4345ade8d143596e853f6068`。
- 镜像证据见 `evidence/image-transfer.md`。历史记录显示镜像曾在22完成 `installed_on_22`；本轮重新连接22时因严格 host-key 校验失败，未绕过校验，也未声称本轮重新传输成功。

## Goal 继承入口（2026-12-30）

这次分支更新新增了可从 clone 根目录直接读取的 Goal 数据和交接文档：

- [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md)：当前结论、数据上传状态和迁移边界。
- [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)：所有已上传 DIY 数据的 clone 相对路径。
- [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)：可直接复制给下一位 Agent 的接手提示词。
- `goal-inheritance/`：已上传的约71MiB（74.7MB）Goal、verified、assessment、full-audit和设计材料。

GitHub 分支没有包含约2.2GB Qwen4原始回放、模型层、容器层、凭据或预测器权重；这些内容不能从 clone 内路径读取，四季青22迁移也尚未完成验收。
