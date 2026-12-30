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

- ProbeEP 本地物理镜像：`/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204`。
- 79/83 的四季青源目录已盘点，历史源路径分别为 `/home/mccuseradmin/yf-probeep-qwen79-20261127` 与 `/home/mccuseradmin/yf-probeep-qwen83-20261201/source`。本快照只收纳已经同步到本机并可审阅的源码副本；远端运行输出仍保留在远端和本地实验证据目录，不复制进仓库。22镜像本轮仅做只读实时核验，未停止或重启任何容器。
- 本快照排除了 `__pycache__`、`.pytest_cache`、`.git`、运行日志、请求/响应数据、模型文件、容器层和 `probeep_runtime/learned-checkpoints.json`（其中含预测器权重哈希清单）。

## 如何阅读

1. 先读本文件和 `sources/probeep-r277ab-qwen-20261204/README.md`，了解实验入口和证据边界。
2. 再从 `adapter/serve_bf16.py`、`adapter/predicted_batch.py`、`probeep_runtime/sglang_prefill.py`、`probeep_runtime/qwen_learned_bridge.py` 阅读服务到预测器的调用链。
3. 对照 `scripts/audit_qwen_run.py`、`scripts/audit_qwen_layers.py` 和 `scripts/compare_qwen_c32.py` 查看审计口径。
4. 用 `sources/MT-DeepEP-upstream/` 对照上游 DeepEP 的 dispatch/combine 与编译配置；它不是 ProbeEP 改动的替代品。

## 验证状态

- 快照文件已在本机完成清单和哈希核对；未修改原始运行目录。
- 上游仓库工作树干净，基线提交为 `ca030a01450309bc4345ade8d143596e853f6068`。
- 镜像证据见 `evidence/image-transfer.md`。历史记录显示镜像曾在22完成 `installed_on_22`；本轮重新连接22时因严格 host-key 校验失败，未绕过校验，也未声称本轮重新传输成功。

## Goal 继承入口（2026-12-30）

这次分支更新只增加 Goal 交接文档，不覆盖本目录已有的源码、镜像证据和历史清单：

- [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md)：`MUSA-90035 / ProbeEP Goal` 的当前结论、数据位置、迁移状态、阅读顺序和验收边界。
- [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)：可直接复制给下一位 Agent 的接手提示词，要求先读证据、区分已确认与待核验内容，再继续工作。

GitHub 分支只保存源码、脚本、文档和轻量证据索引；完整 Qwen4 回放、日志、模型层和容器层不放入普通 Git 分支。它们的本地权威位置、归档校验值和四季青22目标目录均以 `GOAL_INHERITANCE_README.md` 为准。
