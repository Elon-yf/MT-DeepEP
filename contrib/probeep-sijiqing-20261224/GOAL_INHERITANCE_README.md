# MUSA-90035 / ProbeEP Goal 继承 README

更新时间：2026-12-30（Asia/Shanghai）
对应 GitHub 分支：`probeep/sijiqing-sync-20261224`
仓库：`Elon-yf/MT-DeepEP`
用途：让下一位 Agent 直接知道 Goal 是什么、当前做到哪里、完整数据在哪里，以及哪些结论不能越过证据边界。

## 先看结论

当前可以继承的结论只有以下范围：

1. 在自然负载、512 条请求的历史回放中，未调优 EPLB（U）为 **16,710.36 ms/请求**，调优 EPLB（T）为 **14,655.04 ms/请求**，底层 EPLB 调优减少 **2,055.32 ms（12.30%）**。这部分不能归因给 ProbeEP。
2. 在 T 配置上打开旧固定层 ProbeEP 原型（F）为 **14,603.44 ms/请求**，比 T 少 **51.60 ms（0.35%）**。这是旧版局部原型的实测差值，不是完整 ProbeEP 设计的收益上界。
3. 完整设计没有在同一作业、同一初始状态和同一计时契约下运行。因此，完整设计的客户端 TTFT 点估、相对 F 的精确差距和全局上界目前都**不可识别**，不得填成 0、不得由组合均值倒推。
4. `cost-holdout/net-fit` 的 12 个后段留出样本有 **7/12 个预测方向错误**。这个结果只能约束当前预测器在该留出集上的可靠性，不能外推成全局命中率，也不能用事后 routed 结果训练后再宣称在线预测收益。
5. 下一步最小闭环是同初态、同请求、同路由语义的对照：逐请求、逐 token/layer/card 记录候选、目的卡、deadline、剩余带宽、在途传输、实际消费、完成时刻和客户端 TTFT；先把“提前准备”和“提交前确认”拆开，再评估跨层竞争。

## 这个分支保存什么

本分支的 `contrib/probeep-sijiqing-20261224/` 是源码和轻量证据快照，不是完整运行数据仓库。已有内容保持不变，包含：

- `sources/probeep-r277ab-qwen-20261204/`：R277AB Qwen ProbeEP 适配源码、运行时、脚本和测试。
- `sources/MT-DeepEP-upstream/`：上游 MT-DeepEP 源码基线，快照提交为 `ca030a01450309bc4345ade8d143596e853f6068`。
- `evidence/`：镜像摘要、22 实时核验回执和历史传输说明。
- `manifest.json`、`manifest.tsv`：上述 Git 快照的文件清单和 SHA256。
- `GOAL_INHERITANCE_README.md`：本继承说明。
- `GOAL_HANDOFF_PROMPT.md`：接手提示词。

GitHub 中**不包含**完整模型文件、容器层、凭据、运行日志、请求响应原件、预测器权重和约 2.2 GB 的 Qwen4 原始回放树。不要把 GitHub 中的源码快照误当成全部实验数据。

## 所有数据的权威位置

| 内容 | 本地绝对路径 | 状态与用途 |
|---|---|---|
| 原 Goal | `/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/ProbeEP-Goal提示词.md` | 只读底稿；不得用本 README 重新定义 Goal |
| Goal 核对报告 | `/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/goal-audit-20261230/Goal核对报告.md` | 本轮对齐和缺口审计 |
| 已核验离线结果 | `/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/verified-20261230/` | 当前数字优先入口；冲突时优先这里 |
| 设计报告 | `/home/elongao/Paper/big/doc/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md` | 设计和论文方法依据 |
| 全量审计 | `/home/elongao/.codex/reviews/probeep-full-audit-20261228/` | 历史证据索引和复核材料 |
| ProbeEP 运行源码 | `/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/` | 运行/复现物理工作树 |
| Qwen4 原始回放 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/` | 完整原件，约 2.2 GB、16,152 个文件；只读使用 |
| 本地 Goal 继承包目录 | `/home/elongao/.codex/reviews/goal-inheritance-20261230/goal-inheritance-20261230/` | 已整理的可恢复目录 |
| 当前本地压缩归档 | `/home/elongao/.codex/reviews/goal-inheritance-20261230/goal-inheritance-20261230-v2.tar.zst` | 330,401,573 bytes；SHA256 `381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582` |
| 迁移回执 | `/home/elongao/.codex/reviews/goal-inheritance-20261230/goal-inheritance-20261230/metadata/TRANSFER_RECEIPT.md` | 记录22目标、传输尝试和恢复规则 |

### 四季青22目标

- 主机：`worker31022` / `10.121.31.22`。
- 共享 NFS 根：`/data/10.121.37.13/`，已核验来源为 `10.121.37.13:/data/zhouyu`。
- 计划目标目录：`/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/`。
- 容器里出现的 `/ipfs` 只是容器挂载路径，不能当作22宿主机目录；不要自行创建或改容器挂载。
- **迁移状态：未完成验收。** 大归档传输曾在交互 SSH 大块输入阶段中断；当前没有远端完整归档、远端 SHA256 回读或原子发布回执。恢复时先检查 `.goal-inheritance-v2.tar.zst.partial`，传完后必须核对远端大小、SHA256，并回读目标 `README.md`。

## 推荐阅读顺序

1. 读本文件，先掌握结论、数据位置和不能越过的边界。
2. 读 [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)，按其中的交接规则开始新会话。
3. 回到原 Goal `ProbeEP-Goal提示词.md`，确认目标、13 阶段 × 12 列交付格式，以及“只做本地离线分析、不新增实机、不改运行代码”的原约束。
4. 读 `verified-20261230/README.md`、`核心表.md`、`推导.md`，再读 `goal-audit-20261230/Goal核对报告.md`。
5. 需要看实现时，先读本分支 `sources/probeep-r277ab-qwen-20261204/README.md`，再按 `adapter/serve_bf16.py`、`adapter/predicted_batch.py`、`probeep_runtime/sglang_prefill.py`、`probeep_runtime/qwen_learned_bridge.py` 追调用链。
6. 只有在上述入口无法回答具体数字时，才进入原始回放树；每个引用数字必须能回到作业、配置、原始字段和计时边界。

## 继承时必须保持的口径

- U、T、F 分开写：U 是未调优 EPLB，T 是调优 EPLB，F 是旧固定层 ProbeEP 原型。不能把 U→T 的收益写成 ProbeEP 独立收益。
- 自然负载、Skew100、并发 1/8/32 和 512 请求整体汇总分开写；不同实验的差值不能直接相减去噪或拼成完整方案。
- 区分历史实测、离线反事实、条件推算和不可识别项。没有逐请求传导、在途尾部和最后完成时刻证据时，停止报告完整设计客户端点估。
- 真实路由只用于纠偏和验收，不能事后拿来训练预测器后再作为在线预测证据。
- 不修改本继承包里的原始证据。新分析、新脚本和新结论另建带日期的版本化目录，记录命令、配置、输入、结果和 SHA256。
- 未获得新的明确授权，不新增实机采集、不改运行代码、不覆盖旧 Goal、不提交或推送其他内容。

## 下一步的最小可验收结果

下一位 Agent 不需要先重做全量盘点，先完成一份同初态对照表：

1. 固定同一请求、token、layer、card 和初始布局。
2. 对每个候选记录预测时刻、真实路由时刻、提交时刻、完成时刻、deadline、剩余带宽、在途状态和实际消费。
3. 把“提前准备”与“提交前确认”分别计时，避免把离线表格生成时间冒充在线收益。
4. 分开报告 dispatch、专家搬运、FFN、combine、同步等待、尾部和客户端 TTFT；同一段等待只计一次。
5. 如果字段不足以识别完整设计收益，交付条件线、敏感性或“不可识别”的理由，不填假数。

交接提示词已把上述要求写成可直接复制的文本：[`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)。
