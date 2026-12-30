# MUSA-90035 / ProbeEP Goal 继承 README

更新时间：2026-12-30（Asia/Shanghai）
对应分支：`probeep/sijiqing-sync-20261224`
用途：用户重新 clone 这个 PR 后，可以只用仓库内相对路径恢复 Goal、已上传的 DIY 分析数据和接手规则。

**交接状态：已按用户指示停止分析。** 先读[交接文档](goal-inheritance/MUSA-90035/verified-20261230/HANDOFF.md)和[交接提示词](GOAL_HANDOFF_PROMPT.md)。历史核验已经完成，完整方案的分阶段论文推算尚未完成。旧版主表的删段值和 R35 择优值不作为理论或方案上界。

## Clone 后先定位

```bash
git clone -b probeep/sijiqing-sync-20261224 \
  https://github.com/Elon-yf/MT-DeepEP.git
cd MT-DeepEP
repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"
```

完整的 clone 相对路径索引见 [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)，历史绝对路径的替换规则见 [`PORTABLE_PATH_MAP.md`](PORTABLE_PATH_MAP.md)。后文的路径都以 `pkg_root` 或 `goal_root` 为根，不依赖某台机器的 `/home/...` 路径。

## 当前结论

1. 自然负载、512 条请求：未调优 EPLB（U）为 **16,710.36 ms/请求**，调优 EPLB（T）为 **14,655.04 ms/请求**，底层 EPLB 调优减少 **2,055.32 ms（12.30%）**。这部分不能归因给 ProbeEP。
2. T 配置加旧固定层 ProbeEP 原型（F）为 **14,603.44 ms/请求**，比 T 少 **51.60 ms（0.35%）**。这是局部旧原型的实测差值，不是完整 ProbeEP 设计的收益上界。
3. 完整设计没有在同一作业、同一初始状态和同一计时契约下运行。因此完整设计的客户端 TTFT 点估、相对 F 的精确差距和全局上界目前都**不可识别**，不得填成 0，也不得由组合均值倒推。
4. `cost-holdout/net-fit` 的 12 个后段留出样本中有 **7/12 个预测方向错误**。这只能约束当前预测器在该留出集上的可靠性，不能外推为全局命中率，也不能用事后 routed 结果训练后宣称在线预测收益。
5. 恢复工作时，先用论文公式、用户设计和已有负载推算阶段时间，再确定旧实现差距；不能把理论问题直接转为采集或改代码任务。

## DIY 数据现在到底上传了什么

**已上传到这个 PR 的数据（约 71 MiB，即 74.7 MB）**：

- `goal-inheritance/MUSA-90035/`：原 Goal、Goal 核对、verified-20261230 离线结果、assessment、offline-review、阶段表、推导，以及 `papers/` 下的16份上界分析参考原文 PDF。
- `goal-inheritance/full-audit-20261228/`：全量审计索引、运行索引和复核材料。
- `goal-inheritance/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md`：设计报告。
- `goal-inheritance/raw-replay-archive/`：Qwen4 原始回放完整压缩归档的4个 GitHub 分片、分片校验和重组脚本。
- `sources/probeep-r277ab-qwen-20261204/`：已提交的 ProbeEP 运行源码快照。
- `manifest.json`、`manifest.tsv`：包含上述分支内容的文件清单和 SHA256。

**明确不纳入本 PR 的外部依赖**：
- 模型文件：此前 Qwen4-35B-A3B 使用的宿主机路径为 `/data/10.121.37.13/yf-moe/lab/models/Qwen4-35B-A3B-c93e56b8`；运行时还曾通过 `/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view` 暴露模型视图。模型文件不上传 GitHub，也不作为待补数据。
- 容器层、凭据和预测器权重：同样有意排除，不要求接手 Agent 补传。

因此，当前 PR 已经是“源码 + DIY 离线分析数据 + Qwen4原始回放压缩归档分片 + 交接文档”。GitHub 分片重组后得到330,401,573字节归档；完整解包根目录为2,285,339,345字节、17,421个文件，其中Qwen4原始回放子树为2,196,699,819字节、16,152个文件；四季青22仍未完成同步。

## Clone 后的数据入口

| 内容 | clone 后相对路径 | 作用 |
|---|---|---|
| 原 Goal | `goal-inheritance/MUSA-90035/ProbeEP-Goal提示词.md` | 只读底稿，确认目标和 13 阶段 × 12 列交付格式 |
| Goal 核对 | `goal-inheritance/MUSA-90035/goal-audit-20261230/Goal核对报告.md` | 对齐结果和缺口审计 |
| 当前数字优先入口 | `goal-inheritance/MUSA-90035/verified-20261230/README.md`、`核心表.md`、`推导.md` | 冲突时优先使用 |
| 设计依据 | `goal-inheritance/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md` | 设计和论文方法 |
| 全量审计 | `goal-inheritance/full-audit-20261228/README.md` | 证据索引和复核材料 |
| 运行源码 | `sources/probeep-r277ab-qwen-20261204/` | 服务、预测、放置、搬运和审计实现 |
| 上游基线 | `sources/MT-DeepEP-upstream/` | MT-DeepEP 对照源码 |
| 文件清单 | `manifest.json`、`manifest.tsv` | 验证当前 clone 的文件和 SHA256 |
| 历史路径映射 | `PORTABLE_PATH_MAP.md` | 把旧报告里的本机路径转换成 clone 路径 |

只读复核可直接打开 [对照表](goal-inheritance/MUSA-90035/verified-20261230/comparison.csv) 和 [复算说明](goal-inheritance/MUSA-90035/verified-20261230/推导.md)。提取脚本需要外部原始归档，且会在脚本目录生成结果，单独 clone 不足以重跑。

仓库内旧报告可能保留生成时的历史绝对路径，它们是来源记录，不是 clone 后的入口；实际读取时按本表的相对路径定位同名文件。

## Qwen4 原始回放 GitHub 入口

先读 [`goal-inheritance/raw-replay-archive/README.md`](goal-inheritance/raw-replay-archive/README.md)，执行其中的 `cat`、SHA256 和 `tar --zstd -xf` 命令。解包后的原始回放入口是：

```text
goal-inheritance-20261230/sources/04-qwen4-replay/
```

## 四季青22原始数据迁移状态

- 目标主机：`worker31022` / `10.121.31.22`。
- 共享 NFS 根：`/data/10.121.37.13/`，来源为 `10.121.37.13:/data/zhouyu`。
- 计划目标目录：`/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/`。
- **状态：未完成。** 当前目录只有两个0字节`.partial`残留，没有远端完整归档、远端 SHA256 回读或原子发布回执。
- 容器内的 `/ipfs` 只是挂载路径，不能当作22宿主机目录；没有现有挂载证据时不要创建或修改容器挂载。

恢复原始回放迁移时，先检查目标目录中的 `.goal-inheritance-v2.tar.zst.partial`，再传输，最后核对远端大小、SHA256，并从目标目录回读 `README.md`。在这三项通过前，交接文档只能写“未完成”。

## 继承口径

- U、T、F 分开写：U 是未调优 EPLB，T 是调优 EPLB，F 是旧固定层 ProbeEP 原型；不能把 U→T 的收益写成 ProbeEP 独立收益。
- 自然负载、Skew100、并发 1/8/32 和512请求整体分开写；不同实验的差值不能直接相减去噪或拼成完整方案。
- 区分历史实测、离线反事实、条件推算和不可识别项。没有逐请求传导、在途尾部和最后完成时刻证据时，停止报告完整设计客户端点估。
- 原始证据只读。新分析、新脚本和新结论另建带日期的版本化目录，记录命令、配置、输入、结果和 SHA256。
- 交接提示词见 [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)。
