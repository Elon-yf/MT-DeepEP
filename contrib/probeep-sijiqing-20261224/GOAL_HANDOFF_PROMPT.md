# MUSA-90035 / ProbeEP 单一接手文档

> **这是唯一需要交给接手 Agent 的文档。** Agent 只需拿到本文件和下面的 PR 链接，就能 clone、恢复数据、理解当前进度并继续上界分析。不要再把 `GOAL_INHERITANCE_README.md` 作为第二份提示词交给 Agent；它只是 PR 内部索引。

把下面从“开始交接”到“交接结束”整段复制给接手 Agent：

```text
开始交接。

你接手的是 MUSA-90035 / ProbeEP Goal 的离线分析工作。任务资料已经放在这个 PR 中：
PR：https://github.com/Elon-yf/MT-DeepEP/pull/1
仓库：https://github.com/Elon-yf/MT-DeepEP.git
分支：probeep/sijiqing-sync-20261224

你的任务不是重新盘点整个项目，而是从这个 PR 恢复上下文，继承已经核对的证据，继续我们正在做的“ProbeEP 上界分析”：把阶段理论上界、ProbeEP 在真实约束下的作用上界、扣除成本后的预期净收益分开推导，并说明它们能否传导到客户端 TTFT。

## 1. 先拉取 PR

```bash
git clone -b probeep/sijiqing-sync-20261224 \
  https://github.com/Elon-yf/MT-DeepEP.git
cd MT-DeepEP

repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"
goal="$goal_root/MUSA-90035"
```

先核对：

```bash
git status --short --branch
git log --oneline --decorate -12
test -f "$pkg_root/manifest.json"
test -f "$pkg_root/PORTABLE_DATA_INDEX.md"
```

不要按创建者机器上的 `/home/elongao/...` 路径找文件。所有当前读取都从上述 clone-relative 路径开始。

## 2. 按这个顺序读，不要自己猜入口

先读 PR 结构和当前 Goal：

```text
$pkg_root/README.md
$pkg_root/PORTABLE_DATA_INDEX.md
$pkg_root/PORTABLE_PATH_MAP.md
$goal/README.md
$goal/assessment/derivation.md
$goal/stage-boundaries-proposal.md
$goal/reach.md
$goal/reach-boundary.md
$goal/verified-20261230/README.md
$goal/verified-20261230/核心表.md
$goal/goal-audit-20261230/Goal核对报告.md
$goal/goal-audit-20261230/ProbeEP-Goal修正稿-20261230.md
$goal/ProbeEP-Goal提示词.md
$goal_root/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md
```

需要核对论文原文时，再读：

```text
$pkg_root/UPPER_BOUND_REFERENCE_MAP.md
$goal/papers/*.pdf
```

需要看代码时，先读：

```text
$pkg_root/sources/probeep-r277ab-qwen-20261204/README.md
```

然后再进入 `adapter/`、`probeep_runtime/`、`scripts/` 和 `tests/`。不要先从单个 CSV、旧表或某个历史绝对路径推断最终结论。

## 3. 数据在哪里

PR 中已经包含：

- `sources/probeep-r277ab-qwen-20261204/`：ProbeEP 运行源码快照；
- `sources/MT-DeepEP-upstream/`：MT-DeepEP 上游基线；
- `goal-inheritance/MUSA-90035/`：原 Goal、Goal 核对、离线分析、阶段表、上界推导、复核结果和16份参考论文 PDF；
- `goal-inheritance/full-audit-20261228/`：全量审计索引和复核材料；
- `goal-inheritance/design/`：ProbeEP 设计报告；
- `goal-inheritance/raw-replay-archive/`：约2.2GB Qwen4 原始回放的4个 GitHub 分片。

如果要用 Qwen4 原始回放，先执行：

```bash
archive_dir="$goal_root/raw-replay-archive"
archive="$repo_root/goal-inheritance-20261230-v2.tar.zst"
cat "$archive_dir"/goal-inheritance-20261230-v2.tar.zst.part-* > "$archive"
test "$(stat -c %s "$archive")" = 330401573
test "$(sha256sum "$archive" | awk '{print $1}')" = 381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
tar --zstd -xf "$archive" -C "$repo_root"
```

解包后的回放入口：

```text
$repo_root/goal-inheritance-20261230/sources/04-qwen4-replay/
```

核验口径：完整解包根目录为2,285,339,345 bytes / 17,421 files；Qwen4 原始回放子树为2,196,699,819 bytes / 16,152 files。

## 4. 明确哪些东西不在 PR 里

以下是重新启动完整实机环境时可能需要的外部运行依赖，**不是待补数据**：

- Qwen4-35B-A3B 模型：`/data/10.121.37.13/yf-moe/lab/models/Qwen4-35B-A3B-c93e56b8`
- 运行时模型视图：`/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view`
- 容器镜像和容器层；
- SSH、GitHub 和主机凭据；
- 预测器权重；
- 四季青22上的运行环境和目录。

不要把这些外部路径当成 clone 后路径，也不要把模型、凭据或容器层提交到 GitHub。

四季青22状态：

```text
主机：worker31022 / 10.121.31.22
计划目录：/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/
状态：未完成验收，当前只有两个0字节.partial残留。
```

当前可用的完整原始回放副本是 GitHub 分片；22 不能写成有效数据入口。

## 5. 当前 Goal 到哪一步

原始 Goal 是：评估完整 ProbeEP 是否可能让 Qwen4-35B-A3B 自然负载的客户端 TTFT 相对未调优 EPLB 降低10%，并完成13个推理阶段×12列的证据和推导。

已核对的自然负载512条请求基线：

- **U**：16,710.36 ms/请求，未调优 EPLB；
- **T**：14,655.04 ms/请求，调优 EPLB；U→T 少2,055.32 ms（12.30%），这是底层 EPLB/配置差异，不能归因给 ProbeEP；
- **F**：14,603.44 ms/请求，T 加旧固定层 ProbeEP 原型；T→F 少51.60 ms（0.35%），这是局部旧原型实测，不能代表完整设计上界。

完整 ProbeEP 设计没有在同一作业、同一初始状态、同一路由语义和同一客户端计时契约下运行。因此，完整设计的客户端 TTFT 点估、精确净收益和完整上界仍不可识别。旧实现退化不能否定完整设计；离线情景也不能冒充实测。

`cost-holdout/net-fit` 的12个后段留出样本中有7/12个预测方向错误。这个结果只约束当前留出集的预测可靠性，不能外推为全局命中率，也不能用事后 routed 结果训练后宣称在线预测收益。

## 6. 上界分析必须以这组最新文件为准

另一 Goal 会话 `01a287d3-a6ef-7bd3-ad4d-10ee62fdbd2b` 在12/29–12/30形成了更准确的上界梳理。当前 PR 内的权威入口按这个顺序使用：

```text
$goal/assessment/derivation.md
$goal/stage-boundaries-proposal.md
$goal/reach.md
$goal/reach-method.md
$goal/headroom.csv
$goal/assessment/verification.json
```

旧的 `verified-20261230/HANDOFF.md`、旧主表中的上界数字和 `UPPER_BOUND_REFERENCE_MAP.md` 的旧映射只作历史或论文索引，不能覆盖上述最新结论。

必须继承以下口径：

1. **阶段理论上界**：固定输入、正确结果和比较终点，理想消除可避免工作和等待，但保留必要数据交付与因果依赖。
2. **ProbeEP作用上界**：进一步限制为用户设计中允许的预测、联合选址、竞争、权重预搬、Token预发、动态改派、真实路由纠偏和副本消费，并受槽位、带宽、就绪时间、在途动作和截止时间约束。
3. **预期净收益**：在可行作用上界上扣除预测错误、决策、搬运、纠偏、同步、争用、恢复和尾部成本。

同一个比较终点只能计一次。不能把 Dispatch、FFN、Combine、等待或跨层收益分别取最大后相加。

以下数字不能再被写成完整 ProbeEP 上界或净收益：

- 4,863.55 ms：删除 Dispatch/FFN/Combine 的暴露情景；
- 54.42 ms：R35 有限模式事后择优折算；
- 22.74 / 18.01 ms：含假设每启用步1 ms成本的条件情景。

论文原文只提供机制、公式、约束和适用边界，不能把其他平台的吞吐、微基准或百分比直接换成 Qwen4 客户端 TTFT。

## 7. 接手后的第一步和继续方式

读完本交接后，先输出四段短内容：

1. 你继承的 Goal 和本轮要回答的问题；
2. 按 U/T/F 分开的当前结论；
3. 仍不可识别的量、缺少的字段和这些缺口会改变什么判断；
4. 你准备先核验的最小问题，以及对应的 clone-relative 证据路径。

然后从最能改变判断的最小问题开始，继续离线推导：

- 逐阶段把论文机制、用户设计和本地 Qwen4 负载字段对应起来；
- 对每个阶段写清比较基线、终点、计时起止、分母、实测/反事实/条件推算身份；
- 先算每卡完成时刻，再传导到整层、连续40层和客户端 TTFT；
- 区分自然负载、Skew100、并发1/8/32和512条加权整体；
- 保留逻辑Top8、门控、输出、真实消费和分并发不回退约束；
- 每个数字回链到本 clone 内文件、字段、公式或脚本。

最终维护原始的13×12列：

```text
推理阶段｜基线耗时｜TTFT占比｜ProbeEP模块｜现有实验分析及结论｜实验数据推算的优化空间｜参考文献｜论文理论及推算依据｜理论优化上界｜ProbeEP作用上界｜预期净收益｜TTFT贡献
```

## 8. 停止条件

如果当前只有论文索引、暴露区间、块数/行数、事后路由或组合均值，没有同一终点和可行约束，就停在可核验的条件边界，并明确写出缺什么证据、它会改变哪项判断。

默认只做离线分析和文档更新。没有用户新的明确授权，不新增实机、不修改运行代码、不迁移22、不提交、不推送，也不覆盖旧 Goal 或原始证据。

交接结束。
```

## PR 内部索引说明

本文件是唯一给 Agent 的交接入口。`GOAL_INHERITANCE_README.md`、`PORTABLE_DATA_INDEX.md` 和 `PORTABLE_PATH_MAP.md` 只用于 PR 内部查阅；它们不再是额外的 Agent 提示词。所有 Goal 处理都从本文件开始。
