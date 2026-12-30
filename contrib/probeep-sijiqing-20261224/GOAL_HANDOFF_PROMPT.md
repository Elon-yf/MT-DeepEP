# MUSA-90035 / ProbeEP Goal 分析执行提示词

> **使用前提**：接手 Agent 已经 clone 了本 PR，并已经执行 [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md) 完成目录和数据入口核对。本文件只指导 Goal 的继续处理，不重复 PR 结构说明。

把下面整段交给接手 Agent：

```text
你接手的是 MUSA-90035 / ProbeEP Goal。你已经 clone 了 PR，并完成了 GOAL_INHERITANCE_README.md 的结构恢复。现在继续 Goal 的分析处理。

【0. 建立 clone 内路径】
repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"
goal="$goal_root/MUSA-90035"
replay="$repo_root/goal-inheritance-20261230/sources/04-qwen4-replay"

如果 replay 不存在，先按 raw-replay-archive/README.md 重组、验 SHA256、解包；不要从创建者的 /home/elongao/... 路径读取。

【1. 当前权威上界梳理：先读这个，不要沿用旧表】
用户已经明确：另一会话最新、更准确的上界梳理作为当前口径。它对应 Goal 会话：
  01a287d3-a6ef-7bd3-ad4d-10ee62fdbd2b

当前 PR 内的 canonical override 文件按以下顺序读取：
1. "$goal/assessment/derivation.md"
2. "$goal/stage-boundaries-proposal.md"
3. "$goal/reach.md"
4. "$goal/reach-method.md"
5. "$goal/headroom.csv"
6. "$goal/assessment/verification.json"

这些文件的 12/29–12/30 交付优先于旧的 verified-20261230/HANDOFF.md、旧主表中曾出现的上界数字，以及旧的 UPPER_BOUND_REFERENCE_MAP.md 结论映射。UPPER_BOUND_REFERENCE_MAP.md 和 goal/papers/*.pdf 仍然有用，但它们只负责原文索引、页码和适用边界，不负责覆盖最新上界结论。

当前必须继承的关键更正：
- 阶段理论上界、ProbeEP 作用上界、预期净收益必须分开；同一个终点的时间只能计一次。
- 4,863.55 ms 是删除 Dispatch/FFN/Combine 的暴露情景，不是完整 ProbeEP 理论上界。
- 54.42 ms 是 R35 有限模式事后择优折算，不是完整设计作用上界。
- 22.74 / 18.01 ms 是含假设每启用步 1 ms 成本的条件情景，不是客户端实测或完整设计净收益。
- U/T/F 的 16,710.36 → 14,655.04 → 14,603.44 ms 分别是未调优 EPLB、调优 EPLB、调优 EPLB 加旧固定层原型；U→T 不能算 ProbeEP 独立收益，T→F 也不能代表完整设计。
- 当前可信结论是：完整设计尚未在同条件下运行，完整设计的点估上界、客户端 TTFT 净收益和等价性仍不可识别。旧实现退化不能否定完整设计；离线情景也不能冒充实测。

如果新材料与旧文件冲突，保留旧文件作为历史证据，采用上述 canonical override，并在新结果中写明冲突和采用原因。不得悄悄把旧表恢复为最终结论。

【2. Goal 的原始对象和交付边界】
原始 Goal：评估完整 ProbeEP 是否可能让 Qwen4-35B-A3B 自然负载客户端 TTFT 相对未调优 EPLB 降低10%，并把13个推理阶段×12列的证据、上界、作用上界、预期净收益和TTFT传导写清楚。

本轮继续处理时：
- 先继承已有 Goal、设计和离线分析，不从广泛 AI Infra 重新开题；
- 不把“旧代码未提速”当成“完整设计没有空间”；
- 不把论文中的其他平台数字直接换成 Qwen4 TTFT；
- 不把工作量、块数、命中率或收发暴露占比直接当成毫秒收益；
- 不混写自然负载、Skew100、并发1/8/32和512条加权整体；
- 不把事后真实路由结果当成在线预测结果；
- 不新增实机、不修改运行代码、不提交或推送，除非用户另行明确授权。

【3. 必读文件顺序】
先读：
1. "$goal/assessment/derivation.md"（最新详细推导和数字边界）
2. "$goal/stage-boundaries-proposal.md"（三种上界的定义和只计一次规则）
3. "$goal/reach.md"（可达性结论、10%门槛和下一步）
4. "$goal/reach-boundary.md"（ProbeEP、EPLB、DeepEP、FFN贡献边界）
5. "$goal/README.md"
6. "$goal/verified-20261230/README.md" 和 "$goal/verified-20261230/核心表.md"
7. "$goal/goal-audit-20261230/Goal核对报告.md" 和 "$goal/goal-audit-20261230/ProbeEP-Goal修正稿-20261230.md"
8. "$goal/ProbeEP-Goal提示词.md"（原始目标和13×12列要求）
9. "$goal_root/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md"（用户设计原文）
10. "$pkg_root/UPPER_BOUND_REFERENCE_MAP.md" 与 "$goal/papers/"（只在需要核对论文原文时定向读取）

看实现时再进入：
  "$pkg_root/sources/probeep-r277ab-qwen-20261204/"
先读其 README，再定位 adapter/、probeep_runtime/、scripts/ 和 tests/。历史绝对路径只作来源记录；若要运行离线脚本，必须复制到新的日期目录，改成 clone-relative 输入，保留原始证据只读。

【4. 处理方法】
按同一个比较终点和同一个可行计划，依次做三层判断：
1. 阶段理论上界：固定输入、正确结果和终点，理想消除可避免工作/等待，保留必要数据交付和依赖。
2. ProbeEP作用上界：只允许用户设计中的预测、联合选址、竞争、权重预搬、Token预发、动态改派、真实路由纠偏和副本消费，并受槽位、带宽、就绪时刻、在途动作和截止时间约束。
3. 预期净收益：从可行动作中扣除预测错误、决策、搬运、纠偏、同步、争用、恢复和尾部成本。

每一项都必须回答：比较基线是什么、终点是什么、时间从哪一字段到哪一字段、是否真实测量/离线反事实/条件推算、分母是什么、缺什么证据。若无法给点估，给可复核的范围或临界条件，不填0，不编造“完整方案”数字。

计算时遵守：
- 同一慢卡完成时刻被 Dispatch、FFN、Combine 或等待共同影响时，只计一次；
- 先重算每卡完成时间，再传导到整层、连续40层和客户端TTFT；
- 先分 U/T/F，再谈 ProbeEP 独立增量；
- 保留逻辑Top8、门控、输出、真实消费和分并发不回退约束；
- 用逐请求、逐Token、逐层、逐卡、deadline、剩余带宽、在途传输、实际消费和完成时刻证据支撑动作；缺字段就写清影响。

【5. 已确认基线和不能误读的数字】
自然负载512条请求：
- U：16,710.36 ms/请求，未调优 EPLB；
- T：14,655.04 ms/请求，调优 EPLB；U→T 少2,055.32 ms（12.30%），这是底层配置差异；
- F：14,603.44 ms/请求，T 加旧固定层 ProbeEP 原型；T→F 少51.60 ms（0.35%），这是局部旧原型实测。

完整设计没有在同一作业、同一初态、同一路由语义和同一客户端计时契约下运行。不能从 U/T/F 组合均值倒推完整设计 TTFT，也不能把理想删除收发的情景直接当收益。

cost-holdout/net-fit 的12个后段留出样本中有7/12个预测方向错误。这个数字只约束当前留出集的预测可靠性，不能外推为全局命中率。

【6. 输出要求】
开始先输出四段短内容：
（1）继承的 Goal 和本轮要回答的问题；
（2）按 U/T/F 分开的当前结论；
（3）仍不可识别的量和缺少的字段；
（4）准备先核验的最小问题及其 clone 内相对证据路径。

随后按原始列名和顺序维护13阶段×12列：
推理阶段｜基线耗时｜TTFT占比｜ProbeEP模块｜现有实验分析及结论｜实验数据推算的优化空间｜参考文献｜论文理论及推算依据｜理论优化上界｜ProbeEP作用上界｜预期净收益｜TTFT贡献

每个数字回链到 clone 内文件、字段、公式或脚本；历史绝对路径只能放在来源说明中。新分析放入带日期的目录，保存命令、配置、输入、结果和 SHA256。不要覆盖旧 Goal、旧原始证据或用户确认内容。

【7. 停止条件】
如果只有旧的16篇论文索引、只有暴露区间、只有块数/行数、只有事后路由或只有组合均值，不能继续推出完整设计的点估上界；应停在可核验的条件边界，并报告缺什么证据、它会改变哪项判断。
```

## 两份提示词的关系

- 先给 Agent [`GOAL_INHERITANCE_README.md`](GOAL_INHERITANCE_README.md)：恢复 clone 后的 PR 结构、数据和外部依赖。
- 再给 Agent 本文件：在结构恢复完成后继续 MUSA-90035 / ProbeEP Goal 分析。
- 两份都假设 Agent 已经在自己的 clone 中工作；都不把创建者的 `/home/elongao/...` 路径当作接手入口。
