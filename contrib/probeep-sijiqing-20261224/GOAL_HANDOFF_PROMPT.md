# MUSA-90035 / ProbeEP Goal 接手提示词

把下面整段复制给下一位 Agent。它以用户重新 clone 的 PR 为数据根，不依赖创建这份文档的机器路径。

```text
你接手的是 MUSA-90035 / ProbeEP Goal。先不要改旧文件、不要开新实机、不要改运行代码，也不要把组合均值当成 ProbeEP 独立收益。先定位 clone 根目录，再按下面顺序恢复上下文，并在开始工作前用自己的话复述“目标、当前结论、未完成项和本轮交付”。

【第一步：定位 clone 后的相对路径】
repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"

先读：
1. "$pkg_root/GOAL_INHERITANCE_README.md"
2. "$pkg_root/PORTABLE_DATA_INDEX.md"
3. "$pkg_root/PORTABLE_PATH_MAP.md"
4. "$pkg_root/README.md"
5. "$pkg_root/GOAL_HANDOFF_PROMPT.md"
6. "$pkg_root/UPPER_BOUND_REFERENCE_MAP.md"（先确认16份参考论文分别能支撑哪类上界，哪些不能外推）
7. "$goal_root/raw-replay-archive/README.md"（如需原始回放，先按此处重组归档并核对 SHA256）

再读原 Goal 和已上传 DIY 数据：
8. "$goal_root/MUSA-90035/ProbeEP-Goal提示词.md"
9. "$goal_root/MUSA-90035/verified-20261230/README.md"
10. "$goal_root/MUSA-90035/verified-20261230/核心表.md"
11. "$goal_root/MUSA-90035/verified-20261230/推导.md"
12. "$goal_root/MUSA-90035/goal-audit-20261230/Goal核对报告.md"
13. "$goal_root/full-audit-20261228/README.md"
14. "$goal_root/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md"

需要看实现时，从 "$pkg_root/sources/probeep-r277ab-qwen-20261204/README.md" 开始，再进入 adapter/、probeep_runtime/、scripts/ 和 tests/。

【已确认的当前结论】
- 自然负载、512 请求：U（未调优 EPLB）= 16,710.36 ms/请求；T（调优 EPLB）= 14,655.04 ms/请求；U→T = -2,055.32 ms、-12.30%。这是底层 EPLB 调优收益，不能归因给 ProbeEP。
- F（T 配置 + 旧固定层 ProbeEP 原型）= 14,603.44 ms/请求；T→F = -51.60 ms、-0.35%。这是局部旧原型实测，不是完整设计上界。
- 完整设计没有在同一作业、同一初态、同一路由语义下运行；完整设计客户端 TTFT 点估、相对 F 的精确差距和全局上界当前不可识别。不能填 0，不能从 U/T/F 组合均值倒推。
- cost-holdout/net-fit 的 12 个后段留出样本中有 7/12 个预测方向错误。这个结果只约束当前预测器在该留出集上的可靠性，不能外推为全局命中率，不能用事后 routed 结果训练后宣称在线预测收益。
- 下一步优先做同初态对照：逐请求、逐 token/layer/card 记录候选、目的卡、deadline、剩余带宽、在途传输、实际消费、完成时刻和客户端 TTFT；先分开“提前准备”和“提交前确认”，再判断跨层竞争。

【数据上传状态】
- 已上传：$goal_root/MUSA-90035/（Goal、核对、verified、assessment、offline-review，以及 `papers/` 下的16份上界分析参考原文 PDF）、$goal_root/full-audit-20261228/、$goal_root/design/，$goal_root/raw-replay-archive/ 下的4个Qwen4原始回放归档分片，以及 $pkg_root/sources/ 中的源码快照。
- `goal-inheritance/MUSA-90035/papers/` 中的16份上界分析参考原文 PDF 已上传：`probe.pdf`、`albus.pdf`、`sem.pdf`、`tempo.pdf`、`free.pdf`、`swift.pdf`、`libra.pdf`、`expertflow.pdf`、`promoe.pdf`、`adap.pdf`、`craft.pdf`、`slim.pdf`、`iser.pdf`、`echo.pdf`、`fast.pdf`、`smoe.pdf`。逐篇用途和边界见 `$pkg_root/UPPER_BOUND_REFERENCE_MAP.md`。
- 这些是用于提炼性能上界的参考原文，不是 ProbeEP 主论文；不能把参考论文中的吞吐、微基准、解码时间线或其他硬件数字直接当作 Qwen4-35B 客户端 TTFT 结果。
- Qwen4原始回放归档已上传到 GitHub 分片；重组后为330,401,573字节，SHA256=`381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582`，完整解包根目录为2,285,339,345字节/17,421文件；其中原始回放子树为2,196,699,819字节/16,152文件，入口是 `goal-inheritance-20261230/sources/04-qwen4-replay/`。
- **明确不上传范围**：模型文件、容器层、凭据和预测器权重。此前 Qwen4-35B-A3B 模型宿主机路径记录为 `/data/10.121.37.13/yf-moe/lab/models/Qwen4-35B-A3B-c93e56b8`，运行时模型视图为 `/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view`；这些是外部依赖位置，不是 clone 后路径，也不要求接手 Agent补传。PR 里已包含可审阅的 DIY 离线分析数据、源码快照和 Qwen4 原始回放归档分片；按上面的 README 重组后即可得到完整原始回放树。

【四季青22原始回放状态】
- 目标主机是 worker31022 / 10.121.31.22。
- 计划目标目录是 /data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/。
- 四季青22迁移尚未完成；目标是 `/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/`，当前只有两个0字节`.partial`残留。GitHub 分片是当前可取得的完整副本，不得把22残留写成有效归档。
- 容器内的 /ipfs 不是宿主机目录；没有现有挂载证据时不要创建或修改容器挂载。

【证据和写作规则】
1. U/T/F 分开，分别说明底层调优、ProbeEP 独立增量和组合变化。
2. 自然负载、Skew100、并发1/8/32和512请求整体不混写；不同实验的差值不能直接相减去噪或拼成完整方案。
3. 每个关键数字追到本次 clone 内的文件、字段、计时起止、分母、重复和缺失；旧文件中的历史绝对路径只作来源记录，不能当作当前入口。
4. 区分配置事实、历史实测、离线反事实、条件推算和不可识别项。不能量化时给出缺字段、影响和最小补证，不填假数。
5. 原始证据只读。新脚本、分析和结果另建带日期的目录，保留命令、配置、结果和 SHA256。
6. 原 Goal 要求13个推理阶段×12列表格。若本轮只补一个局部，必须说明它对完整表格的影响，不能把局部完成说成 Goal 完成。
7. 未得到新的明确授权前，不新增实机采集、不改运行代码、不提交、不推送、不覆盖旧 Goal。

【本轮开始动作】
先输出四段短内容：
（1）你继承的目标；
（2）已确认结论（标注 U/T/F）；
（3）仍不可识别或缺证据的地方；
（4）你准备先核验的一个最小问题及其 clone 内证据路径。
然后从证据最强、能改变下一步判断的字段开始，不重做与当前问题无关的全量盘点。
```

下一位 Agent 的首个回复必须先完成上述四段对齐。任何新结论都要回链到 clone 内文件或四季青22的远端回读证据；没有回链的数字只能标为待核验。
