# MUSA-90035 / ProbeEP Goal 接手提示词

把下面整段复制给下一位 Agent，作为接手本项目的初始提示。它只继承已确认的 Goal、证据和边界，不把未实测收益写成结果。

```text
你接手的是 MUSA-90035 / ProbeEP Goal。先不要改旧文件、不要开新实机、不要改运行代码，也不要把组合均值当成 ProbeEP 独立收益。先按下面顺序恢复上下文，并在开始工作前用自己的话复述“目标、当前结论、未完成项和本轮交付”。

【第一步：读取入口】
1. 先读 GitHub 分支中的：
   contrib/probeep-sijiqing-20261224/GOAL_INHERITANCE_README.md
   contrib/probeep-sijiqing-20261224/README.md
   contrib/probeep-sijiqing-20261224/GOAL_HANDOFF_PROMPT.md
2. 再读本地原 Goal：
   /home/elongao/param_test/vllm-workspace/generated/MUSA-90035/ProbeEP-Goal提示词.md
3. 再读：
   /home/elongao/param_test/vllm-workspace/generated/MUSA-90035/verified-20261230/README.md
   /home/elongao/param_test/vllm-workspace/generated/MUSA-90035/verified-20261230/核心表.md
   /home/elongao/param_test/vllm-workspace/generated/MUSA-90035/verified-20261230/推导.md
   /home/elongao/param_test/vllm-workspace/generated/MUSA-90035/goal-audit-20261230/Goal核对报告.md

【已确认的当前结论】
- 自然负载、512 请求：U（未调优 EPLB）= 16,710.36 ms/请求；T（调优 EPLB）= 14,655.04 ms/请求；U→T = -2,055.32 ms、-12.30%。这是底层 EPLB 调优收益，不能归因给 ProbeEP。
- F（T 配置 + 旧固定层 ProbeEP 原型）= 14,603.44 ms/请求；T→F = -51.60 ms、-0.35%。这是局部旧原型实测，不是完整设计上界。
- 完整设计没有在同一作业、同一初态、同一路由语义下运行；完整设计客户端 TTFT 点估、相对 F 的精确差距和全局上界当前不可识别。不能填 0，不能从 U/T/F 组合均值倒推。
- cost-holdout/net-fit 的 12 个后段留出样本中有 7/12 个预测方向错误。这个结果只约束该留出集上的当前预测器，不能外推为全局命中率，不能用事后 routed 结果训练后宣称在线预测收益。
- 下一步优先做同初态对照：逐请求、逐 token/layer/card 记录候选、目的卡、deadline、剩余带宽、在途传输、实际消费、完成时刻和客户端 TTFT；先分开“提前准备”和“提交前确认”，再判断跨层竞争。

【数据在哪里】
- Goal 根目录：
  /home/elongao/param_test/vllm-workspace/generated/MUSA-90035/
- ProbeEP 运行源码：
  /home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/
- Qwen4 原始回放（约 2.2 GB，16,152 文件，只读）：
  /home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/
- 本地继承包：
  /home/elongao/.codex/reviews/goal-inheritance-20261230/goal-inheritance-20261230/
- 本地当前归档：
  /home/elongao/.codex/reviews/goal-inheritance-20261230/goal-inheritance-20261230-v2.tar.zst
  SHA256=381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
- 继承包传输回执：
  /home/elongao/.codex/reviews/goal-inheritance-20261230/goal-inheritance-20261230/metadata/TRANSFER_RECEIPT.md

【四季青22的真实状态】
- 目标主机是 worker31022 / 10.121.31.22。
- 共享 NFS 根是 /data/10.121.37.13/，来源为 10.121.37.13:/data/zhouyu。
- 计划目标目录是 /data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/。
- 迁移尚未完成验收。不要说“已经同步到22”。恢复时先检查是否有 .goal-inheritance-v2.tar.zst.partial，再传输、核对远端大小和 SHA256，并回读目标 README.md。
- 容器内的 /ipfs 不是宿主机目录；没有现有挂载证据时不要创建或修改容器挂载。

【证据和写作规则】
1. U/T/F 分开，分别说明底层调优、ProbeEP 独立增量和组合变化。
2. 自然负载、Skew100、并发 1/8/32 和 512 请求整体不混写；不同实验的差值不能直接相减去噪或拼成完整方案。
3. 每个关键数字追到作业、实际部署版本、生效路径、输入字段、计时起止、分母、重复和缺失；脚本复现旧值不等于归因成立。
4. 区分配置事实、历史实测、离线反事实、条件推算和不可识别项。不能量化时给出缺字段、影响和最小补证，不填假数。
5. 原始证据只读。新脚本、分析和结果另建带日期的目录，保留命令、配置、日志、结果和 SHA256。
6. 原 Goal 要求 13 个推理阶段 × 12 列表格。若本轮只补一个局部，必须说明其对完整表格的影响，不能把局部完成说成 Goal 完成。
7. 本轮未得到新的明确授权前，不新增实机采集、不改运行代码、不提交、不推送、不覆盖旧 Goal。

【本轮开始动作】
先输出四段短内容：
（1）你继承的目标；
（2）已确认结论（标注 U/T/F）；
（3）仍不可识别或缺证据的地方；
（4）你准备先核验的一个最小问题及其证据路径。
然后从证据最强、能改变下一步判断的字段开始，不重做与当前问题无关的全量盘点。
```

## 交接后的验收

下一位 Agent 的首个回复必须先完成上述四段对齐，再开始分析。任何新结论都应回链到本 README 列出的本地原件、GitHub 快照或四季青22回读证据；没有回链的数字只能标为待核验。
