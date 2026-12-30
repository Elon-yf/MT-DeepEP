# ProbeEP逐模块分析｜MUSA-90035

[阅读页](http://127.0.0.1:18418/) · [12项总表](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/modules.csv) · [本地HTML](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/index.html) · [工作票](/home/elongao/param_test/vllm-workspace/tickets/wip/MUSA-90035-probeep-layerwise-competition.md)

**先查预搬值不值得发，再查每次评估花多少时间。** 79号机Qwen4-35B逐层诊断中，262次发起，261次就绪。99次进入新槽，其中58次比已有副本多减了最忙卡的计算块。仅用已有副本时分发前仍多3.164 ms。要检验原设计的跨层竞争，则需前移候选入口：现有546个窗口全部是本层去向决定后再取下一层方案。以上是这批数据支持的优化方向，尚未实施。

## 按问题读结果

每个模块维护问题、计算表、判断依据、优化建议、结论边界和改判条件。下表的结果链接指向含明细和来源索引的JSON，同名CSV为可读数表。

|问题|分析脚本|结果|
|---|---|---|
|每层预测来得及吗，预计减负能兑现吗|[prediction.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/prediction.py)|[时序](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/prediction.json)、[收益预测误差](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/accuracy.json)|
|是否跨层竞争，按现有候选还能多减多少|[settlement.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/settlement.py)|[取票与本层决策先后](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/competition.json)、[可用空间与真实FFN槽位行数](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/opportunity.json)|
|为什么发、没发、没被选|[decisions.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/decisions.py)|[发起前筛选](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/screen.json)、[预搬](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/transfer.json)、[真实路由](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/router.json)|
|新槽有没有用，输出是否等价|[consumption.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/consumption.py)|[实际消费与恢复](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/consumption.json)、[等价性](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/quality.json)|
|零搬运时还慢吗，最终快没快|[timing.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/timing.py)|[分发前](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/dispatch.json)、[MoE与40层配对](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/net.json)|
|能把慢归因于跨卡汇总吗|[alignment.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/alignment.py)|[同输入及计时条件](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/alignment.json)|

**怎样复查一条判断。** 在[逐次决策](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/m64-probe-20261222/goal-race34/decisions34.csv)定位frame=21、layer_id=27。对照[8卡原件](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/mirror/q4f6r-data/)的step=28，取改派前计数和候选槽位。按35槽分别向上取整到128行块、卡内求和、卡间取最大。新方案若及时可降21块，已有方案降5块。筛选跳过了这次，故少兑现16块。见opportunity的detail与screen的missed。它是并发32的一次反例，不能换算为16块的实测时间。

**边界。** 作业skew/s22rnv34，79，EP8，相同M128。base仅调优EPLB，local只在已有副本间改派，car达标就发，split再做历史筛选。时序14帧×39对，不含首层的2次发起。候选401条包含首层和不发起的对照。新槽行数是专家路由行，不等于独立Token数。每次前向的计时取40层总跨度最长的卡，C1只有两条输入各正反序一次。负数更快，正数更慢。未证明跨次等价、Token预发送、在途对账、完整跨层竞争净收益或客户端TTFT。

## 复用和维护

在本目录用系统Python执行。单项模式只输出JSON，按需复算共享同一脚本的分析项，不覆盖总表。完整导出默认在results下，也可用--out指定新目录。每个新版本保留独立结果目录；如果批次、字段或策略变了，先核对证据口径，不要去掉校验强行拼表。

```bash
/usr/bin/python3 -IB analyze.py --list
/usr/bin/python3 -IB analyze.py --module opportunity
/usr/bin/python3 -IB analyze.py
/usr/bin/python3 -IB verify.py
```

[入口](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/analyze.py)核对[作业索引](/home/elongao/.codex/reviews/probeep-full-audit-20261228/q4-run-index-v2-20261229.json)后调用模块，[阅读页生成器](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/render.py)从同一结果渲染。[清单](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/results/manifest.json)把来源短名映射到绝对路径和摘要。对照[部署代码](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/package/)、[既有表](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/m64-probe-20261222/goal-race34/)、[原始观测](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/mirror/q4f6r-data/)以及[技术报告](/home/elongao/Paper/big/doc/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md)第13、306–347行和[论文](/home/elongao/Paper/papers/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP/ieee-draft/main.tex)第517–546、565–605行。q4act.py第595–675行及q4clock.py第237–238行是判断竞争先后的直接入口。

[离线检查](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/verify.py)通过：[核验回执](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/smoke.json)。12份单项结果与全表一致，核对8卡原件、层和槽位，拒绝缺层、重复决策和错误版本。未运行GPU实验。工作区/home/elongao/param_test/vllm-workspace，main，比较基线及当前HEAD为1a3ac94d0d5cbefb3c1476fb8b8a6c8065a6d885。增量仅本地，未提交、未推送，原有其他修改保留。部署版本f6ade2cf与工作区HEAD分开。

[本机预览源](/home/elongao/param_test/vllm-workspace/generated/reader-sites/probeep-90035-modules/index.html)仅含阅读页与13份CSV。更新结果后从results复制index.html和全部CSV到该独立站点，再核对页面与附件。服务仅监听127.0.0.1。

```bash
/home/elongao/param_test/vllm-workspace/scripts/html-web-preview.sh status /home/elongao/param_test/vllm-workspace/generated/reader-sites/probeep-90035-modules/index.html
/home/elongao/param_test/vllm-workspace/scripts/html-web-preview.sh stop /home/elongao/param_test/vllm-workspace/generated/reader-sites/probeep-90035-modules/index.html
```
