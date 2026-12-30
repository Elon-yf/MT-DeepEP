# MUSA-90035｜如何从旧日志查回五项判断

[先看结论](http://127.0.0.1:18295/closure.html) · [完整离线报告](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/closure.md) · [原工作票](/home/elongao/param_test/vllm-workspace/tickets/wip/MUSA-90035-probeep-layerwise-competition.md)

以前的[12项脚本](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/module-analysis/README.md)多以第34组为固定输入。这里把“哪段代码、什么动作、哪笔时间”拆开，从同类记录恢复各自的分母。仅维护本地离线分析；没有修改运行代码、启动服务或重放模型。工作区/home/elongao/param_test/vllm-workspace，main，比较基线1a3ac94d0d5cbefb3c1476fb8b8a6c8065a6d885，新增内容未提交、未推送。

## 阅读顺序

1. [入口和比对](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/review.py)核对[索引](/home/elongao/.codex/reviews/probeep-full-audit-20261228/q4-run-index-v2-20261229.json)及原导出。[origin.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/origin.py)从[历史索引](/home/elongao/.codex/reviews/probeep-full-audit-20261228/history-20261229.json)、早期脚本、网关和服务记录重建范围。DeepSeek的正式段按两份旧脚本推断，不能证明左侧关闭或还原客户端TTFT。G17、G18看各自argv和票号，后续部署由package_job指定，不能按所属目录猜。
2. [stages.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/stages.py)处理27、28、29、33、34组，输入为各版mirror下的client、steps与8份q4clock。配对需同ID、正文、提示、标签、长度与布局，并验证反序重复。沿整段最慢卡分解，保留同卡差值和路由摘要一致层数。示例：[第34组原件](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/mirror/q4f6r-data)。
3. [physical.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/physical.py)用各自部署包TRANSFER_MODES识别29、33、34组，按动作重建8×35个槽的行数，核对FFN。每128行计块；报价还原扣除的1块；严格胜过指新方案至少减少2块且大于常驻。筛选模式分别是提高分数门槛、合并就绪确认和历史否决，不合并成一个策略。第27、28组没有这一对照条件，显式标不可用。
4. [frozen.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/frozen.py)核实35、36组冻结回放原件、分段和两两差值。只在35组检查现场判断与预填真值各卡各层动作、计数、权重字段和误差统计是否相同。第36组S是历史否决。源代码定位：[第35组](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/m64-probe-20261222/goal-prune35/replay35.py:182)、[取下一层方案](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/package/q4clock.py:237)、[新槽和常驻的选择](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/package/pair_device.py:51)。
5. [clients.py](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/clients.py)按请求配对，TTFT和完成时间分别计算。自然负载核对答案，合成偏载不把答案匹配率当0。原基准是未调优EPLB，增量参照是调优EPLB，不从设备区间估客户端速度。

## 复算和检查

在本目录执行，不导入服务代码。默认输出到results。第二条适用于采用相同格式的已索引W系列，可更换作业名；更换路径用--index和--out。新策略必须先核对取票、评分口径和实际开关，不按字母直接套旧解释。

```bash
/usr/bin/python3 -IB review.py
/usr/bin/python3 -IB review.py --job skew/s22rnv33 --out /tmp/probeep-review-single
```

[检查摘要](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/checked.json)记录了66个历史原件、1,504项部署文件、9组客户端、76条前向、144份回放配对、3,840个同动作卡层对。单独复算33组得到相同结果，1次未发布的取票与明确空票分开。[异常检查](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/smoke.json)验证缺层、时间不守恒、布局冲突、缺重复、重复请求和摘要错误均拒绝。完整性只对有原件的范围成立。

[来源](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/origin.json) · [逐卡分段与决策](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/stages.json) · [冻结回放](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/frozen.json) · [早期客户端及目标推算](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/clients.json) · [9组对照](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/matrix.json) · [原始日志及源码定位](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/作业映射.csv)。
