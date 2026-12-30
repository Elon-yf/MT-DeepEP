# ProbeEP 上界分析参考原文映射

本文件回答“`papers/`里的参考 PDF 分别用于上界分析的哪一部分”。它只整理**参考论文原文**，不是 ProbeEP 主论文，也不是完整设计已经实现的证明。每一篇论文的原文页码、公式、图表和比较对象以 [`goal-inheritance/MUSA-90035/literature-map.md`](goal-inheritance/MUSA-90035/literature-map.md) 为准。

## 原文 PDF 与上界分量

| clone 后相对路径 | 原文/简称 | 用于提炼的上界分量 | 不能直接推出 |
|---|---|---|---|
| `goal-inheritance/MUSA-90035/papers/probe.pdf` | PROBE | 逐层预测、联合副本与分配、分段预搬、瓶颈卡向空闲卡改派，以及最慢卡/Combine等待时间线。 | 不能证明独立 Token 预发、误发补救或 Prefill/客户端 TTFT 收益；图10是解码时间线。 |
| `goal-inheritance/MUSA-90035/papers/albus.pdf` | Albus | 双缓冲、分段权重搬运和必要等待，用于预搬与前台计算的重叠窗口/排程上界。 | 其他部署和局部路由偏好不能直接换成本硬件、逻辑 TopK 不变的收益。 |
| `goal-inheritance/MUSA-90035/papers/sem.pdf` | Sem-MoE | 联合词元负载与跨组激活；仅取 Attention-TP Reduce-Scatter 内的 Token 重排，用于 Dispatch+Combine 通信量/时间上界。 | 不能当作独立 Token 预发实测、整层降幅或客户端 TTFT 降幅。 |
| `goal-inheritance/MUSA-90035/papers/tempo.pdf` | TEMPO | 给定各卡份额后按来源节点分配，用于副本消费、目的地选择和来源亲和上界。 | 原文是吞吐对照，不能换成 TTFT；各卡总调用量不能替代来源分配效果。 |
| `goal-inheritance/MUSA-90035/papers/free.pdf` | FreeBalance | 按链路估时并预留安全余量，用于权重预搬“按时就绪”的上界和通信窗口估计。 | 它交换权重而不增加副本；必须扣除并发复制拖慢前台计算的成本。 |
| `goal-inheritance/MUSA-90035/papers/swift.pdf` | SwiftEP | DeepEP 路径中节点内先合并再回传，用于 Dispatch/Combine 往返通信量的条件上界/下界判断。 | 不涉及预测；提前发输入不能替代结果回传，也不能直接推出 TTFT 加速。 |
| `goal-inheritance/MUSA-90035/papers/libra.pdf` | Libra | 复用下层门控预测上层专家，用于逐层预测提前量上界。 | 预测到专家不等于预测到来源卡、调用量或首次使用时间。 |
| `goal-inheritance/MUSA-90035/papers/expertflow.pdf` | ExpertFlow | 从提示一次估计多层专家，用于多层预测/预取提前上界。 | 一次多层预测与逐层滚动不同，未证明真实 Token 路由、来源和使用时点准确。 |
| `goal-inheritance/MUSA-90035/papers/promoe.pdf` | ProMoE | 在传输块边界优先确定缺失权重、清除同层过期队列，用于真实路由到达后的队列纠偏/优先级上界。 | 不处理已发 Token 前转、重复执行或唯一归并。 |
| `goal-inheritance/MUSA-90035/papers/adap.pdf` | AdapMoE | 估计未命中后的加载量，用于命中/未命中和新增副本的候选价值、剩余搬运成本上界。 | 成本估计不能直接变成节省毫秒；还要核对按时就绪、真实调用和资源争用。 |
| `goal-inheritance/MUSA-90035/papers/craft.pdf` | CRAFT | 在总副本预算下选择各层副本数，用于有限副本预算的资源分配/背包上界。 | 未包含本次在途传输、两端带宽、剩余字节和截止时刻竞争。 |
| `goal-inheritance/MUSA-90035/papers/slim.pdf` | SlimCaching | 共同激活带来的组合收益，用于联合动作的非加和收益上界。 | 必须按整组目的地、最忙卡和最晚完成时刻重算，不能把单专家节省相加。 |
| `goal-inheritance/MUSA-90035/papers/iser.pdf` | ISER-MoE | 并发复制导致执行区间延长，用作“重叠并非免费”的干扰惩罚项。 | GB200 单域 EP8 的 +36.3%/+2.0% 不是本 MUSA 硬件的损耗系数。 |
| `goal-inheritance/MUSA-90035/papers/echo.pdf` | EchoMoE | 请求负载会改变 TTFT，用于把请求接入/排队与 Prefill 机制收益分开的基线提示。 | 不证明 ProbeEP 减少排队，也不提供 ProbeEP 上界。 |
| `goal-inheritance/MUSA-90035/papers/fast.pdf` | FAST | 用流量矩阵行/列区分发送端和接收端，对已知流量的完成时间建模，用于共享网络收发瓶颈的静态上界。 | 只是缺口查阅，不能替代在线预测需求竞争。 |
| `goal-inheritance/MUSA-90035/papers/smoe.pdf` | SMoE | 清除加载队列中的错误专家、插入正确专家，用于误预测后的队列修正/补救开销边界。 | 不解决跨卡已发 Token 前转和唯一归并。 |

## 两个基线说明文件

- `goal-inheritance/MUSA-90035/papers/eplb.md`：EPLB 原生负载均衡基线，不是独立参考论文 PDF。
- `goal-inheritance/MUSA-90035/papers/lplb.md`：批内分配基线/项目说明，不是独立参考论文 PDF。

## 统一使用边界

这些 PDF 只提供上界推导中的一个机制分量或惩罚项。正式写入 ProbeEP 结果时必须继续区分：配置事实、历史实测、离线反事实、条件推算和不可识别项；不能把论文中的吞吐、微基准、解码时间线或其他硬件数字直接换算成 Qwen4-35B 自然负载客户端 TTFT。原 Goal 要求的“理论优化上界、ProbeEP 作用上界、预期净收益、TTFT贡献”仍须在同初态、同路由语义和同资源预算下逐阶段推导，证据不足时保留为区间或不可识别。
