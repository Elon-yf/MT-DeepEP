# ProbeEP Rendezvous: Benefit-Aware Two-Stage Joint Expert–Token Placement

## 0. 文档状态

- 日期：2026-11-03
- 状态：设计假设，尚未完成实现或性能验证
- 适用系统：ProbeEP，MoE 推理，专家并行，prefill/decode 服务
- 本文档覆盖此前的 `Benefit-Aware Predictive Expert Localization for ProbeEP`。
- 核心问题已从“预测热点专家并预取”升级为“当前真实布局与下一层概率布局共同竞争，并在真实布局到达后增量对账的两阶段专家/token 流水线”。

一句话概括：

> ProbeEP Rendezvous 在每层有限的通信窗口内，联合决定专家预迁移位置和 token 预发送位置；当前真实收益与下一层预测收益按概率、截止时间和边际通信收益共同竞争；真实 layout 到达后执行 `keep / cancel / add` 对账，而不是强制相信预测或真实布局中的任何一方。

论文级研究命题：

> MoE serving 在路由不确定时应被建模为带 recourse 的两阶段在线专家/token 资源分配问题，而不是“先预测、再固定执行”的一次性规划。

三个机制共同支撑该命题，而不是三个并列卖点：

1. 在线预测器提供下一层专家需求及 calibrated confidence；
2. 多个有界在途流水允许预测计划继续推进，同时不阻塞真实布局到达后的修正；
3. 专家预迁移与 token 预发送在同一安全通信预算内按预期边际收益竞争，真实 layout 到达后统一执行 recourse。

## 1. 研究问题

MoE 专家并行推理中，一个 token 最终要到达保存其 Top-K 专家的 rank。减少远程访问有两条路径：

1. 将专家权重复制或迁移到 token 更可能所在的 rank；
2. 将 token hidden state 预发送到专家更可能所在的 rank。

这两条路径不是互斥选择。专家副本位置改变后，token 的最佳预发送位置也会改变；反之，预测的 token 聚集又会决定哪些专家值得复制。因此必须联合规划。

系统同时面对两种信息：

- 当前层真实 layout：置信度高，但发现较晚，可能已没有足够时间完成迁移；
- 下一层预测 layout：提前量更大，但命中存在概率，预测错误会产生无效传输。

本方案不强制选择“确定性迁移”或“预测迁移”，而是让两类信息形成的候选动作进入同一个收益竞争器。

## 2. 与既有工作的边界

以下是本方案不能单独声明的创新点：

- “预测下一层专家并预取”已由 PROBE、FreeBalance、Director 等工作覆盖；
- “动态专家复制”已由 PROBE、MegaFlux 等工作覆盖；
- “预取和 All-to-All 重叠”已由 PROBE、Weave 等工作覆盖；
- “用 prefill 专家签名给 decode 选 worker”已由 ELDR 覆盖；
- “attention/FFN disaggregation”和“跨阶段共享专家”已由 Janus、ASAP、ExpertPlex 等工作覆盖。
- “专家 placement 和 request/token scheduling 联合优化”已由 Semantic Parallelism（Sem-MoE）、MoETuner 和 Zepp 等工作覆盖；
- “routing prediction + token reshuffling”已由 ICLR 2026 Sem-MoE 覆盖。其预测器是基于 token identity、离线 token-expert 概率表和跨层条件概率的 routing predictor，不是只有启发式热度统计。

本方案需要守住的差异是：

1. token 预发送发生在真实 router 完成之前；
2. 专家预迁移和 token 预发送使用同一个概率与资源预算联合选址，而不是两个独立模块；
3. 当前真实候选与下一层预测候选不设固定优先级，按时间可行的边际收益竞争；
4. 真实 layout 到达后，不是简单坚持或清空预测方案，而是对专家副本和 token 目的地做增量 recourse；
5. miss 后的 token 前转、专家增量和 p99 风险进入同一决策闭环。

与 Sem-MoE 的最小差异必须表述为：

```text
Sem-MoE:
  离线 token-expert 概率模型
  -> 预测亲和度
  -> 联合专家放置和 request/token 重排

ProbeEP Rendezvous:
  在线预测 + 当前真实观测
  -> 在当前/未来候选之间竞价
  -> 多个有界在途计划
  -> 真实 layout 到达后 keep/cancel/add/forward
```

不能把“在线预测器”“联合调度”或“提前 token 重排”单独作为新颖性。可主张的新颖性是预测决策在执行过程中可继续推进、可被真实 layout 修正，并且所有专家和 token 动作竞争同一有限资源。

如果 token 只在真实 router 完成后再分配，本方案会退化成与 PROBE 很接近的执行后负载均衡，不能主张上述差异。

## 3. 系统时间线

设当前执行层为 `L`，下一目标层为 `L+1`。

```text
Layer L 计算/Attention
    |
    +-- 观测当前层真实专家需求 D[L]
    +-- 预测下一层分布 D_hat[L+1] 及置信度
    |
    v
联合 Rendezvous Planner
    |
    +-- 选择专家副本目标 rank
    +-- 选择 token 预发送目标 rank
    +-- 为两类传输分配安全通信窗口
    |
    v
后台执行：专家迁移 + token 预发送
    |
    v
真实 layout / router 结果到达
    |
    +-- keep：预测和真实重合
    +-- cancel：预测已不再需要
    +-- add：真实布局新增的缺口
    +-- forward-on-miss：token 预发送位置错误
    |
    v
真实 dispatch + MoE 计算 + combine
```

方案采用事件驱动方式：真实 layout 可能在预测传输尚未完成时到达，因此规划器必须在传输过程中执行撤销、保留和增量补充。

## 4. 两阶段随机优化模型

该问题可以表述为带 recourse 的两阶段随机规划。

### 4.1 第一阶段：未知真实 layout 时的预行动

第一阶段根据 `D[L]`、`D_hat[L+1]`、预测置信度和当前资源状态，提前执行：

- 专家复制；
- 专家 chunk 预取；
- token group 预发送；
- 保留已有副本；
- 不做动作。

第一阶段决策不能改变真实 router，也不能改变最终使用的专家集合。

### 4.2 第二阶段：真实 layout 到达后的 recourse

设预测或预先选择的布局为 `P_hat`，真实布局和目标需求导出的布局为 `P_star`：

```text
keep   = P_hat ∩ P_star
cancel = P_hat - P_star
add    = P_star - P_hat
```

第二阶段执行：

- `keep`：保留并提交已准备好的副本；
- `cancel`：停止未完成的无效传输，释放预留槽位；
- `add`：仅迁移缺失的专家增量；
- token forward-on-miss：预测目标错误的 token 从前转位置发往真实专家 rank；
- fallback：真实传输来不及或资源不足时，回退 ProbeEP 原始远程路径。

已经完成的错误传输属于沉没成本。是否继续迁移实际布局，需要重新比较剩余迁移时间、预期收益和 deadline，而不能因为已经传输过就继续投入。

## 5. 联合专家/token 选址

规划器不应分别求解“专家放哪里”和“token 发哪里”。两者的可行性和收益是耦合的。

### 5.1 决策变量

对候选专家副本：

```text
x[e, r] ∈ {0, 1}
```

表示将专家 `e` 的副本预迁移到 rank `r`。

对 token group：

```text
y[g, r] ∈ {0, 1}
```

表示将 token 组 `g` 预发送到 rank `r`。

对预测匹配关系：

```text
z[g, r] ∈ {0, 1}
```

表示 token 组 `g` 预期将在 rank `r` 使用某个已部署专家副本。

由于逐 token 求解规模过大，应先按以下维度聚合 token group：

```text
request + layer + predicted expert set + phase + deadline
```

### 5.2 耦合约束

如果 token group `g` 需要使用专家 `e`，而预发送目标为 rank `r`，则必须满足：

```text
z[g, r] = 1  =>  x[e, r] = 1  或  rank r 已持有合法副本
z[g, r] = 1  =>  y[g, r] = 1
```

并且专家副本和 token group 都必须在首次可能使用前到达：

```text
ready_time(x[e, r]) <= first_use(e, r)
ready_time(y[g, r]) <= first_use(g, r)
```

如果任一条件不满足，该 rendezvous 的当前收益为零。

## 6. 候选动作与边际收益

候选不能只按专家访问频率排序。真正应该优化的是该动作对系统关键路径的边际改善：

```text
ΔT(a) = Δ max_r[T_comp(r) + T_dispatch(r) + T_combine(r)]
```

一个热门专家如果位于非瓶颈 rank，复制它可能没有收益；一个访问次数稍少的专家如果位于瓶颈 rank，反而可能更值得迁移。

对动作 `a` 使用风险调整后的期望边际收益：

```text
E[U(a)] =
    sum_u p(a, u) * ΔT_saved(a, u)
  - C_transfer(a)
  - C_HBM_shadow(a)
  - C_interference(a)
  - C_miss(a)
  - C_tail(a)
```

其中：

- `u` 是该副本或 token group 在有效期内实际可能服务的未来使用事件；
- `p(a, u)` 是信息不确定时该动作命中并使用成功的概率；
- `ΔT_saved(a, u)` 必须是关键路径增量，不是局部通信字节减少量；
- `C_HBM_shadow` 表示专家副本挤占 KV cache 或其他缓冲区的机会成本；
- `C_interference` 表示对真实 dispatch、combine 和 ProbeEP probe 流量的干扰；
- `C_miss` 表示 token 预发送错误后的前转或远程访问成本；
- `C_tail` 表示 p95/p99 风险。

第二个专家副本、第三份副本必须使用边际收益，不能重复计算同一批远程通信节省。

## 7. 当前真实收益和下一层预测收益

“当前层真实收益”必须带时间语义。

### 7.1 当前动作仍能在首次使用前完成

如果动作能在当前层真实 token 到达专家前完成，则当前需求概率可视为 1，并直接计入当前收益。

### 7.2 当前层 token 已经开始 dispatch

如果当前层 token 已经开始 dispatch，再迁移专家无法降低当前层延迟。此时当前观测只能作为“专家需求会持续到下一层、下一 token 或下一 batch”的证据：

```text
P_future(e) = P(未来继续使用 e | 当前层观测)
```

不能把当前层的全部通信节省再次算给未来动作。

### 7.3 下一层预测收益

下一层候选使用预测概率：

```text
P_future(e) = P_hat(e | layer, phase, batch, history)
```

如果预测器输出点估计，需要额外使用置信下界或校准后的概率；不能把未校准分数直接当概率。

## 8. 有限通信窗口调度

系统真正稀缺的资源不是“总带宽”，而是不阻塞真实 All-to-All 的安全通信窗口。

定义：

```text
B_safe(t) = B_link(t) - B_critical(t) - B_headroom(t)
```

其中：

- `B_critical(t)` 是真实 dispatch/combine 预计占用的带宽；
- `B_headroom(t)` 是为突发流量和 ProbeEP probe 预留的安全余量；
- 预测迁移和 token 预发送只能竞争 `B_safe(t)`。

优化目标：

```text
maximize sum_a E[U(a)] * x[a] - λ * TailRisk
```

约束：

```text
sum_{a active at t} bandwidth(a, t) <= B_safe(t), for all t
ready_time(a) <= deadline(a)
sum_a HBM_replica(a) <= HBM_replica_budget
local_queue(e, r) <= local_load_limit
CVaR_p99(latency) <= tail_budget
```

该问题类似带截止时间和资源冲突的多选择背包/调度问题。初始实现不需要在线求解全局最优，可以使用：

1. 按 `E[U(a)] / transfer_bytes(a)` 形成收益密度；
2. 按最早 deadline 做 tie-break；
3. 先排除无法在 deadline 前完成的动作；
4. 在剩余带宽中做贪心或多选择背包；
5. 真实流量上升时抢占低收益预测动作。

## 9. 推荐流水线

```text
1. 观测当前路由和当前专家布局
2. 估计当前热度的未来持续性
3. 预测下一层专家需求及置信度
4. 生成候选：
      retain / copy expert / prefetch chunk /
      pre-send token group / no-op
5. 计算每个候选的关键路径边际收益、传输时间、deadline 和资源占用
6. 联合求解专家目标位置和 token 预发送位置
7. 在 B_safe(t) 内启动低优先级异步传输
8. 真实 layout 到达后执行 keep / cancel / add
9. token miss 执行 forward-on-miss 或直接回退原始 ProbeEP
10. 使用真实结果更新预测器和链路成本模型
```

`Predict`、`Plan` 和 `Transfer` 必须与主计算流并行。主计算流始终使用真实 router 结果，预测只改变数据准备位置和执行路径。

### 9.1 多个在途流水的边界

“多流水”指多个有界的预测/真实候选计划可以处于不同生命周期阶段，不指复制多套独立数据面。

每个计划使用独立 epoch，并处于以下状态之一：

```text
proposed -> planned -> submitted -> prepared -> published -> committed
                                              \-> cancelled -> retired
```

约束：

- 所有计划由同一个资源仲裁器管理，共享 `B_safe(t)` 和 HBM 预算；
- 每个专家 bank 仍只有一个所有权和提交点；
- 同一请求/layer 的最终 route 只能消费一个 committed generation；
- 队列长度、未完成字节数和每 rank 在途传输数必须有硬上限；
- 新真实 layout 到达时可保留旧预测计划的 prepared 前缀，但不得发布 stale generation；
- 取消计划只影响未提交部分，已消费或已提交的副本按 epoch 安全退役；
- 高优先级真实 All-to-All 到达时，低置信度预测计划必须能被抢占。

这一定义避免“多个流水”退化成多份重复传输，也给 graph capture 和 backpressure 提供单一状态机。

## 10. 关键缺陷与修复

| 缺陷 | 后果 | 修复 |
|---|---|---|
| 专家目标位置和 token 目标位置分开优化 | 专家和 token 被搬到不同 rank，收益互相抵消 | 用 `x[e,r]`、`y[g,r]`、`z[g,r]` 建立联合约束 |
| 当前真实收益和未来预测收益简单相加 | 重复计算同一批远程通信收益 | 只统计动作有效期内、不同使用事件的边际收益 |
| 当前层 route 已发生仍计算当前收益 | 产生无法兑现的伪收益 | 加入 `ready_time <= first_use`；过期收益归零 |
| 只按专家热度排序 | 可能优化非瓶颈 rank，关键路径不降 | 收益定义为 `Δ max_rank(latency)` |
| 预测迁移抢占真实 All-to-All | 通信拥塞，端到端反而变慢 | 使用 `B_safe(t)`、抢占和峰值暂停 |
| 预测错误后从头重搬 | 带宽浪费且暴露迁移延迟 | 执行 `keep/cancel/add` 增量对账 |
| token 预发送 miss 后从源节点重发 | 产生双份流量 | 采用 `send-once + forward-on-miss` |
| 点概率被直接当成可靠概率 | 在分布漂移时过度投机 | 概率校准、置信下界和 fallback |
| 专家副本只算空间不算机会成本 | 挤占 KV cache，损伤长上下文 | 引入 HBM shadow price 和硬预算 |
| 只用平均收益排序 | 高波动请求 p99 失控 | 加入 CVaR/p99 约束或风险惩罚 |
| 动态迁移破坏 CUDA/MUSA graph | runtime 崩溃或退化到 eager | 使用固定槽位、版本 epoch 和 graph-safe 状态机 |
| 多跳 token 前转形成环或死锁 | 请求永久等待 | rank 顺序前转、最多一跳或集中回退 |
| 专家与 token 版本不一致 | 输出错误 | 副本带 model/version/layout epoch，未 ready 禁止命中 |

## 11. 正确性边界

以下不变量不可破坏：

1. 真实 router 是最终专家选择的唯一权威。
2. 预测只改变专家副本位置、token 预发送位置和传输调度。
3. 每个 token-route 只能由一个合法专家副本执行。
4. combine 必须按 route 标识回收，不能因 token 被前转而重复合并。
5. 未 ready、版本不一致或过载的副本不能被使用。
6. 预测、cancel、forward 和 fallback 都不能改变模型输出。

建议所有副本和传输携带：

```text
model_revision
quantization_version
layout_epoch
expert_id
source_rank
target_rank
ready_state
deadline
prediction_id
```

真实布局切换只在请求边界或明确 epoch 进行；collective 中间不允许替换正在产生结果的专家版本。

## 12. 失败处理

- 预测 miss：保留已到达的正确副本，其余 token 前转或回退。
- 传输超时：未 ready 的副本不可见，不阻塞主路径。
- 真实 layout 推翻预测：执行 `keep/cancel/add`，不重新传输全部专家。
- 通信拥塞：暂停低收益预发送和预迁移。
- HBM 不足：按边际收益密度淘汰低收益副本。
- 本地专家过载：回退远程专家，不允许副本形成新的长尾。
- 前转失败：直接回退原 ProbeEP 远程路径。
- 版本不一致：禁止命中，等待合法副本或远程执行。

## 13. 实现阶段

### 阶段 0：时间与收益测量

记录每层：

- 真实专家需求和目标 rank；
- router 完成时间；
- dispatch、combine、MoE compute 时间；
- 当前层预测下一层的时间和准确率；
- 专家迁移和 token 发送的分块传输时间；
- 各链路安全带宽和真实 All-to-All 峰值。

验收条件：

- 能计算每个动作的 `ready_time`、`first_use` 和关键路径边际收益；
- 能识别至少一层存在可重叠通信窗口。

### 阶段 1：Oracle 联合 Rendezvous

假设真实路由完全已知，比较：

1. 只迁移专家；
2. 只预发送 token；
3. 分别优化后拼接；
4. 联合优化；
5. 不预行动。

只有联合方案相对最好的单边方案仍有显著增益，才继续训练预测器和实现在线调度。

### 阶段 2：当前真实 + 简单预测

使用当前观测和移动窗口统计预测下一层，不做复杂 MLP。

验收条件：

- 概率经过校准；
- deadline miss 可统计；
- 预测错误可回退；
- 不增加真实 All-to-All 的 p99。

### 阶段 3：两阶段 recourse

实现真实 layout 到达后的 `keep/cancel/add`，验证：

- `keep/add` 优先复用现有 `prepare_admitted`、`prepare_resident` 和 resident slot；
- 先实现“不发布未 ready 副本”的软取消，再实现可中止在途 chunk 的硬取消；
- 取消未完成错误迁移能降低浪费；
- 增量 add 比全量重搬快；
- token miss 前转不会造成环路或重复 combine。

### 阶段 4：层间预测器

只有在阶段 1-3 有正收益后，才引入轻量预测器。可先使用 router 或小 MLP，不要求训练大模型。

### 阶段 5：鲁棒性和生产化

覆盖混合 batch、语义切换、长上下文、不同并发、不同 HBM 预算和 MUSA graph 路径。

## 14. 实验设计

### 14.1 基线

1. DeepEP；
2. ProbeEP；
3. ProbeEP + 只做专家预迁移；
4. ProbeEP + 只做 token 预发送；
5. ProbeEP + 专家/token 独立优化；
6. ProbeEP + 联合一阶段规划；
7. ProbeEP + 联合两阶段 recourse；
8. Oracle joint rendezvous。

如条件允许，再与 PROBE、FreeBalance 或 ELDR 的公开实现/复现结果比较。

### 14.2 工作负载

- 通用文本；
- 代码生成和修复；
- 高热点 synthetic repeat；
- 混合热点和非热点请求；
- 请求级语义突变；
- 不同 prefill/decode 比例；
- 长上下文；
- balanced/hotspot/mixed 三类对照。

### 14.3 指标

- TTFT、TPOT、P50、P95、P99；
- tokens/s 和 requests/s；
- 远程 dispatch/combine 字节和时间；
- 专家迁移字节、token 预发送字节和 miss 前转字节；
- 预测 Top-K 准确率、校准误差和 deadline miss；
- 预测 layout 与真实 layout 的重合度；
- `keep/cancel/add` 的数量和字节；
- HBM 峰值、副本占用和 KV cache 容量；
- 相对 oracle 的收益保留率。

### 14.4 必须做的消融

- 去掉当前真实候选；
- 去掉下一层预测候选；
- 去掉联合专家/token 选址；
- 去掉概率权重；
- 去掉 deadline；
- 去掉第二阶段 recourse；
- 去掉 forward-on-miss；
- 去掉安全带宽预留；
- 去掉 p99 风险项；
- 对比点概率和校准后的置信下界。

## 15. 可行性判断

### 15.1 逻辑可行性

高。方案可以统一建模为两阶段、带预算和截止时间的联合设施选址/需求分配问题。时间、版本和真实 router 权威性均可定义清楚。

### 15.2 工程可行性

专家单边方案为中高，联合 token 预发送方案为中等偏低。现有代码已经提供：

- 按关键路径收益选择迁移候选；
- 迁移、控制、route 和 rebuild 成本定价；
- 每 rank 的 prefetch deadline window；
- resident 保留和 ready-row 全局发布；
- prepare / commit / invalidate 的事务式副本状态；
- 迁移带宽、暴露时间、overhead 和 contention 的准入检查。

仍必须新增：

- token 预发送 buffer、所有权和最多一跳前转；
- 在途专家 chunk 的真正 cancel/abort；
- 当前真实候选和预测候选的统一竞争；
- 专家与 token 的联合选址；
- 跨阶段 p99 风险控制；
- 与 combine 正确性兼容的预发送 route 元数据。

### 15.3 性能可行性

未确认。只有在 Oracle 实验证明“联合专家/token 预布局”有足够收益后，性能可行性才成立。

### 15.4 研究新颖性

有条件成立。新颖性不来自预测器或专家复制，而来自：

- 当前真实方案和未来概率方案在同一时间窗口中竞争；
- 专家预迁移和 token 预发送联合选址；
- 真实 layout 到达后的增量 recourse；
- 在关键路径、带宽、HBM 和 p99 约束下做收益最大化。

与 Sem-MoE 相比，必须用独立实验证明以下额外变量产生收益：

- online calibration / confidence 比静态 token-expert 概率表更适应负载漂移；
- 多个有界在途计划比单次预测计划更能利用有限通信窗口；
- 真实信息到达后的 `keep/cancel/add` 比一次性预测执行减少无效迁移；
- 联合专家/token 竞争比分别优化后拼接更接近 Oracle。

## 16. Go / No-Go 门槛

以下是建议门槛，不是已有结果：

1. 目标阶段的远程 dispatch/combine 至少占端到端 20%；
2. Oracle 联合方案相对最好的单边方案，端到端额外收益至少 5%；
3. 预测方案保留 Oracle 联合收益的至少 60%；
4. 预测方案相对 ProbeEP 的端到端收益至少 7%；
5. token miss 前转和无效专家迁移的额外通信低于总收益的 30%；
6. p99 回退不超过 3%；
7. HBM 增量在预算内，且不造成 KV cache 容量明显下降；
8. 专家迁移和 token 预发送都不阻塞真实 All-to-All。

任意一项不满足时，应缩小范围或停止，而不是继续增加求解器复杂度。

## 17. 最小可行版本

第一版只做单节点、固定 Top-1 预测和最多一个前转跳：

```text
观测当前层真实专家需求
-> 预测下一层 Top-1 热点
-> 同时选择一个专家副本目标 rank 和一组 token 预发送 rank
-> 使用安全通信窗口执行
-> 真实 layout 到达后 keep/cancel/add
-> miss token 前转一次
-> 对比 ProbeEP 的 P50/P99、通信字节和 HBM
```

先验证收益，再扩展到 Top-K、多节点和复杂在线求解器。

## 18. 结论

这个方案可以继续做，但必须采用以下最终定义：

> **在每层有限且必须为真实 All-to-All 留出安全余量的通信窗口中，以当前真实布局和下一层概率布局为共同候选来源，联合选择专家预迁移位置与 token 预发送位置，使可在截止时间前完成、且对关键路径产生最大边际收益的动作集合进入流水线；真实 layout 到达后执行增量对账和错误前转。**

它不是单纯预测，也不是单纯负载均衡，而是一个带时间可行性、资源竞争和 recourse 的两阶段 MoE 数据放置问题。

目前能够确认的是设计逻辑闭合、工程上可拆成阶段实现；不能确认的是实际性能和新颖性是否足以支撑论文主张。必须先做 Oracle 联合实验。

## 19. 当前 ProbeEP 代码可行性核对

核对日期：2026-11-03。以下结论来自当前工作树的静态检查和 CPU 单元测试，不代表 MUSA 真机性能。

### 19.1 可直接复用

- `probeep_runtime/expert_migration.py`
  - `select_critical_migrations` 已按全局关键路径完成时间选择专家迁移，并带有 transfer、control、route、rebuild 和 deadline window 项。
  - 已有 `prefetch_windows_ms`，要求冷副本在每 rank 的窗口内完成；未完成时要求调用方回退。
  - 已有 `MigrationBudget`，覆盖 overlap、overhead、contention 和最小净收益。
- `probeep_runtime/replica_cache.py`
  - `ReplicaCache.prepare`、`commit`、`invalidate` 提供事务式更新。
  - `prepare_admitted` 可以保留已 resident 的专家，把被拒绝的请求映射回 owner，适合实现部分 `keep/add`。
  - `prepare_resident` 可以保留有效 resident，并把 cache miss 回退到 home slot。
- `probeep_runtime/musa_replica_cache.py`
  - `GPUReplicaPrefetchCache` 支持异步 pull、ready-row 全局发布和非阻塞 late fallback。
  - `prefetch` 使用调用方提供的 per-rank 窗口和设备成本。
  - `ready_row`/`publish_ready` 只发布已完成槽位；晚到的预测副本不会进入当前路由。
- `probeep_runtime/musa_experts.py`
  - 已有真实 route map、replica placement、route 解析、weight sync 和 graph 相关状态。
  - 已存在 prefetch、resident fallback、admission 和 async weight transfer 的接入点。

### 19.2 当前实现的真实边界

1. 现有 prefetch 主要使用目标层的 demand history，或者由外部 profile 提供窗口；它还不是“当前层预测下一层并联合 token 预发送”的完整方案。
2. `GPUReplicaPrefetchCache` 的一个 bank 只允许一个 speculative transaction；若上一事务仍在进行，新 prefetch 会返回 busy。
3. late fallback 只是当前 layer 不使用未完成副本，并不能停止已提交的权重拷贝或恢复已占用带宽。
4. `invalidate()` 是重置副本状态，不是取消 DMA/P2P。
5. 仓库中没有 token pre-send、forward-on-miss、预发送 token buffer 或相关 combine 元数据接口。
6. 当前 GPU replica cache 明确要求 copy 在 destination 的 server 内；跨 server 迁移需要走现有 MoonEP/transport 路径，不能把 server-local IPC prefetch 直接当作跨节点实现。

因此：

- **专家迁移 + deadline + keep/add**：已有较强基础，可做小步原型；
- **真实 layout 后重算专家布局**：可行；
- **真正 cancel 在途专家传输**：尚未实现；
- **token 预发送和 miss 前转**：需要新增通信数据面；
- **专家/token 联合优化**：需要新增 planner，而不是只修改现有专家 admission；
- **完整两阶段 Rendezvous**：工程可行但属于新子系统，不是现有 ProbeEP 的小补丁。

### 19.3 已执行的静态验证

已运行：

```text
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q \
  src/deepep-probeep/tests/test_expert_migration.py \
  src/deepep-probeep/tests/test_placement_reuse.py
```

结果：

```text
47 passed, 2 subtests passed
```

这些测试只验证现有 CPU 迁移计价和 placement reuse 契约；没有验证 token 预发送、真实 MUSA P2P 取消、图捕获或端到端收益。

## 20. 相关公开工作

以下仅用于确定新颖性边界：

- Semantic Parallelism / Sem-MoE, arXiv:2503.04398, ICLR 2026: 使用离线 token-expert 概率表和跨层条件概率预测 routing path，并联合专家放置与 request/token 调度。
- MoETuner, arXiv:2502.06643: 用 ILP 联合优化专家 placement、token load、通信和计算成本。
- PROBE, arXiv:2602.00509: 预测下一层专家激活、动态复制专家并隐藏专家迁移传输。其真实 dispatch 仍使用真实 router。
- Zepp, arXiv:2610.11158: 联合协调 computation、token communication 和 expert-weight movement。
- AFORE, arXiv:2610.03203: 利用近未来 microbatch demand 在 AFD 流水线中重配置专家。
- Director, arXiv:2607.08782: 在线、预测驱动的专家放置和近零停机迁移。
- FreeBalance, arXiv:2608.14205: 在 routing 前基于残差工作负载预测规划专家迁移。
- ELDR, arXiv:2607.00466: 使用 prefill expert signature 为 P/D 分离系统中的 decode 请求选择 worker。
- MegaFlux, arXiv:2610.00671: 运行时专家复制，并把复制权重的通信流水化进 persistent MoE execution。
- Weave, arXiv:2609.21483: 根据真实 routing 结果动态划分 communication/computation SM。
- ExpertPlex, arXiv:2607.18002: P/D 阶段共享专家、拆分 attention，并做 tile 级专家调度。
- Janus, arXiv:2512.13525: attention 和专家层 disaggregation，配合 SLO-aware 资源与专家放置。

## 21. 待确认问题

1. ProbeEP 当前在哪一层能获得真实 layout，早于哪些 token 的 dispatch？
2. 专家迁移是否可按 chunk 安全取消，取消后是否释放已占带宽？
3. token 前转能否限制为一跳并保持 combine 顺序确定？
4. 当前 MUSA graph capture 能否容纳动态副本 ready mask 和转发路径？
5. 预测器未命中时，实际调用 `normal migration` 的延迟是否仍可隐藏？
6. 联合收益是否相对专家单独、token 单独有足够增益？
