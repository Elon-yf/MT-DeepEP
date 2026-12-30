# ProbeEP的竞争函数该改哪里？

2026年12月29日 · 79、83、22实机归档与原始设计复核 · 审阅版

**先改Qwen4在真实路由出来前后做决定的方式。** 79已经有一版逐层预测、提前搬运、核对真实需求、改派并恢复槽位的实现。当前规则主要问“本层最忙卡能少算多少块”。论文问的是“把一部分资源留给后层，当前层到后层合起来能否更早结束”。两者会选出不同方案。

上次把Qwen3高吞吐版的执行顺序当成整套方案的问题，也遗漏了Qwen4的40层实机版。**这两处已更正。** Qwen3的局限仍成立，但不能据此给Qwen4开修改清单。下面按同一模型、同一版本、同一计时范围对照。[一页结论](overview.html) · [从实测看差距](#q4whole) · [逐函数定位](#q4source) · [先改什么](#plan) · [证据下载](#evidence)

### 这次先看哪三个数

| 要回答的问题 | 结论 | 范围 |
|---|---|---|
| 有通信阶段收益吗？ | Dispatch和Combine区间合计缩短3.355 ms，但分发前增加3.238 ms，FFN区间增加0.922 ms。40层总时间反而增加0.540 ms（+0.07%）。 | 79，Qwen4，逐层版，同轮两条输入正反序各一次。这里是设备区间，含等待。 |
| 是不是预搬来不及？ | 在两种允许新搬运的模式里，262次发起、261次就绪、99次采用。未采用的主要原因是本层评分和已有副本竞争。 | 同一轮22次前向，包含预热与不同策略；不是512个请求。 |
| 之前的−4.79%能否算给ProbeEP？ | 不能。那组同时换了FFN配置。两边同为M128的自然负载对照，平均客户端TTFT变化−0.14%，答案匹配数489→479。 | 79，另一套固定目标层实现，每侧512条；不能替逐层版验收。 |

下文时间变化＝（开启后÷对照−1）×100%。负数表示耗时减少。总计使用未舍入的原始值，不能把不同版本、不同指标相加。

## 逐层实测：通信省下的时间去了哪里

<a id="q4whole"></a>

**79，Qwen4-35B-A3B，8卡EP8，任务 `s22rnv34`。** 这一版已经逐层运行。用同一任务里的“仅EPLB”和“EPLB加逐层预搬、筛选与改派”配对。两者都用调优后的M128，即按128行分块做专家计算。每次前向取40层总跨度最长的卡，在该卡上分段。表内是并发1下两条输入（32002、32003）各正反顺序执行一遍得到的4对均值。

| 同一前向的计时范围 | 仅EPLB（ms） | 再开逐层ProbeEP（ms） | 差值（ms） |
|---|---:|---:|---:|
| 分发前：统计、跨卡汇总、判断等 | 0.705 | 3.943 | +3.238 |
| Dispatch：发往执行卡 | 36.916 | 34.867 | −2.049 |
| FFN区间：专家计算及区间内等待 | 113.454 | 114.376 | +0.922 |
| Combine：返回结果 | 33.256 | 31.950 | −1.305 |
| MoE收尾 | 0.093 | 0.180 | +0.087 |
| **以上MoE合计** | **184.423** | **185.316** | **+0.892** |
| **40层从开始到结束，含非MoE与层间空隙** | **772.850** | **773.390** | **+0.540** |

**这组数能说明什么？** 两个通信区间合计缩短3.355 ms，分发前多出的3.238 ms就抵消了约97%。其中跨卡归约区间约多1.666 ms，发布直方图约多0.735 ms，评估约多0.728 ms，就绪检查约多0.010 ms。再加上FFN和收尾，MoE合计变慢。MoE以外净少约0.352 ms。四对40层差值约为+1.450、+3.028、+2.076、−4.392 ms。计时包含插桩、排队和等待，不能解释成纯网络加速或某个算子独自导致回退。也没有证明每条请求都会变慢。

**单独看发起前的筛选。** 比较同轮都允许预搬的两种策略（`car`与`split`），4对样本合计发起次数从112降至91，按每次6 MiB算少发126 MiB权重。这是理论载荷，不是仪器测得的带宽。MoE平均少0.044 ms，其他区间多约0.226 ms，40层净多0.182 ms，四对各有两对更快和更慢。少发权重本身不等于更早结束。两者也不是论文那组“用空档”和“允许跨层让出资源”的等条件比较。

### 发出去的262次里，为什么只有99次采用？

以下为整轮22次前向，含初始准备、不同模式和并发。每次40层，共880个层位置，401次进入竞争评估。其余位置不当作预测失误。

| 发生了什么 | 次数 | 解释 |
|---|---:|---|
| 没有发起新搬运 | 139 | 112次只允许已有副本，27次被发起前规则否决 |
| 已发起，使用前没就绪 | 1 | 发起262次，261次就绪 |
| 已就绪，未过计算门槛 | 110 | 107次最忙卡估计计算块不减，3次只少1块 |
| 已就绪，已有副本得分更好 | 52 | 用已有副本替代新搬副本 |
| **采用新副本** | **99** | **58次严格胜过已有副本，41次按峰值块数打平** |

单看筛选模式，118次发起（并发1有91次，并发32有27次），117次就绪，51次未过门槛，16次不敌已有副本，50次采用（32次严格胜出、18次打平）。两种模式合计只有1次已发未就绪，**不能由此判定预测及时率接近100%**，因为未生成候选、取票时未发布或被提前否决的机会不在分母里。

**找到一个能重放的反例。** 并发32，`clock_step=28, layer=27`（从0编号），发起前否决了候选。事后用真实路由回算，若它按时就绪，最忙卡的估计峰值可以少21个M128块，已有副本只少5个。相差16块是检验筛选规则的案例，不能据此声称当时一定能搬完，或者折算成16个块的时间收益。另有41次打平也不能推断为41次损失。

**确实执行到了哪一步？** 22×40×8＝7,040份卡层记录里，按目的卡汇合后的发送行数、行与有效权重的无序摘要、接收及FFN行数核对无差异。99次实际采用均核对了源权重和生效权重、被替换槽位的权重摘要及保存/恢复标记。这证明该次动作进入计算。跨模式的逐层逻辑Top8和门控值尚未严格一致。剔除初始准备后，并发1各策略合计答对15/16，并发32为58/64。答对数也不能替代逐条输出等价。

原件对应：`goal-race34/pairs34.csv`、`contrast34.csv`、`decisions34.csv`、`quality34.json`。见[逐函数与原件定位](#q4source)及[独立复核索引](#evidence)。

### Qwen3旧版：为什么少搬一位专家不一定少发一行

**83上Qwen3旧版的403次新副本胜出，实际执行了2,944次专家调用。按原始Top8回算，只有1行因此不再需要发到对卡。** 其余2,943行仍有其他专家在对卡。403次决策中有402次没有消除任何一行发往对卡的需求。

例如，日志中0号卡上的一行输入选了专家 `45、109、4、29、93、122、13、30`。按初始布局，109、93、122在1号卡。把122搬回来，另外两个仍在1号卡，这行输入还得发过去一次。另一行在1号卡，选了 `30、107、113、65、101、86、103、110`，只有30在对卡。把30搬回来才省下一次发送。

这个回算以所有专家在原卡执行为参照，只数“同一Token到同一目标卡”的必要发送。它没有测链路流量，也没有与使用常驻副本的策略对比。即使发送行数不降，最忙卡的FFN也可能变快。**现有结果说明计数不能代表通信收益，还不能给TTFT回退定因。**

## 原始设计和论文要求的判断

技术报告《ProbeEP Rendezvous》§§4–9要求预测先行、真实路由到达后修正剩余动作，专家放置和Token去向共同决策。§17的最小版本甚至允许只预测一个热点。关键是这个热点能不能改变方案，以及改变以后是否值得。

**原报告和论文有一处需要分清。** 原报告第13、306–347、575–590行把权重预搬和Token预发送都放进同一个通信预算，真实路由出来后保留可用部分、取消未提交部分、补齐缺项，错发的行最多前转一次。论文第517–519行进一步限定：可以凭预测先搬权重，但下一层实际输入行还没算出来就不能先发Token。若算出该行到分发之间无可用窗口，关闭这项预发送，仍可改变物理去向。79的权重搬运与改派记录没有证明Token预发送、错发前转和Combine合并已经实现。

论文v16把竞争写成两种选择。出发时刻、预测结果、已发传输、显存和可用带宽完全相同。两者都可以预搬。

| 选择 | 现在如何执行 | 以后如何准备 |
|---|---|---|
| 当前层优先 | 先排好当前层 | 用剩余空档为下一层准备 |
| 跨层竞争 | 给下一层预留一部分资源，重新安排当前层尚未提交的执行位置 | 看提前准备省下的等待能否覆盖当前层多花的时间 |

**竞争净收益Γ＝相对当前层优先方案，后续少花的时间－当前层多花的时间。** 两边算到同一终点。先看相邻两层时，还要计入结束后仍占用资源的工作。如果空档本来就足以搬完，提前抢占当前层资源不会额外省时。已经在途的传输继续，已经提交的去向不变，主计算不等预测。

**论文中的路由回放也把这两部分分开了。** 36条请求、两张卡、每卡23对相邻层，共1,656个窗口，每个窗口假设一次可选机会。只顾当前层可避免1,041次跨卡行发送，用空档准备后为1,286次，再允许竞争为1,337次。合计新增296次里，245次来自空档，只有51次来自改变当前选择（后面少发164次，当前多发113次）。配对起点后移一层，两部分为196次和34次。这是特定机会约束下的离线计数，不能换算成毫秒或TTFT百分比。

### 依据到哪里为止

- 原始技术报告：`/home/elongao/Paper/big/doc/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md`。第204行讨论关键路径，第266行讨论可用窗口，第306行给出执行顺序，第325行解释多流水，第575行限定首版范围。这是设计假设。
- ProbeEP论文：`/home/elongao/Paper/papers/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP/ieee-draft/main.tex`，与v16归档正文一致。第517–546行定义比较，第565–605行给出修正与搜索，第639–641行明确区分固定方案供权重和改变方案，第1122行是上述回放拆分。回放原件：`/home/elongao/Paper/papers/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP/revisions/spatiotemporal-v15-YpGO2eNT/route-check.json`。
- [PROBE §4.3，式8](https://arxiv.org/pdf/2602.00509v2#page=7)支持联合安排专家与Token，并看最慢卡的计算与通信。[CRAFT §4.2.1](https://arxiv.org/pdf/2603.28768v2#page=6)支持按不同副本预算回放各层负载变化。两者都不能证明此处实现了论文中的跨层比较，日志里的策略名也不能证明复现了CRAFT。
- [AdapMoE §4.3](https://arxiv.org/pdf/2408.10284v1#page=4)可参考如何跳过已有缓存的搬运，[SlimCaching §IV](https://arxiv.org/pdf/2507.06567v3#page=7)可参考多个候选间的相互影响。这里的两方案时间差来自ProbeEP论文。下面的修改顺序是对本地源码的工程判断。

## 1. 从部署入口追到物理路由

<a id="q4source"></a>

### 79上逐层版的实际执行顺序

以下代码均为79的 `s22rnv34` 部署包，相对根目录 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/package`。从79重新核对的31份包文件与本地逐一相符。不是把同名文件从别的实验拼到一起。

| 位置 | 实际运行的代码 | 实现与缺口 |
|---|---|---|
| 启动与挂接 | `serve.sh:89–91` 编译预测库；`q4probe.py:457–458` 实例化 `Mixed`；`q4act.py:789–821` 绑定和选择；`gain_patch.py:90–98`、`image_dispatch.py:55–80` 注入调用 | 8卡均记录了40层绑定，编译库哈希与运行日志一致。只有采样且观察器活跃的前向才走逐层路径。不能按文件开头的旧类推断实际执行。 |
| 输入与预测 | `q4clock.py:92–94`、`q4shadow.py:83–100` 提交上一层收到的计数；`online.cpp:176–235,284–300` 后台发布；`rolling_cpu.cpp:97–137` 的 `q4_shadow_step` | 首层用历史，后续用上一层真实分布给历史负载加权。取票时预测未发布就关闭该机会，不轮询等预测。取数晚于论文的注意力输入时刻，预测的是每个槽的总量，没保留每行Top8的共同去向。 |
| 预搬前竞争 | `rolling_cpu.cpp:36–91` 的 `bid`；`online.cpp:80–90,206–210` 的 `q4_veto`；`q4act.py:595–625` 的 `take` 和 `ahead_next` | 用预测负载估计峰值块差，扣一块后至少4块才进入候选。筛选模式还用两份历史判断现有副本能否胜过新搬运。此处已有竞争，但没有估计本层让出链路要花多少时间。 |
| 提交时点 | `q4clock.py:237–238` 在本层Combine入口调用 `ahead_next`；`q4act.py:54–77,605–611` 和继承的 `pair_replay.py:87` 中的 `_send` | 有独立搬运路径。下一层的取票和发起仍依赖固定回调。要区分“预测很早算完”和“很早开始搬”。 |
| 真实Router复核 | `q4act.py:627–675` 的 `Inside.route` 与 `count_slots:82–88`；`pair_device.py:12–52` 的 `_decide` | 对真实物理Top8计数，在分发前做跨卡归约和就绪确认。新副本必须已就绪、能改派、降低至少两个M128峰值块，且不输已有副本。相等时用新副本。M256还作已有副本排序的次级条件。 |
| 改派、使用与恢复 | `pair_device.py:55–64`、`native_recourse.py:93–108` 的 `_rewrite`；`q4act.py:461–482,668–695,697–752` | 用事件查询和全组确认决定能否用，未就绪不能消费；物理ID改写后按命中标志安装、计算、恢复。这里仍需等真实统计和一致性判断；不能说主路径没有同步。 |
| 逐层原件与审计 | `q4clock.py:286–312`，`q4act.py:754–773`，`top8_watch.py:22–43` | 每卡40层保留收发、槽位、时序和权重证据。8卡里选择本次40层总时间最长的卡，再在同一张卡分解，避免把每段不同卡的最大值相加。 |

审计目录：`/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/m64-probe-20261222/goal-race34`。`witness34.py:79,110,126,159,176,200,236,417`分别校验预测、已有副本、最终决定、权重、收发、直方图、层和全组。`analyze34.py:125`核对发前否决，`contrast34.py:82,118`做配对分解，`quality34.py:183,241`检查跨次逻辑路由和答案。服务器原始记录位于同一作业的 `mirror/q4f6r-prefill/run.log:4,1299` 及 `mirror/q4f6r-data/`。

### 12月25日私人副本是另一条实现

`/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/private-p0-v1/q4f6-code` 目录名保留v1，现有文件含v2计时改动。`q4probe.py:384–390`的后台预测调用 `q4plan.choose`，其 `q4plan.py:56–144` 已有控制、传输和改派成本，不能说所有版本都只数块。真实 `route:240–359` 校验已发布副本、限制行数、检查归属并改派；`_counts:174–182` 仍有设备归约和回读，`_consensus:150–156` 仍有跨卡同步，`_offer:462–495` 还需广播。**避免主线程搜索不等于实现了真实路由后的两方案比较。** 该副本的模拟和接口测试不能当成79的40层运行证据，也未见22加载这版的实测回执。

### Qwen3高吞吐版：选择顺序为什么不同

**源码从哪里来。** 79原运行目录 `/tmp/r277ab-on-2-lzyzl-2/work/r58-ep8/runtime/probeep_runtime/` 的取源包是 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/user-r58-source-20261204T112222Z/probeep-runtime-f4c7fa10da18ef7d.tar.gz`。它提供原生运行时，没有后来添加的EP2适配层。原生的观察、规划、标定、放置和传输函数已与私人副本逐函数比对，不能据此说整包相同。

私人副本：`/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204`。下表相对路径以此为准。8个关键文件与第3节本地分支快照逐字节一致。打包和挂接入口在 `/home/elongao/.codex/skills/probeep-qwen-ep2/scripts` 的 `ep2_package.py:25,297`、`native_baseline.py:46–76` 和 `native/bf16_worker.py:140`。这些证据确定代码路径，不代表22当前有服务加载它。

| 顺序 | Qwen3高吞吐EP2源码 | 对判断的影响 |
|---|---|---|
| ① 提前预测 | `adapter/ep2_predict.py:40–60` 的 `local_candidates`；`adapter/ep2_sidecar.py:294,340,413–456` | 按远端专家的预测调用数排序。队列可接续发送，当前每个目的端至多一笔预搬在途。单个专家的调用数看不出哪些Token还要访问同卡其他专家。 |
| ② 观测真实需求 | `adapter/ep2_attach.py:145–170` 的 `Batch.placement` | 交换真实计数与就绪信息，但交给原生规划器的是计数。共享就绪表留到规划结束后使用。 |
| ③ 确定执行卡 | `probeep_runtime/musa_prefill.py:315–351` 的 `prepare_placement` | 第320行调用 `select_critical_migrations` 筛选迁移，只查询正式缓存中的驻留状态。没有获准的副本就返回原卡。有获准项才准备槽位并写入 `routed`。预搬暂存区的就绪状态不参与这次筛选。 |
| ④ 使用已有预搬 | `adapter/ep2_sidecar.py:143–150,220–233,570–584` 的 `split_transfers / promote / adopt` | 只从原计划已要求的搬运中找匹配项。没有对应目的卡和专家，就不能新增去向。 |
| ⑤ 仲裁发送 | `adapter/ep2_attach.py:174` → `adapter/ep2_sidecar.py:125–131,469–503` | 比较待发首项和原生最大行数，平局优先真实需求。这里决定谁先发，返回的执行计划不变。 |

消费时序在 `probeep_runtime/musa_prefill.py:389–417,434–436`：先发起Dispatch，等待接收完成及必要的传输，再做 `before_ffn`、权重流同步和缓存提交，之后才执行FFN与Combine。`adapter/ep2_layer_trace.py:423–469` 的 `_ffn_rows` 和 `write_jsonl` 用于记录消费。不要把对所用权重的等待解释成在等预测结果。

**可以直接检验的反例：** 原生按冷搬成本否决某副本，而同一专家在该目的卡的暂存区已经就绪。如果原生返回空计划，后面的 `adopt` 会直接返回。即使预搬早到了，也没有机会用它重选执行卡。该分支可以从源码确定；这种情况在实机出现多少次，尚无同版本统计。

### 其他入口不能当作同一条调用链

83旧版由 `adapter/sglang_placement.py:81–145` 调用 `resident_placement.py:77–93` 和 `competition.py:99–154`，在原卡、常驻副本和已就绪的新副本中选择当前动作。它确实能改派，不能据此断言高吞吐版也用同一判断。`async_hotspots.py` 的通用管理器也不能替代高吞吐版的 `Sidecar`。以下仅作组件索引。

| 功能 | 代码位置 | 源码中实际做了什么 | 当前边界 |
|---|---|---|---|
| 预测器 | `probeep_runtime/qwen_learned_bridge.py:1-21,40-99`；`adapter/ep2_predict.py` | 从相邻层残差推断下一层 Top-8，使用专用 worker/stream | 是 Qwen3-30B-A3B 几何和权重契约；不是 Qwen4 通用预测器 |
| 物理槽位/副本 | `probeep_runtime/replica_cache.py:35-215` | 维护 home/replica slots、placement commit/freeze、ready route map | 物理放置基础存在；收益依赖真实 dispatch/FFN/Combine 路径 |
| 跨机规划 | `probeep_runtime/expert_migration.py:646-812` | lag-1 异步 D2H、side stream、非阻塞 poll，复用上一轮 committed placement | 是上一轮计划复用，不是当前层实时最优规划；受预算、slot、admission、layer limit 限制 |
| FFN/DeepEP 接入 | `probeep_runtime/sglang_plugin.py:186-205,261-339` | 在官方 DeepEP 后接 ProbeEP 的 FFN/packed W13 hook | 官方 DeepEP 仍拥有 dispatch、slot、combine 和通信；ProbeEP 并未接管完整数据面 |
| 消费前校验 | `adapter/predicted_batch.py:222-290` | 校验预测、消费者 fence、提交状态和实际 FFN slot rows | 有单批次/单目标层的配对证明，不等于全模型逐层闭环 |
| 逐层 trace | `probeep_runtime/sglang_deferred_trace.py:16-107` | 可选诊断目录、真实 MoE manifest、延迟回收 | 代码明确“不加 wait”；这是诊断路径，不能直接当性能路径 |
| 运行时 arm/skew | `probeep_runtime/benchmark_toggle.py:12,27-29,227-377` | 环境变量控制 arm、skew、admission、capture | 这些是控制状态；必须有 rank ACK、服务日志和实际 route 证据才能证明命中 |
| 逐层预测审计 | `scripts/audit_qwen_layers.py:13-16,27-46,68-149` | 检查 1–47 层、每请求×层×rank、live/archived Top-8 | 只证明预测/坐标一致性；源码明确不做 speculative copy 或 timing claim |
| 运行时审计 | `scripts/audit_qwen_run.py:32-45,70-110,126-169` | 检查 arm、ticket、跨 rank candidate/competition、transfer/consumed/timeline | 能证明运行链条是否命中，不能单独证明 TTFT 收益 |
| 专家阶段审计 | `scripts/audit_qwen_expert_stages.py:1-82` | 检查 dispatch、FFN、combine、物理 FFN 和重建误差 | 只读采样阶段证据，不是端到端性能证据 |

## 2. 历史数据：可以直接使用什么

### 2.1 Qwen3 真实 GPU 历史记录

主证据：

`/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/results.json`

环境是固定 83 双卡、TP2/EP2、Qwen3-30B-A3B BF16、47层、36条请求。它能直接支持“当时开启组出现回退且未通过等价门”的结论：

| 指标 | 预测关 | 预测开 | 开−关 |
|---|---:|---:|---:|
| TTFT P50 | 4275.04 ms | 5194.77 ms | +21.51% |
| TTFT P95 | 4607.31 ms | 5667.45 ms | +23.01% |
| 首 Token 序列等价 | — | 33/36 | 未通过 |
| 全层影子 Top-8 | — | 221866/266208 = 83.343% | 预测质量诊断 |
| CPU 冻结回放 | — | 221889/266208 = 83.352% | 与 GPU 影子接近 |
| 预测票据 | — | 853 | 运行时拆账 |
| 对应真实目标 | — | 835/853 = 97.89% | 命中目标的票据 |
| 实际预测副本消费 | — | 403/853 = 47.25% | 竞争胜出并执行 FFN |

**原始记录复核。** 从83同步到本机的 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-depth-trace-on-01-files/gpu-out/qwen-depth-trace-on-01/server.log` 解析3,384条记录，按批次和目标层配成1,692个双卡窗口。853次提交在评分时均已就绪。18次未匹配真实需求，835次匹配中403次选择新副本、300次选择常驻副本、132次保留原卡。432次当下未选用不能解释为搬晚，也不能保证后来一定没用。

**Qwen3行数回算方法。** `adapter/batch_evidence.py:92` 保存实际Top8；`adapter/sglang_placement.py:96–145` 只在目的卡上把选中的专家转到本地。按每卡64个原生专家恢复原卡映射，在目的卡实际Top8中选出包含该专家的行，逐决策核对选中行数与实际FFN行数相同，再数其余七个专家中还有几个属于对卡。剩余0个、1个、至少2个的行分别为1、58、2,885。与 `musa_prefill.py:397–402` 和DeepEP的 `deep_ep/buffer.py:330–337` 按Token与目的卡标记发送的接口一致。逐决策计数、两类样例及来源哈希：`/home/elongao/.codex/reviews/probeep-full-audit-20261228/mechanism-evidence-20261229.json`。

证据说明：

- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/19-qwen-effective-data-report-20261209.md`
- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/experiment-index.csv`
- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/evidence-manifest.json`

### 2.2 Qwen3 32并发历史服务

主证据目录：

`/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16`

该轮是 Qwen3-30B-A3B BF16、83 GPU0/1、32并发、4096输入/1024输出。正式服务原件的字段名是`ttft_ms`：预测开组原始值为588419.93/1085960.47 ms，换算为588.42/1085.96秒；历史基线约565.99/1043.98秒，输出整串仅1/32一致。它可作为“曾有严重回退/等价性问题”的历史证据，不能用作当前 Qwen4 结论。

### 2.3 Qwen4：把512条客户端对照单独列出来

这些运行用固定预测锚点和目标层。与前面的40层诊断分开。对照两侧均开启EPLB，右侧再启用当时的ProbeEP路径。每侧512条计时，按并发1、8、32分别64、192、256条，另外3条检查请求剔除。每一行左右的请求签名与采样初始布局一致；不同自然负载行的初始布局不相同，不能用两行百分比相减归因。

| 任务对与FFN配置 | 平均客户端TTFT（ms） | 平均端到端（ms） | 判读 |
|---|---:|---:|---|
| 自然 `s22anv1→s22rnv1`，M128→M128 | 15,968.97→15,946.17，−0.14% | 16,003.01→15,981.42，−0.13% | 答案精确匹配489→479；TTFT按并发依次+0.40%、−0.04%、−0.17% |
| 自然 `s22anv2→s22rnv2`，M64→M128 | 16,710.36→15,906.71，−4.81% | 16,743.55→15,941.72，−4.79% | 答案精确匹配490→475；包含FFN调优，不能归给ProbeEP |
| 偏载100 `s21a100v3→s21r100v3`，M128→M128 | 16,684.58→16,797.72，+0.68% | 16,785.96→16,901.54，+0.69% | 开启侧未记录实际改派 |
| 偏载100 `s21a100v4→s21r100v4`，M64→M64 | 17,666.09→17,621.10，−0.25% | 17,767.16→17,722.61，−0.25% | 开启侧同样未记录实际改派 |

**核到动作而非只看开关。** 两个自然负载开启组各271条策略记录中，发起字段非空14、17次，消费字段非空240、233次，含检查步骤，非唯一新搬副本数。已有副本可以复用。以上两组偏载的发起、消费、改派行数均为0，所以这两组不能回答逐层竞争有没有用。

代码与原始数据：`/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/`下按表中任务号查看 `package/serve.sh`、`mirror/*-prefill/run.log`、`mirror/*-data/client.jsonl` 和 `steps.jsonl`。固定层实现见 `s22rnv1/package/q4probe.py:31–83,123,170,217,259,264`。客户端计时按 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/gain15b-code/replay.py:54,72–73` 及同目录 `measure_client.py:79,130–138` 复核：请求前起表，流中首个非空正文或推理内容记TTFT，结束标记另记完成耗时。两个值均取客户端原始记录，没有用整批时间或网关时间代替。

### 两份早期诊断为什么不能直接配对

主报告：

`/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/qwen4-replay-evidence-20261224.md`

日志审计：

`/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/qwen4-replay-log-audit-20261224.md`

可读到的历史记录：

- `s21n0v2/q4f6n-data`：515条记录（512条计时、3条检查），TTFT 平均16791.25 ms，P50 9621.68 ms；8 rank q4clock 384条，FFN 15360条。
- `s22rnv16/q4f6r-data`：114条记录（112条计时、2条检查），TTFT 平均15589.50 ms，P50 11339.68 ms；q4clock 96条，FFN 3840条；`steps.jsonl` 61步，其中59步有 plan、9次 issued、49次 consumed，出现 `pred` 字段。

**已找回对应启动包。** 79的 `s22rnv16` 是诊断任务名，不能把它当作22号机器。其 `package/q4probe.py` 等4份脚本与准入清单的哈希一致，`steps.jsonl` 和两轮客户端文件与回放归档对应文件逐字节一致。下表仅解释执行行为，不以不同样本的延迟计算增益。

| 79历史运行 | 可查的启动配置 | 实际证据 |
|---|---|---|
| s21n0v2 | `package/serve.sh:49,62,72`，EPLB和ProbeEP都关 | 不是只关ProbeEP的对照 |
| s22rnv16 | `package/serve.sh:36–37,71`，EPLB为deepseek_vec，24个冗余位、手动重排一次，ProbeEP开 | 8个Rank记录第3层锚点，第4层选择第7–12层中的一层。61步中59步有计划，9次新发，49次使用中7次对应当步新发、42次复用先前副本 |

`package/q4probe.py:76–138,230,263,326` 用256行分块估计峰值，未缓存时扣一块，再按真实Top8核对改派。这不是每一层当前与下一层的时间比较。另一个本地副本 `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/private-p0-v1/q4f6-code/q4probe.py:240,384,462` 有后台选择逻辑，不能替代该次部署包。其他日志里的deepseek_temporal和缺失配置警告也不移入这轮解释。

### 2.4 DeepSeek-V2-Lite-Chat历史逐层预测

DeepSeek 逐层预测结果存在于：

`/home/elongao/Paper/big/reproduction-worktrees/promoe/reproduction/evidence/promoe-predictor-learned-online01-deepseek-full-20261123/unpacked/promoe-predictor-learned-online01-deepseek/output/results/`（其下 `request-*.json`）

这些 JSON 含 `metrics[{source_layer,target_layer,hits,slots,tokens,accuracy}]`，能支持逐层预测命中率分析；但现有盘点还没有把它们和正式同负载端到端 A/B 绑定，因此不能直接与 Qwen3 或 Qwen4 做性能百分比比较。

## 3. 79、83、22 与镜像/分支状态

### 3.1 本地可复用的源代码与交接快照

- ProbeEP 源码快照：`/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/sources/probeep-r277ab-qwen-20261204`
- MT-DeepEP 上游快照：同目录 `sources/MT-DeepEP-upstream/`，提交 `ca030a01450309bc4345ade8d143596e853f6068`
- fork worktree：`/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a`
- 分支：`probeep/sijiqing-sync-20261224`
- 当前提交：`8e5df58a1805666f5693e6d40aa8340babd167e4`
- 历史讨论入口：`https://github.com/yingzhou-bjtu/MT-DeepEP/pull/1`。本次源码结论以列明的本地文件为准，未把PR、79归档和私人适配版视为同一版本。

该目录是源码/文档快照，不是运行数据归档；模型、权重、凭据、容器层和运行日志没有提交到分支。

### 3.2 22 镜像

历史实时核验记录：

`/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/evidence/image-transfer-live-20261224.md`

固定镜像 ID 为 `sha256:c7a6ba7357fcfa12b30a3e7b78d17d739d30d3115591bff2d10276e99b208732`，22上存在，Docker报告大小约39.78GB，55层；当时只读核验，没有停止或重启容器。

### 3.3 12月29日三机只读核验

**归档目录名不能代表执行主机。** 79上的 `/data/zhouyu` 与83、22的 `/data/10.121.37.13` 指向同一NFS导出 `10.121.37.13:/data/zhouyu`。三处的 `yf-moe/lab/handoff/probeep-qwen4-assets-20261224/qwen4-probeep-assets-20261224.tar.gz` 与本机 `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/qwen4-probeep-assets-20261224.tar.gz` 相符。看见三份路径只代表三台机器都能读到同一份归档。

| 主机与实物 | 身份与核验 | 可以下的结论 |
|---|---|---|
| 79，Qwen4 | `yf-q4f6-20261221`，容器 `78053d774256`，镜像 `63177c556793`，代码 `f6ade2cfd5319390b8d892863ebfb0ebfb37a5f5` 加任务补丁。远端 `/data/zhouyu/yf-moe/lab/qwen4-replay-20261218/s22rnv34/q4f6-code` 及同级 `q4f6r-data`；容器内前缀为 `/data/10.121.37.13/`，见 `argv-prefill.json` | 任务的客户端驱动和Prefill退出码0。归档时共用Decode与路由服务没有终态。容器12月24日后为退出255；不能覆盖先前作业退出码。该镜像ID只在79查到，83、22未查到同一ID |
| 79，原始R277AB | 开启容器 `1107e4ff180c` 及关闭容器 `1d9fdd4bb352` 均已退出，镜像 `a3f0208fb2b9`；`/tmp/r277ab-on-2-lzyzl-2/work` 映射到 `/work` | 原运行时来源见第1节，历史取源包不代表当前挂载目录逐字未变 |
| 83，Qwen3 | 逐层追踪 `6c6035f71f32`、计时开启 `70a8b4e7df04`、关闭 `55c44e73f6dd`、准确率 `f7dc4b1960f9`，镜像 `c7a6ba7357fc` | 作业成功回执与后来容器退出255分开。4份启动、6份日志、12份结果逐一核对；失败的 `smoke-on-01` 退出1，不计入成功 |
| 22，MiMo-V2.5 | `cc7cf15bcaf5`，镜像 `a3f0208fb2b9`，核验时Decode容器运行；挂载脚本 `/tmp/probeep-r126-ll-1328-decode/probeep-cuda/tools/sglang_2x1_launch.py` | 模型健康回执来自12月24日 `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/resume22-runtime-20261224T191603.txt`，本次未重新请求生成 |
| 22，ProMoE | `c8f1d75ad971`，镜像 `a3f0208fb2b9`。远端 `/data/10.121.37.13/yf-moe/schemes/ProMoE/predictor-only-v1-20261123/runs/promoe-predictor-learned-online01-deepseek/results` | 36份请求与4份辅助原件一致；模型是DeepSeek-V2-Lite-Chat，不是V4.1 Flash |

83源文件根为 `/home/mccuseradmin/yf-probeep-r277ab-qwen-cpu-20261204/source/`。其下 `adapter-f8def709ba65fe6d/adapter/` 的 `competition.py`、`sglang_placement.py`、`batch_evidence.py`、`predicted_batch.py`、`resident_placement.py`，以及 `runtime-c2276406a368d941/probeep_runtime/musa_prefill.py`，共6份与本机私人副本相符。不能把这6份相同扩大成整套高吞吐适配已在83运行。

镜像 `c7a6ba7357fc` 在三机都有。22有交接文件和镜像，并不能证明22加载过79的逐层版。Qwen3分离部署的单路与双路验收还缺成功的完整证据，见 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/README.md` 及单路第006次退出记录。本次没有启动服务。

### 3.4 DeepSeek V4.1 Flash和MiMo能借用什么

- 真正的DeepSeek V4.1 Flash：79容器 `c2c71ad2861f`，镜像 `65a4cce002fe`。本机 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/dsf-gains/rve0.log:25`、`router-before-a.log` 和 `verified-moe-gateway-pair.json` 对应原生EPLB调整前后，64,000输入、输出1，8卡20个观测层。网关时间不等于客户端TTFT，不能作为ProbeEP开关对照。可以复用它对同张卡相邻设备事件的分段方法。
- 79的竞争实现：`/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/remote-docker-search-20261218/79/raw/rv-2de4f2259049d3d0.py:15,361,413,499,538`。同目录MiMo的 `earlysteadycapcompetition6.log`、`earlysteadycapdrift6.log` 和 `earlysteadycapdriftbase.log`有归档收据，但缺唯一容器绑定，不能与DeepSeek拼成同轮增益。
- 83的 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/remote-docker-search-20261218/83/raw/residual-d.log` 保留的808,563字节等于本次814,735字节文件的前缀，不记作完整相同。另6份文件相同。归档清单与这次的远端复查分别见第9节。

## 4. 现在到底实现了多少

| 原设计要求 | 79上Qwen4逐层版的证据 | 到完整设计还差什么 |
|---|---|---|
| 尽早预测，主计算不等预测 | 40层挂接，后台计算，取票时没结果就跳过 | 目前依赖前层统计和固定回调。还没证明从最早可用输入开始、结果一出即可发 |
| 提前搬运，真实路由到来后纠偏 | 实际发起262次，核对新副本、已有副本和原卡 | 对未发动作按剩余窗口、竞争带宽和本层代价重排；保留已提交动作 |
| 专家和Token共享安全窗口 | 权重预搬与物理改派有记录 | 未找到可证明Token按真实输入就绪后预发送、错误至多前转一次并正确合并的同轮记录；窗口为零时应禁用预发送 |
| 竞争改变本层选择，让后层更早结束 | 已按真实路由和计算块数比较本层候选 | 没有从同一状态比较“当前层优先也能预搬”和“主动留出资源”到同一终点的耗时 |
| 改派后真正用于计算 | 99次采用，权重与槽位动作有证据，8卡收发与FFN行数能对上 | 跨策略的逻辑Top8、门控和输出等价尚未验收；尚无完整方案的TTFT增益 |

**因此能判断的是实现差距，不能判断论文机制无效。** Qwen3高吞吐版的问题在于何时允许就绪副本进入备选。Qwen4逐层版已有这一步，缺的是如何评价两个方案的整体时间，以及怎样把判断本身的开销压下来。

## 5. 先改哪里，为什么

以下是基于原始设计和实测的修改建议，未修改部署代码。以79的逐层版为行为参照，在私人副本中做回归。保留已有的后台预测、实际权重核对和恢复机制。先改变实现开销，再改变选择规则，避免两项收益混在一起。

1. **先减少作出同一决定的耗时。** 针对 `q4act.py:627–675` 的 `count_slots`、跨卡归约和 `pair_device.py:12–52` 的选择，在真实Router输出的同一设备路径中复用已经存在的槽位计数；没有可复用计数时，尝试把计数和候选所需统计合到一次遍历。只在能给出相同全局结果时压缩交换量。保留必要的跨卡一致性和就绪确认，不能用Dispatch后才有的数据决定本次Dispatch。用原401次评估逐一检查选择不变。依据是分发前增加3.238 ms，优先检查其中的跨卡汇总，而非假定所有等待都能删。
2. **把“发不发”和“用了划不划算”分开。** 在 `rolling_cpu.cpp:36–91`、`online.cpp:80–90` 排候选时，参考私人版 `q4plan.choose` 的时间成本，将搬完的可能性、已有副本、被替换槽位和链路占用一起计算。候选带上层、批次和槽位版本，发布后在安全的通信机会尽早发出，过期直接跳过。真实路由到达后，在 `Inside.route` 只计算剩余成本，不能给已搬好的副本再收一笔完整搬运费。按每行Top8是否还能少发到一张卡、最忙卡FFN时长和换槽代价选去向。峰值块数相同不再直接判新副本赢。
3. **把论文要求的跨层选择放在真正能改去向的位置。** 在当前层物理ID写回和Dispatch提交之前，固定显存、现有副本、在途传输、链路预算和同一份预测。先算当前层优先、下一层只用空档的完成时间；再尝试给下一层留资源，重选当前层仍可改的去向。两者都可预搬，均算到下一层结束并计入未完成传输。只有后者更早结束才改。已经发出的继续；没预测、来晚或不能保证版本一致时沿用合法原计划。Qwen3高吞吐版若同步移植，必须把共同就绪表提前交给 `prepare_placement`，不能只在 `adopt` 之后改发送顺序。

4. **再接入有可用窗口的Token预发送。** 记录每行输入真正就绪、目的地提交和使用的时点。只有输入已就绪且共享通信预算有余量时才发。真实路由未命中时至多前转一次，确保结果只合并一次；没有窗口直接禁用。该项独立验收，不能把权重提前到达算作Token已预发送。

直观例子（假设值）：如果当前层让出链路要多花0.2 ms，下一层能比“只用空档”再少0.3 ms，额外判断又花0.04 ms，两个层合计才省0.06 ms。若正常空档已经能搬完，后层增量就是0，不值得让路。计算总跨度时，已经包含的等待或判断不得再减一次。

## 6. 最小验证：什么结果说明改对了

| 只改变一件事 | 用什么验证 | 判断标准 |
|---|---|---|
| 实现开销 | 先离线重放原401次评估。再固定决策、同初态、同8卡和请求顺序，互换运行先后 | 物理决定与原版一致，比较分发前区间、MoE和40层总跨度。在原4对上，其他项不变时，净省超过0.540 ms才会翻转均值；不是通用阈值 |
| 筛选与采用 | 复查27次否决、41次打平、唯一未就绪和第28步第27层。加入同一行仅剩一个或仍有多个远端专家的例子 | 只记确实消失的目的卡发送。事后真实路由只作评判，不提供给预测器。缺就绪证明不晋升，缺时间标定不报毫秒 |
| 竞争独立价值 | 同一预测、初态、预算下，对比仅EPLB、EPLB加空档预搬、EPLB加允许改变当前去向的竞争；另测只决策不搬运的开销 | 真正的竞争收益只看后两种预搬方案之差。空档足够时不额外牺牲本层；冲突时同时报告本层损失、后层节省和两层净值 |
| 逐层至客户端 | 先核8卡的逻辑Top8、门控、物理去向、权重版本、FFN行数、槽位恢复和输出。通过后再独立做低干扰的客户端对照 | 分开报每层、40层、客户端并发1/8/32的TTFT。输出不等价须列差异并停止作性能验收。仪器未采集的带宽不按字节除时间补作实测 |

## 7. 数据证据登记：路径、身份、真实性与可用边界

下面登记的是本报告实际使用的原件或本地同步副本。`真实性`表示文件是否能由原始记录、哈希或只读同步关系复核；它不表示该数据已经满足同负载 A/B 性能合同。

| 数据/证据 | 绝对路径 | 主机/容器/代码身份 | 类型与真实性 | 可以支持 | 不能支持 |
|---|---|---|---|---|---|
| 79的Qwen4逐层版 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv34/` 下的 `package/`、`admitted.json`、`container.json`、`mirror/`、`commands/` | 79，78053d774256，镜像ID 63177c556793，版本f6ade2cf加独立补丁 | 31份包文件、预测库、8卡绑定与7,040份卡层记录 | 分段、去向与消费 | 诊断样本不能代替TTFT或证明输出等价 |
| Qwen3 结果汇总 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/results.json` | 83，worker35083；同一历史 campaign 的 SGLang 原件；精确镜像摘要未随该文件保存 | 本地同步 JSON，和证据清单同目录，真实性可复核 | Qwen3 36 请求的 OFF/ON TTFT、等价性、预测票据拆账 | 不能补出镜像 digest、源码 commit，不能外推 Qwen4 |
| Qwen3 实验分类 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/experiment-index.csv` | 同上；合同、样本数和有效性标签写在原件 | 本地分类索引 | 哪些是基线、回退、诊断或不可比实验 | 不能替代原始服务日志 |
| Qwen3 32 并发服务结果 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16/service-result.json` | 83/worker35083（由上级 `bench-status-6d29a02fe9ee416e.json` 的 host/target 字段确认）；代码目录 `/src/qwen-live29-83-predicted-competition-16`；SGLang runtime version `0.0.0.dev12902+ge24de6d29.d20260717`；Python `/root/.virtualenvs/sglang-default/bin/python`；容器/镜像 digest 未记录 | 32 请求服务原件，`success=true`，并由 bench-status 关联到同一作业 | 这轮的 TTFT/TPOT/E2E、请求合同和完成数 | 不能作为当前 Qwen4 或正式 ProbeEP gain；该轮输出等价性历史上未通过 |
| Qwen3 启动合同 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16/server-launch.json`、`server-info.json`、`model-info.json` | 83/worker35083；Qwen3MoeForCausalLM；TP2/EP2、DeepEP、BF16；runtime version 同上；`enable_eplb=false`；`current_arm=learned_live_load`、`competition_policy=craft` | 启动参数和服务状态原件 | 该轮真实使能的模型/并行/后端/开关 | 不能证明所有 ProbeEP 子开关都开启，也不能补齐镜像 digest |
| Qwen3 运行时事件 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/bench-status-deb1e43e8220bf23.json`及同目录 `bench-archive-part-*.json` | host=worker35083，target=83，服务 session 原件 | 运行时回执；包含 `decision=e122->r0`、`planned_rows=37`、`observed_rows=37`、rank 0/1 记录 | 证明一部分实际 layer decision/FFN rows 事件可见 | 该回执本身不是全层、多候选、跨机完整闭环 |
| 83旧版Top8与决策 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-depth-trace-on-01-files/gpu-out/qwen-depth-trace-on-01/server.log` | 83，EP2，BF16，双卡成对 | 从3,384条未截断事件复核 | 新旧副本、实际消费和行发送回算 | 不是高吞吐版运行证明 |
| 79的Qwen4诊断运行 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv16` 下的 `admitted.json`、`container.json`、`campaign-owner.json`、`package/`、`mirror/q4f6r-prefill/run.log`、`mirror/q4f6r-data/steps.jsonl` | 79，yf-q4f6-20261221，容器78053d774256，SGLang修订f6ade2cfd5319390b8d892863ebfb0ebfb37a5f5，镜像摘要sha256:01ae69bcd4357ad9d3561a9bbd8fd0fcfc2a7640a19fecba8b3fd48c149bd86b | 启动脚本与清单匹配，日志和回放同源 | 真实固定层策略和复用 | 不支持逐层策略或同负载时间收益 |
| 79的Qwen4另一组 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s21n0v2/package/serve.sh` | 相同容器和镜像，配置不同 | 对应归档客户端记录 | 还原两个开关 | 不是EPLB单开 |
| Qwen4 原始归档 | `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/replay-local/s21n0v2-q4f6n-data.tar.gz`、`s22rnv16-q4f6r-data.tar.gz` | NFS原件来自79侧读回；归档SHA256分别为 `5b1516...e7aaf`、`2b04e9...18786` | 原始压缩包，已做大小和哈希核验 | 可重新检查逐rank q4clock、FFN和`s22`的`steps.jsonl` | 不含完整镜像/代码身份，也不是同负载正式实验 |
| DeepSeek逐层预测 | `/home/elongao/Paper/big/reproduction-worktrees/promoe/reproduction/evidence/promoe-predictor-learned-online01-deepseek-full-20261123/unpacked/promoe-predictor-learned-online01-deepseek/output/results/`（其下 `request-*.json`） | 22，c8f1d75ad971，镜像a3f0208fb2b9；未绑定服务性能实验 | 本地逐请求JSON，字段结构可读 | `source_layer→target_layer` 的 hits/slots/tokens/accuracy | 不能直接与Qwen3/Qwen4拼成性能百分比，也不能证明当前ProbeEP实现 |
| ProbeEP源码快照 | `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/sources/probeep-r277ab-qwen-20261204` | 本地快照名 `r277ab-qwen-20261204`；fork worktree提交 `8e5df58a1805666f5693e6d40aa8340babd167e4`；上游快照 `ca030a...`；79原运行源归档 `user-r58-source-20261204T112222Z` | 源码/文档快照，不含模型、凭据、容器层、运行日志 | 代码是否存在、函数边界、环境变量门控 | 不能代替某一轮服务已加载该源码的运行证据 |
| 22镜像交接 | `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/evidence/image-transfer-live-20261224.md` | 22/worker31022；镜像ID `sha256:c7a6...8732`，约39.78GB，55层 | 22只读Docker核验记录 | 镜像存在且当时未停止容器 | 不能证明当前会话仍在运行，也不能证明该镜像含Qwen4 ProbeEP闭环 |

**读表规则**：只有同时具备“原始运行合同+主机身份+实际事件+同负载对照”的记录，才可进入正式性能结论。仅有字段、计划、回放或源码的记录进入诊断/待验证区。

## 8. 功能使能矩阵：源码、配置与运行证据分开看

| 功能 | 源码是否存在 | 主要使能门 | 本地运行证据 | 当前判定 |
|---|---|---|---|---|
| Qwen3旧版 | 见第1节其他入口 | 预测策略、就绪状态、真实选择 | 新副本403次，常驻923次，原卡366次 | 证实改派和消费，不证明全方案 |
| 高吞吐异步预测和早发 | ep2_predict、Sidecar.begin、_continue | 挂接后按模式启动 | 找到代码，不用83旧版记录代替 | 同版本动作及时间待验 |
| 真实路由与竞争 | Batch.placement、Sidecar.compete | 真实统计，预搬和消费模式共享仲裁 | 先确定去向，后仲裁 | 尚缺提交前联合比较 |
| 槽位与就绪 | Landing.promote、Sidecar.adopt | 只有消费模式可替换匹配的原计划搬运 | 检查版本和完成事件 | 不能仅凭权重就绪断言有FFN收益 |
| Qwen4固定层版 | 见第2.3节 | 锚点3，候选7–12 | 自然组有真实发起与消费，列出的两组偏载均无实际改派 | 同配置与换FFN须分开 |
| Qwen4逐层版 | 第1节 `Inside.route`、`_decide` | 前层输入、0:40、M128，逐层观测开启 | 8卡绑定、99次实际选用新副本 | 未证实主动权衡相邻层的时间 |
| 私人P0版 | `q4plan.choose`、`_offer` | 后台候选与一致性复核 | 本地实现与模拟，缺同版服务实测 | 不替代79实机证据 |
| 逐层追踪 | `sglang_deferred_trace.py:16-107`、`scripts/audit_qwen_layers.py:13-149`、`audit_qwen_run.py` | `PROBEEP_NORMAL_LAYER_DUMP_DEFERRED=1`及诊断目录；`audit_qwen_layers`固定1–47层 | Qwen3 full47 shadow/CPU replay和trace-on原件存在 | 逐层诊断可用；脚本明确不作 speculative copy/timing claim |


## 9. 可复核索引

**12月29日增量核验。** 本地根目录为 `/home/elongao/.codex/reviews/probeep-full-audit-20261228`。下列文件名相对此目录，可点开查看。旧索引如与这次复查不同，主机、版本和动作以本节新增原件为准。

| 查什么 | 本地索引和覆盖范围 |
|---|---|
| 主机、脚本及同轮性 | [crosscheck-20261229.json](crosscheck-20261229.json) · 三机原件匹配、部署包、分组、计时差。79远端匹配60份客户端、38份步骤记录、57份策略文件和61份启动脚本；另有4个任务的策略和启动脚本仅本地有，未列作已部署 |
| Qwen4逐个作业 | [q4-run-index-20261229.json](q4-run-index-20261229.json) · 68个目录，69份客户端记录，30份有512条计时记录。清单文件2,223份匹配；部署包1,366份匹配，早期run、dual、window、reduce共138项在预期本地位置缺失。`s22anv6` 没有客户端结果。作业目录存在不等于成功 |
| 每次为什么采用或放弃 | [q4-choice-20261229.json](q4-choice-20261229.json) · 401次评估，逐条列出候选、真实负载回算与已有选择 |
| 逐层是否真正用于计算 | [q4-whole-20261229.json](q4-whole-20261229.json) · 22次前向、8卡、40层、权重核对与收发差异。另见[83的403次改派回算](mechanism-evidence-20261229.json) |
| DeepSeek与MiMo旧文件 | [history-20261229.json](history-20261229.json) · 66份旧文件的来源和归档核验，非66次性能试验 |
| 文件级检索 | [catalog-scope-20261229.json](catalog-scope-20261229.json) · 8个指定本地资料根、211,808份常规文件。全路径和哈希在本地 `/home/elongao/.codex/reviews/probeep-full-audit-20261228/file-catalog-20261229.csv.gz`。不含凭据、版本库内部目录和符号链接，不声称遍历三机所有磁盘 |

本次远端只读命令、认领、返回和结构化回执保存在 `/home/elongao/.codex/reviews/probeep-full-audit-20261228/live-20261229/`，按主机号查 `*-inventory.json`、`*-runtime.json`、`*-matched.json`、`*-sources.json` 和对应的 `*-claim.json`，另有79与83的 `*-provenance.json`。仅同步了本次核验产生的记录，未把历史归档缺项算作已恢复。没有运行新服务或修改实验源码、正式腾讯文档。

### 12月28日原有索引（保留作历史记录）

本报告引用的核心原件和源码锚点已登记到：

`/home/elongao/.codex/reviews/probeep-full-audit-20261228/evidence-index-20261228.json`

相关实验根目录的只读规模与文件类型统计登记到：

`/home/elongao/.codex/reviews/probeep-full-audit-20261228/root-catalog-20261228.json`

索引只读记录文件存在性、大小、SHA-256（目录则记录文件计数和样例）、数据身份、用途以及关键源码匹配行。它用于复核“报告引用的是什么原件”，不把哈希本身当成运行收益证据。

逐对象的路径、主机、容器/镜像、代码版本、真实性和可用边界闭合情况另见：`/home/elongao/.codex/reviews/probeep-full-audit-20261228/provenance-closure-matrix-20261228.json`。矩阵对每个对象的主机、容器/镜像、代码版本和真实性分别标注`closed`、`partial`、`missing`或`not_applicable`；“partial/missing”是证据边界，不是对数据内容的否定。

对原件中的主机、容器、镜像digest、runtime版本、代码commit和启动命令字段还做了只读存在性扫描：

`/home/elongao/.codex/reviews/probeep-full-audit-20261228/provenance-scan-20261228.json`

扫描结果保留“字段存在”与“字段缺失”的区别；没有找到的镜像digest、容器ID或代码commit不做推断。

特别是DeepSeek目录中的`source_api_commit`、`model_revision`等是数据集或环境元数据字段；本报告不把它们等同于承载该性能结果的容器、服务代码或运行命令身份。
