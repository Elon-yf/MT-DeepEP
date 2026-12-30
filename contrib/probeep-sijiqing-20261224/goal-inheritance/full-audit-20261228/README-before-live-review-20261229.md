# ProbeEP的竞争应该发生在哪里？

2026年12月29日修订 · 原始设计、源码与历史运行对照

**第一处要改的是决定每个Token去哪张卡执行的代码。** Qwen3高吞吐版已经能提前搬权重，但原生规划器先选定执行卡。预测命中后，只能给已选中的位置供应权重。原设计还要求：在决定执行卡之前，把已就绪的副本、当前真实需求和下一层预测放在一起，判断换一种安排能否更早完成。

旧版审计把另一路实现的队列上限当成主要问题。这个判断撤回。提高同时搬运的数量不会让一个已被排除的执行位置重新进入选择。

## 一次改派到底省了什么

**83上Qwen3旧版的403次新副本胜出，实际执行了2,944次专家调用。按原始Top8回算，只有1行因此不再需要发到对卡。** 其余2,943行仍有其他专家在对卡。403次决策中有402次没有消除任何一行发往对卡的需求。

例如，日志中0号卡上的一行输入选了专家 `45、109、4、29、93、122、13、30`。按初始布局，109、93、122在1号卡。把122搬回来，另外两个仍在1号卡，这行输入还得发过去一次。另一行在1号卡，选了 `30、107、113、65、101、86、103、110`，只有30在对卡。把30搬回来才省下一次发送。

这个回算以所有专家在原卡执行为参照，只数“同一Token到同一目标卡”的必要发送。它没有测链路流量，也没有与使用常驻副本的策略对比。即使发送行数不降，最忙卡的FFN也可能变快。**现有结果说明计数不能代表通信收益，还不能给TTFT回退定因。**

## 原始设计和论文要求的判断

技术报告《ProbeEP Rendezvous》§§4–9要求预测先行、真实路由到达后修正剩余动作，专家放置和Token去向共同决策。§17的最小版本甚至允许只预测一个热点。关键是这个热点能不能改变方案，以及改变以后是否值得。

论文v16把竞争写成两种选择。出发时刻、预测结果、已发传输、显存和可用带宽完全相同。两者都可以预搬。

| 选择 | 现在如何执行 | 以后如何准备 |
|---|---|---|
| 当前层优先 | 先排好当前层 | 用剩余空档为下一层准备 |
| 跨层竞争 | 给下一层预留一部分资源，重新安排当前层尚未提交的执行位置 | 看提前准备省下的等待能否覆盖当前层多花的时间 |

**竞争净收益＝相对当前层优先方案，后续少花的时间－当前层多花的时间。** 两边算到同一终点。先看相邻两层时，还要计入结束后仍占用资源的工作。如果空档本来就足以搬完，提前抢占当前层资源不会额外省时。已经在途的传输继续，已经提交的去向不变，主计算不等预测。

**论文中的路由回放也把这两部分分开了。** 36条请求、两张卡、每卡23对相邻层，共1,656个窗口，每个窗口假设一次可选机会。只顾当前层可避免1,041次跨卡行发送，用空档准备后为1,286次，再允许竞争为1,337次。合计新增296次里，245次来自空档，只有51次来自改变当前选择（后面少发164次，当前多发113次）。配对起点后移一层，两部分为196次和34次。这是特定机会约束下的离线计数，不能换算成毫秒或TTFT百分比。

### 依据到哪里为止

- 原始技术报告：`/home/elongao/Paper/big/doc/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md`。第204行讨论关键路径，第266行讨论可用窗口，第306行给出执行顺序，第325行解释多流水，第575行限定首版范围。这是设计假设。
- ProbeEP论文：`/home/elongao/Paper/papers/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP/ieee-draft/main.tex`，与v16归档正文一致。第517–546行定义比较，第565–605行给出修正与搜索，第639–641行明确区分固定方案供权重和改变方案，第1122行是上述回放拆分。回放原件：`/home/elongao/Paper/papers/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP/revisions/spatiotemporal-v15-YpGO2eNT/route-check.json`。
- [PROBE §4.3，式8](https://arxiv.org/pdf/2602.00509v2#page=7)支持联合安排专家与Token，并看最慢卡的计算与通信。[CRAFT §4.2.1](https://arxiv.org/pdf/2603.28768v2#page=6)支持按不同副本预算回放各层负载变化。两者都不能证明此处实现了论文中的跨层比较，日志里的策略名也不能证明复现了CRAFT。
- [AdapMoE §4.3](https://arxiv.org/pdf/2408.10284v1#page=4)可参考如何跳过已有缓存的搬运，[SlimCaching §IV](https://arxiv.org/pdf/2507.06567v3#page=7)可参考多个候选间的相互影响。这里的两方案时间差来自ProbeEP论文。下面的修改顺序是对本地源码的工程判断。

## 1. 从部署入口追到物理路由

**源码从哪里来。** 79原运行目录 `/tmp/r277ab-on-2-lzyzl-2/work/r58-ep8/runtime/probeep_runtime/` 的取源包是 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/user-r58-source-20261204T112222Z/probeep-runtime-f4c7fa10da18ef7d.tar.gz`。它提供原生运行时，没有后来添加的EP2适配层。原生的观察、规划、标定、放置和传输函数已与私人副本逐函数比对，不能据此说整包相同。

私人副本：`/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204`。下表相对路径以此为准。8个关键文件与第3节本地分支快照逐字节一致。打包和挂接入口在 `/home/elongao/.codex/skills/probeep-qwen-ep2/scripts` 的 `ep2_package.py:25,297`、`native_baseline.py:46–76` 和 `native/bf16_worker.py:140`。这些证据确定代码路径，不代表22当前有服务加载它。

| 顺序 | Qwen3高吞吐EP2源码 | 对判断的影响 |
|---|---|---|
| ① 提前预测 | `adapter/ep2_predict.py:40–60` 的 `local_candidates`；`adapter/ep2_sidecar.py:294,340,413–456` | 按远端专家的预测调用数排序。队列可接续发送，当前每个目的端至多一笔预搬在途。单个专家的调用数看不出哪些Token还要访问同卡其他专家。 |
| ② 观测真实需求 | `adapter/ep2_attach.py:145–170` 的 `Batch.placement` | 交换真实计数与就绪信息，但交给原生规划器的是计数。共享就绪表留到规划结束后使用。 |
| ③ 确定执行卡 | `probeep_runtime/musa_prefill.py:315–351` 的 `prepare_placement` | 第320行筛选迁移，只查询正式缓存中的驻留状态。没有获准的副本就返回原卡。有获准项才准备槽位并写入 `routed`。预搬暂存区的就绪状态不参与这次筛选。 |
| ④ 使用已有预搬 | `adapter/ep2_sidecar.py:143–150,220–233,570–584` 的 `split_transfers / promote / adopt` | 只从原计划已要求的搬运中找匹配项。没有对应目的卡和专家，就不能新增去向。 |
| ⑤ 仲裁发送 | `adapter/ep2_attach.py:174` → `adapter/ep2_sidecar.py:125–131,469–503` | 比较待发首项和原生最大行数，平局优先真实需求。这里决定谁先发，返回的执行计划不变。 |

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

**原始记录复核。** 从83的 `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-depth-trace-on-01-files/gpu-out/qwen-depth-trace-on-01/server.log` 解析3,384条记录，按批次和目标层配成1,692个双卡窗口。853次提交在评分时均已就绪。18次未匹配真实需求，835次匹配中403次选择新副本、300次选择常驻副本、132次保留原卡。432次当下未选用不能解释为搬晚，也不能保证后来一定没用。

**首页回算方法。** `adapter/batch_evidence.py:92` 保存实际Top8；`adapter/sglang_placement.py:96–145` 只在目的卡上把选中的专家转到本地。按每卡64个原生专家恢复原卡映射，在目的卡实际Top8中选出包含该专家的行，逐决策核对选中行数与实际FFN行数相同，再数其余七个专家中还有几个属于对卡。剩余0个、1个、至少2个的行分别为1、58、2,885。与 `musa_prefill.py:397–402` 和DeepEP的 `deep_ep/buffer.py:330–337` 按Token与目的卡标记发送的接口一致。逐决策计数、两类样例及来源哈希：`/home/elongao/.codex/reviews/probeep-full-audit-20261228/mechanism-evidence-20261229.json`。

证据说明：

- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/19-qwen-effective-data-report-20261209.md`
- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/experiment-index.csv`
- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/evidence-manifest.json`

### 2.2 Qwen3 32并发历史服务

主证据目录：

`/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16`

该轮是 Qwen3-30B-A3B BF16、83 GPU0/1、32并发、4096输入/1024输出。正式服务原件的字段名是`ttft_ms`：预测开组原始值为588419.93/1085960.47 ms，换算为588.42/1085.96秒；历史基线约565.99/1043.98秒，输出整串仅1/32一致。它可作为“曾有严重回退/等价性问题”的历史证据，不能用作当前 Qwen4 结论。

### 2.3 Qwen4 历史回放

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

### 2.4 DeepSeek 历史逐层预测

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

### 3.3 当前会话连接边界

上次会话检查（2026-12-28 17:03，使用 `sijiqing --status 79/83/22` 只读核验）返回：22 为 `shell-detected`，79/83 控制会话为 `starting` 且未选择目标。因此本报告不把历史22核验冒充为本轮新鲜远端读取；当前报告依赖本地已同步证据。恢复远端读取后只做只读核对，不重复启动实验。

## 4. 三条路径各能证明什么

| 对象 | 已确认 | 还不能下的结论 |
|---|---|---|
| Qwen3旧版，83实机 | 新副本确实被FFN消费，单专家改派很少消除整行发送。历史首Token仅33/36一致 | 不能把回退归因于预测错误或队列深度，不能据此否定完整机制 |
| Qwen3高吞吐版，源码 | 已有逐层异步预测、早发、真实计数交换、匹配后复用 | 预测未进入当前放置准入，不能用旧版403次消费证明此路径实机收益 |
| Qwen4，79诊断 | 固定层策略有实际发起和复用，找到了对应启动包 | 不属于逐层联合方案。对照同时改变EPLB和负载，不能单独归因 |

## 5. 按什么顺序改

1. **先把评估和生效拆开。** 在私人副本的 `Batch.placement` 取得共享就绪状态后，让它在 `select_critical_migrations` 过滤之前进入候选。原卡、正式常驻、可安全使用的暂存副本、新搬运都要能参选。计入暂存转正式槽位的真实开销。先生成两个不改缓存和路由的备选计划，最后只生效一次。直接提前调用 `compete()` 或运行两次有副作用的原生函数都不行。
2. **给评分保留每行共享关系。** 以真实Top8和源卡为准，保留或压缩表示每行还需访问的卡，候选包含能共同消掉一次发送的小组合。算完改派后重算最忙卡负载、Dispatch和Combine。可能只改善计算，也可能只省通信，最终按同一终点时间选，不把行数直接当时间。
3. **再做跨层比较。** 两方案共用显存、链路、已发传输和截止时间。真实路由到来时只重排未发、未提交部分。超时走原生，不引入主计算等待。原报告包含Token预发；它必须等真实激活就绪，有安全窗口才发，还要实现失配恢复与唯一合并。首步只改放置，不能据此宣称完整设计已实现。

## 6. 最小验证：什么结果能说明改对了

| 用同一输入验证 | 通过条件 |
|---|---|
| 一个预搬副本已就绪，按冷搬价格会被拒，计入实际转槽成本后值得用 | 新版能改变物理执行卡，旧版不能。过期或未就绪时不得误用。逻辑Top8、权重和每个调用唯一性不变 |
| 同一行还剩两个远端专家，或只剩一个 | 前者只搬一个不能记为省去整行；最后一个移走才计一次。同步核对最忙卡负载 |
| 空档足够，或本层与下层确实冲突 | 空档足够时竞争没有额外收益。冲突时只在后续节省超过当前代价及时间余量时改变计划，已发工作保持一致 |
| 以上通过后，在同一模型、同初态、相同请求对照 | 分别记录只看当前、空档预搬、允许竞争。核对各卡真实路由、实际消费与输出，再分列整层、全部层和客户端TTFT。当前尚无该结论 |

## 7. 数据证据登记：路径、身份、真实性与可用边界

下面登记的是本报告实际使用的原件或本地同步副本。`真实性`表示文件是否能由原始记录、哈希或只读同步关系复核；它不表示该数据已经满足同负载 A/B 性能合同。

| 数据/证据 | 绝对路径 | 主机/容器/代码身份 | 类型与真实性 | 可以支持 | 不能支持 |
|---|---|---|---|---|---|
| Qwen3 结果汇总 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/results.json` | 83，worker35083；同一历史 campaign 的 SGLang 原件；精确镜像摘要未随该文件保存 | 本地同步 JSON，和证据清单同目录，真实性可复核 | Qwen3 36 请求的 OFF/ON TTFT、等价性、预测票据拆账 | 不能补出镜像 digest、源码 commit，不能外推 Qwen4 |
| Qwen3 实验分类 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/experiment-index.csv` | 同上；合同、样本数和有效性标签写在原件 | 本地分类索引 | 哪些是基线、回退、诊断或不可比实验 | 不能替代原始服务日志 |
| Qwen3 32 并发服务结果 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16/service-result.json` | 83/worker35083（由上级 `bench-status-6d29a02fe9ee416e.json` 的 host/target 字段确认）；代码目录 `/src/qwen-live29-83-predicted-competition-16`；SGLang runtime version `0.0.0.dev12902+ge24de6d29.d20260717`；Python `/root/.virtualenvs/sglang-default/bin/python`；容器/镜像 digest 未记录 | 32 请求服务原件，`success=true`，并由 bench-status 关联到同一作业 | 这轮的 TTFT/TPOT/E2E、请求合同和完成数 | 不能作为当前 Qwen4 或正式 ProbeEP gain；该轮输出等价性历史上未通过 |
| Qwen3 启动合同 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16/server-launch.json`、`server-info.json`、`model-info.json` | 83/worker35083；Qwen3MoeForCausalLM；TP2/EP2、DeepEP、BF16；runtime version 同上；`enable_eplb=false`；`current_arm=learned_live_load`、`competition_policy=craft` | 启动参数和服务状态原件 | 该轮真实使能的模型/并行/后端/开关 | 不能证明所有 ProbeEP 子开关都开启，也不能补齐镜像 digest |
| Qwen3 运行时事件 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/bench-status-deb1e43e8220bf23.json`及同目录 `bench-archive-part-*.json` | host=worker35083，target=83，服务 session 原件 | 运行时回执；包含 `decision=e122->r0`、`planned_rows=37`、`observed_rows=37`、rank 0/1 记录 | 证明一部分实际 layer decision/FFN rows 事件可见 | 该回执本身不是全层、多候选、跨机完整闭环 |
| 83旧版Top8与决策 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-depth-trace-on-01-files/gpu-out/qwen-depth-trace-on-01/server.log` | 83，EP2，BF16，双卡成对 | 从3,384条未截断事件复核 | 新旧副本、实际消费和行发送回算 | 不是高吞吐版运行证明 |
| 79的Qwen4诊断运行 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s22rnv16` 下的 `admitted.json`、`container.json`、`campaign-owner.json`、`package/`、`mirror/q4f6r-prefill/run.log`、`mirror/q4f6r-data/steps.jsonl` | 79，yf-q4f6-20261221，容器78053d774256，SGLang修订f6ade2cfd5319390b8d892863ebfb0ebfb37a5f5，镜像摘要sha256:01ae69bcd4357ad9d3561a9bbd8fd0fcfc2a7640a19fecba8b3fd48c149bd86b | 启动脚本与清单匹配，日志和回放同源 | 真实固定层策略和复用 | 不支持逐层策略或同负载时间收益 |
| 79的Qwen4另一组 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew/s21n0v2/package/serve.sh` | 相同容器和镜像，配置不同 | 对应归档客户端记录 | 还原两个开关 | 不是EPLB单开 |
| Qwen4 原始归档 | `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/replay-local/s21n0v2-q4f6n-data.tar.gz`、`s22rnv16-q4f6r-data.tar.gz` | NFS原件来自79侧读回；归档SHA256分别为 `5b1516...e7aaf`、`2b04e9...18786` | 原始压缩包，已做大小和哈希核验 | 可重新检查逐rank q4clock、FFN和`s22`的`steps.jsonl` | 不含完整镜像/代码身份，也不是同负载正式实验 |
| DeepSeek逐层预测 | `/home/elongao/Paper/big/reproduction-worktrees/promoe/reproduction/evidence/promoe-predictor-learned-online01-deepseek-full-20261123/unpacked/promoe-predictor-learned-online01-deepseek/output/results/`（其下 `request-*.json`） | 主机、容器、镜像、代码提交和同负载服务命令未在这组JSON中闭合 | 本地逐请求JSON，字段结构可读 | `source_layer→target_layer` 的 hits/slots/tokens/accuracy | 不能直接与Qwen3/Qwen4拼成性能百分比，也不能证明当前ProbeEP实现 |
| ProbeEP源码快照 | `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/sources/probeep-r277ab-qwen-20261204` | 本地快照名 `r277ab-qwen-20261204`；fork worktree提交 `8e5df58a1805666f5693e6d40aa8340babd167e4`；上游快照 `ca030a...`；79原运行源归档 `user-r58-source-20261204T112222Z` | 源码/文档快照，不含模型、凭据、容器层、运行日志 | 代码是否存在、函数边界、环境变量门控 | 不能代替某一轮服务已加载该源码的运行证据 |
| 22镜像交接 | `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/evidence/image-transfer-live-20261224.md` | 22/worker31022；镜像ID `sha256:c7a6...8732`，约39.78GB，55层 | 22只读Docker核验记录 | 镜像存在且当时未停止容器 | 不能证明当前会话仍在运行，也不能证明该镜像含Qwen4 ProbeEP闭环 |
| 12月28日会话只读状态 | `/home/elongao/.codex/reviews/probeep-full-audit-20261228/current-session-readonly-status-20261228.json` | 本机控制会话：79/83为`starting`且未选定目标；22为`shell-detected`，身份回执分别在`/run/user/1000/sijiqing-connect*/` | 本机状态文件与控制套接字核验 | 证明本轮没有执行新实验，且没有可直接读取的79/83新鲜远端目标 | 不证明服务进程、容器镜像或代码已在远端当前会话加载 |

**读表规则**：只有同时具备“原始运行合同+主机身份+实际事件+同负载对照”的记录，才可进入正式性能结论。仅有字段、计划、回放或源码的记录进入诊断/待验证区。

## 8. 功能使能矩阵：源码、配置与运行证据分开看

| 功能 | 源码是否存在 | 主要使能门 | 本地运行证据 | 当前判定 |
|---|---|---|---|---|
| Qwen3旧版 | 见第1节其他入口 | 预测策略、就绪状态、真实选择 | 新副本403次，常驻923次，原卡366次 | 证实改派和消费，不证明全方案 |
| 高吞吐异步预测和早发 | ep2_predict、Sidecar.begin、_continue | 挂接后按模式启动 | 找到代码，不用83旧版记录代替 | 同版本动作及时间待验 |
| 真实路由与竞争 | Batch.placement、Sidecar.compete | 真实统计，预搬和消费模式共享仲裁 | 先确定去向，后仲裁 | 尚缺提交前联合比较 |
| 槽位与就绪 | Landing.promote、Sidecar.adopt | 只有消费模式可替换匹配的原计划搬运 | 检查版本和完成事件 | 不能仅凭权重就绪断言有FFN收益 |
| Qwen4 | 见第2.3节 | 固定锚点和目标范围 | 61步记录已对齐 | 仅诊断 |
| 逐层追踪 | `sglang_deferred_trace.py:16-107`、`scripts/audit_qwen_layers.py:13-149`、`audit_qwen_run.py` | `PROBEEP_NORMAL_LAYER_DUMP_DEFERRED=1`及诊断目录；`audit_qwen_layers`固定1–47层 | Qwen3 full47 shadow/CPU replay和trace-on原件存在 | 逐层诊断可用；脚本明确不作 speculative copy/timing claim |

## 9. 可复核索引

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

**12月29日补充索引**：`/home/elongao/.codex/reviews/probeep-full-audit-20261228/mechanism-evidence-20261229.json`。12月28日索引描述当时已查范围，Qwen4身份和源码关系以本次补充为准。本次未检查远端实时服务，未修改实验源码或正式腾讯文档。
