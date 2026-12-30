# ProbeEP 全量代码、数据与使能审计

日期：2026-12-28  
范围：79、83、22 历史交接与本地证据；ProbeEP R277AB/Qwen 适配源码；不重跑无关实验，不修改正式腾讯文档。

## 先读结论

当前可以确认：ProbeEP 的**预测、预搬、竞争选择、物理槽位、真实消费审计和逐层审计脚本都存在**，但当前实现仍是一个受限原型，而不是预期的“每层异步预测、多个候选持续搬运、真实热点到达后继续竞争、消费前确认”的完整闭环。

最关键的代码边界是：

1. 竞争函数 `adapter/competition.py:99-145` 明确写的是每个窗口最多复制一个当前专家；`_select()` 每次只选一个合法动作（148-161）。
2. 异步管理器 `adapter/async_hotspots.py:153-177` 默认 `max_inflight=1`、`max_pending=1`；`on_input()` 只维护一个活动窗口（200-220），`_arbitrate()` 每轮只提交一个候选（300-369）。
3. 预测桥 `probeep_runtime/qwen_learned_bridge.py:1,17-21,40-65` 严格绑定 `Qwen/Qwen3-30B-A3B`、47层、hidden=2048、E=128、K=8，并校验47份预测器权重；不能把它直接当成 Qwen4 已适配。
4. SGLang 插件 `probeep_runtime/sglang_plugin.py:1-5,261-288` 保留官方 DeepEP 负责 dispatch、slot、combine、stream/event；ProbeEP 当前主要挂在 FFN/identity/placement 侧。
5. 审计脚本能证明逐层预测、跨 rank 一致性、真实 FFN 消费和误差，但 `scripts/audit_qwen_layers.py:149` 明确写着 `No speculative copies or timing claim`，所以审计通过不等于性能收益成立。

因此，当前最稳妥的判断是：**实现存在，但“逐层多候选异步 ProbeEP”尚未实现完整；Qwen3 的真实历史 GPU 记录显示开启后回退，Qwen4 历史记录只能证明计划/字段和启动配置，不能证明正式 ProbeEP 收益。**

## 1. 代码功能边界

源码快照：

`/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/sources/probeep-r277ab-qwen-20261204`

| 功能 | 代码位置 | 源码中实际做了什么 | 当前边界 |
|---|---|---|---|
| 预测器 | `probeep_runtime/qwen_learned_bridge.py:1-21,40-99`；`adapter/ep2_predict.py` | 从相邻层残差推断下一层 Top-8，使用专用 worker/stream | 是 Qwen3-30B-A3B 几何和权重契约；不是 Qwen4 通用预测器 |
| 异步预搬 | `adapter/async_hotspots.py:136-177,200-249` | 独立预测线程和发送线程，预测不阻塞 forward，记录 prediction start/result/late | 默认只有一个 in-flight、一个 pending、一个活动窗口；预测落后会 skip |
| 真实热点输入 | `adapter/async_hotspots.py:256-289` | Gate、真实 hotspots、dispatch 分阶段进入 | 当前热点到达后只是进入单窗口竞争，不是全层候选池 |
| 竞争函数 | `adapter/competition.py:99-176` | 对当前窗口建立 HOME/一个 candidate 分支，并按 adap/craft/slim/fused 选一个 | 不是多候选、跨层、持续重算的竞争状态机 |
| 发送仲裁 | `adapter/async_hotspots.py:300-369` | 从 native/predicted 菜单选一个，调用非阻塞 `try_submit` | `max_inflight=1` 直接限制并发搬运；没有完整的“在途继续、剩余候选竞争”容量模型 |
| 实际完成 | `adapter/async_hotspots.py:371-407` | 只有真实 device completion 才进入 ready，retire 后释放 | ready、selected、consumed 分开，但需运行时证据证明服务确实走到这些阶段 |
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

同一报告指出：预测质量接近 83.35%，但预测副本只有 403 张最终被消费；另有 432 张虽对应真实目标却被 resident/home 胜出。这个结果能定位竞争/执行耦合问题，不能单独把 403/853 换算成收益百分比。

证据说明：

- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/19-qwen-effective-data-report-20261209.md`
- `.../validated-results-20261209/experiment-index.csv`
- `.../validated-results-20261209/evidence-manifest.json`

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

- `s21n0v2/q4f6n-data`：515条 client 记录，TTFT 平均16791.25 ms，P50 9621.68 ms；8 rank q4clock 384条，FFN 15360条。
- `s22rnv16/q4f6r-data`：114条 client 记录，TTFT 平均15589.50 ms，P50 11339.68 ms；q4clock 96条，FFN 3840条；`steps.jsonl` 61步，其中59步有 plan、9次 issued、49次 consumed，出现 `pred` 字段。

这两组请求数、样本范围和运行配置不同，因此不能计算正式收益百分比。它们只能证明：Qwen4 历史目录中存在计划、预测字段、逐 rank/FFN 日志和 EPLB 启动配置。

Qwen4 历史启动日志还显示过：

- EP=8、DeepEP、`enable_eplb=True`、`eplb_algorithm=deepseek_temporal`；
- 部分启动失败或配置不完整；
- 有日志明确提示缺少 `E=35,N=512` 的 Triton MoE 配置，可能影响性能。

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
- PR：`https://github.com/yingzhou-bjtu/MT-DeepEP/pull/1`

该目录是源码/文档快照，不是运行数据归档；模型、权重、凭据、容器层和运行日志没有提交到分支。

### 3.2 22 镜像

历史实时核验记录：

`/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/evidence/image-transfer-live-20261224.md`

固定镜像 ID 为 `sha256:c7a6ba7357fcfa12b30a3e7b78d17d739d30d3115591bff2d10276e99b208732`，22上存在，Docker报告大小约39.78GB，55层；当时只读核验，没有停止或重启容器。

### 3.3 当前会话连接边界

本轮（2026-12-28 17:03，使用 `sijiqing --status 79/83/22` 只读核验）返回：22 为 `shell-detected`，79/83 控制会话为 `starting` 且未选择目标。因此本报告不把历史22核验冒充为本轮新鲜远端读取；当前报告依赖本地已同步证据。恢复远端读取后只做只读核对，不重复启动实验。

## 4. 目前哪些结论可以直接使用

### 可以直接使用

1. 当前源码存在异步预测、预搬、竞争、实际完成回调、物理副本缓存和逐层审计工具。
2. 当前竞争实现是单窗口、单动作，不是多候选持续竞争。
3. 默认异步管理器是单 in-flight、单 pending；预测会被 backpressure 或 forward overtaking 跳过。
4. Qwen3 预测桥明确绑定 Qwen3 几何，不能把它直接宣称为 Qwen4 适配。
5. 官方 DeepEP 仍掌握 dispatch/slot/combine，ProbeEP 主要是 placement/FFN/迁移管理侧。
6. Qwen3 历史 GPU 组出现 TTFT 回退并且输出等价未通过。
7. Qwen4 历史记录不能形成正式收益百分比，因为组间负载和样本不匹配，且部分服务启动失败。

### 只能作为诊断或待验证

1. 预测 Top-8 准确率约83.35%：可作为历史预测质量诊断，不能当收益。
2. 预测票据 853、消费403：可作为竞争/消费拆账，不能直接当端到端收益。
3. Qwen4 `steps.jsonl` 中 59 个 plan、9 issued、49 consumed：可证明历史日志字段存在，不能证明同配置下性能提升。
4. DeepSeek JSON 的逐层 accuracy：可做逐层预测质量分析，尚未绑定正式性能合同。
5. 22镜像和分支：可证明交接资产存在，不能证明当前服务已启动或本轮远端状态可用。

## 5. 与预期逐层异步 ProbeEP 的差距

预期设计：每层真实输入就绪后立即产生候选；候选尽早、异步、可多路在途搬运；真实热点到达时不阻塞主计算，未完成候选继续，剩余候选按实时容量/收益竞争；真实 dispatch/FFN/combine 使用已就绪物理副本；每层有完整 trace 和可审计收益。

当前实现的差距：

- 预测器仍是相邻层/固定 Qwen3 几何，不是可验证的 Qwen4 全层预测契约；
- 单窗口和单 in-flight 使“逐层并行”退化为串行受限流水；
- 竞争函数每个窗口最多一个当前专家，无法表达多候选/多目标/剩余竞争；
- lag-1 planner 复用上一轮 placement，不等于当前层真实热点驱动的连续优化；
- official DeepEP 仍控制通信和 dispatch，ProbeEP 的收益必须在官方数据面实际消费时才成立；
- 审计脚本能看逐层质量和消费，但当前证据没有把源码开关、rank ACK、真实 transfer、FFN consumption 和 TTFT 组成同一条可归因链。

## 6. 最小后续验收，不先重跑大矩阵

1. **代码使能验收**：固定当前源码/镜像，逐 rank 收集 arm ACK、预测 start/result、prefetch submitted/ready、competition winner、actual FFN rows、dispatch/combine，并确认每个事件的 batch/layer/rank 一致。
2. **逐层闭环验收**：先不追端到端收益，只要求每层都有 input→prediction→submit→ready→actual route→FFN consume 的完整链条；对第1–47层分别统计命中、迟到、落选、浪费和未提交。
3. **竞争边界验收**：离线重放同一批真实路由，分别比较当前单动作规则、oracle真实热点规则和多候选预算规则；输出候选截断数、可消费字节、暴露通信时间和理论可隐藏时间，不把估计量当实测。
4. **最小 A/B**：只有逐层闭环和输出等价通过后，才在同一初始布局、同一负载下交替跑 OFF/ON；单独统计层内收益、MoE阶段收益和 TTFT，不把三者合并。
5. **Qwen4 适配门**：先补模型几何、预测器权重、实际 residual/router 输入和官方 DeepEP 数据面契约；在代码未通过此门前，不再把 Qwen3 结果外推到 Qwen4。

## 7. 数据证据登记：路径、身份、真实性与可用边界

下面登记的是本报告实际使用的原件或本地同步副本。`真实性`表示文件是否能由原始记录、哈希或只读同步关系复核；它不表示该数据已经满足同负载 A/B 性能合同。

| 数据/证据 | 绝对路径 | 主机/容器/代码身份 | 类型与真实性 | 可以支持 | 不能支持 |
|---|---|---|---|---|---|
| Qwen3 结果汇总 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/results.json` | 83，worker35083；同一历史 campaign 的 SGLang 原件；精确镜像摘要未随该文件保存 | 本地同步 JSON，和证据清单同目录，真实性可复核 | Qwen3 36 请求的 OFF/ON TTFT、等价性、预测票据拆账 | 不能补出镜像 digest、源码 commit，不能外推 Qwen4 |
| Qwen3 实验分类 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/validated-results-20261209/experiment-index.csv` | 同上；合同、样本数和有效性标签写在原件 | 本地分类索引 | 哪些是基线、回退、诊断或不可比实验 | 不能替代原始服务日志 |
| Qwen3 32 并发服务结果 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16/service-result.json` | 83/worker35083（由上级 `bench-status-6d29a02fe9ee416e.json` 的 host/target 字段确认）；代码目录 `/src/qwen-live29-83-predicted-competition-16`；SGLang runtime version `0.0.0.dev12902+ge24de6d29.d20260717`；Python `/root/.virtualenvs/sglang-default/bin/python`；容器/镜像 digest 未记录 | 32 请求服务原件，`success=true`，并由 bench-status 关联到同一作业 | 这轮的 TTFT/TPOT/E2E、请求合同和完成数 | 不能作为当前 Qwen4 或正式 ProbeEP gain；该轮输出等价性历史上未通过 |
| Qwen3 启动合同 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/qwen-live29-83-predicted-competition-16/server-launch.json`、`server-info.json`、`model-info.json` | 83/worker35083；Qwen3MoeForCausalLM；TP2/EP2、DeepEP、BF16；runtime version 同上；`enable_eplb=false`；`current_arm=learned_live_load`、`competition_policy=craft` | 启动参数和服务状态原件 | 该轮真实使能的模型/并行/后端/开关 | 不能证明所有 ProbeEP 子开关都开启，也不能补齐镜像 digest |
| Qwen3 运行时事件 | `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/attempt-16/bench-status-deb1e43e8220bf23.json`及同目录 `bench-archive-part-*.json` | host=worker35083，target=83，服务 session 原件 | 运行时回执；包含 `decision=e122->r0`、`planned_rows=37`、`observed_rows=37`、rank 0/1 记录 | 证明一部分实际 layer decision/FFN rows 事件可见 | 该回执本身不是全层、多候选、跨机完整闭环 |
| Qwen4 回放摘要 | `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/replay-local/q4-summary.json` | `computed_on=worker35079 via read-only NFS paths`；两个回放目录分别有515/114条请求；精确代码 commit、容器 ID、镜像 digest未记录 | 原始归档已核SHA256，本地摘要可重算 | Qwen4历史字段、TTFT分布、q4clock/FFN/steps中plan-issued-consumed-pred存在 | 不能计算匹配 A/B gain，不能证明当前 ProbeEP 已使能 |
| Qwen4 原始归档 | `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/replay-local/s21n0v2-q4f6n-data.tar.gz`、`s22rnv16-q4f6r-data.tar.gz` | NFS原件来自79侧读回；归档SHA256分别为 `5b1516...e7aaf`、`2b04e9...18786` | 原始压缩包，已做大小和哈希核验 | 可重新检查逐rank q4clock、FFN和`s22`的`steps.jsonl` | 不含完整镜像/代码身份，也不是同负载正式实验 |
| Qwen4 启动与失败日志 | `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/qwen4-replay-log-audit-20261224.md`及其列出的 `83/runs123/*` | 79/NFS回放；日志能定位EP8、DeepEP、`enable_eplb=True`、`deepseek_temporal`，但运行合同不完整 | 只读日志审计 | 可用于修复启动合同和识别 `E=35,N=512` Triton配置缺失、scheduler/QSA失败 | 不能直接证明ProbeEP性能或收益 |
| DeepSeek逐层预测 | `/home/elongao/Paper/big/reproduction-worktrees/promoe/reproduction/evidence/promoe-predictor-learned-online01-deepseek-full-20261123/unpacked/promoe-predictor-learned-online01-deepseek/output/results/`（其下 `request-*.json`） | 主机、容器、镜像、代码提交和同负载服务命令未在这组JSON中闭合 | 本地逐请求JSON，字段结构可读 | `source_layer→target_layer` 的 hits/slots/tokens/accuracy | 不能直接与Qwen3/Qwen4拼成性能百分比，也不能证明当前ProbeEP实现 |
| ProbeEP源码快照 | `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/sources/probeep-r277ab-qwen-20261204` | 本地快照名 `r277ab-qwen-20261204`；fork worktree提交 `8e5df58a1805666f5693e6d40aa8340babd167e4`；上游快照 `ca030a...`；79原运行源归档 `user-r58-source-20261204T112222Z` | 源码/文档快照，不含模型、凭据、容器层、运行日志 | 代码是否存在、函数边界、环境变量门控 | 不能代替某一轮服务已加载该源码的运行证据 |
| 22镜像交接 | `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224/evidence/image-transfer-live-20261224.md` | 22/worker31022；镜像ID `sha256:c7a6...8732`，约39.78GB，55层 | 22只读Docker核验记录 | 镜像存在且当时未停止容器 | 不能证明当前会话仍在运行，也不能证明该镜像含Qwen4 ProbeEP闭环 |
| 本轮会话只读状态 | `/home/elongao/.codex/reviews/probeep-full-audit-20261228/current-session-readonly-status-20261228.json` | 本机控制会话：79/83为`starting`且未选定目标；22为`shell-detected`，身份回执分别在`/run/user/1000/sijiqing-connect*/` | 本机状态文件与控制套接字核验 | 证明本轮没有执行新实验，且没有可直接读取的79/83新鲜远端目标 | 不证明服务进程、容器镜像或代码已在远端当前会话加载 |

**读表规则**：只有同时具备“原始运行合同+主机身份+实际事件+同负载对照”的记录，才可进入正式性能结论。仅有字段、计划、回放或源码的记录进入诊断/待验证区。

## 8. 功能使能矩阵：源码、配置与运行证据分开看

| 功能 | 源码是否存在 | 主要使能门 | 本地运行证据 | 当前判定 |
|---|---|---|---|---|
| 逐层预测 | `qwen_learned_bridge.py:1,17,40-99`、`adapter/predicted_batch.py:293-459` | `case["mode"]="paired"`、`case["predict"]=true`、预测器权重/几何校验；SGLang插件还需`PROBEEP_SGLANG_ENABLE=1` | Qwen3有`prediction_matrix`、853票据和checkpoint；Qwen4历史仅见`pred`字段 | Qwen3部分使能已证实；Qwen4适配未证实 |
| 异步预搬 | `adapter/async_hotspots.py:136-177,223-249,300-384` | `try_submit`、`max_inflight/max_pending`、预测线程和发送线程；参数默认1/1 | Qwen3有853 tickets、835 ready target、403 consumed；Qwen4有9 issued/49 consumed字段但合同不匹配 | 机制和部分事件已证实；全层多路预搬未证实 |
| 竞争函数 | `adapter/competition.py:99-176`、`async_hotspots.py:300-369` | `policy`（如`craft`）和候选合法性/容量判断 | Qwen3启动合同写`competition_policy=craft`，事件有`decision=e122->r0`且`candidates=1` | 当前规则已命中，但明确是单动作原型 |
| 物理槽位与改派 | `replica_cache.py:35-215`、`expert_migration.py:646-812` | placement commit/freeze、`PROBEEP_CROSS_SERVER_*`系列开关 | Qwen3事件有`slot=64,destination=0,planned_rows=37`；没有跨主机正式GPU合同 | 单机/单层物理改派可见；跨机闭环未验收 |
| 真实Router复核 | `sglang_plugin.py:1-5,186-205,261-339` | 官方DeepEP数据面；可选`PROBEEP_SGLANG_INSTALL_IDENTITY_HOOK=1`、`PROBEEP_SGLANG_FP8_PACKED_W13=1` | Qwen3有实际FFN rows和DeepEP服务；Qwen4有q4clock/FFN，但没有ProbeEP归因链 | 数据面归属清楚；ProbeEP收益归因未闭合 |
| 消费前等待/一致性 | `predicted_batch.py:241-290`（consumer fence、实际rows）及`async_hotspots.py:371-407`（on_ready/retire） | `predict`路径和实际completion事件 | Qwen3事件能看到planned/observed rows；全层每rank fence汇总尚未形成 | 代码存在，运行时仅部分证明 |
| 逐层追踪 | `sglang_deferred_trace.py:16-107`、`scripts/audit_qwen_layers.py:13-149`、`audit_qwen_run.py` | `PROBEEP_NORMAL_LAYER_DUMP_DEFERRED=1`及诊断目录；`audit_qwen_layers`固定1–47层 | Qwen3 full47 shadow/CPU replay和trace-on原件存在 | 逐层诊断可用；脚本明确不作 speculative copy/timing claim |

所以“源码有”不等于“本轮开了”：目前能把Qwen3的一部分预测/竞争/消费事件对上，但不能把Qwen4历史字段、22镜像存在或DeepSeek JSON当成当前逐层ProbeEP已经使能的证明。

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

## 10. 要求—证据—结论矩阵

| 审计要求 | 当前证据 | 结论 | 仍缺什么 |
|---|---|---|---|
| 每份数据有绝对路径 | 第7节登记表、`evidence-index-20261228.json` | 已满足本地可复核范围 | 远端未同步的新文件不存在于本轮证据中 |
| 主机身份 | Qwen3运行回执、Qwen4只读会话回执、22镜像交接、当前会话状态 | 历史原件身份已标注；本轮79/83未选目标，22仅shell-detected | 如需当前服务事实，必须恢复目标后只读读取 |
| 容器/镜像身份 | Qwen3启动合同记录runtime但没有digest；22有镜像digest和大小；Qwen4日志只记录部分启动配置 | 22镜像身份已闭合；Qwen3/Qwen4部分历史运行合同不闭合 | 缺失原件的镜像digest不能补造 |
| 代码版本 | ProbeEP源码快照`r277ab-qwen-20261204`、fork commit`8e5df58a...`、上游快照`ca030a...` | 源码版本已闭合 | 历史服务是否加载该commit要逐轮启动索引证明，不能由源码快照推断 |
| 真实性 | 原件路径、SHA-256/目录计数和来源身份登记 | 文件真实性可复核 | 真实性不等于性能合同成立 |
| 预测/预搬/竞争/槽位/消费前等待/逐层追踪源码 | 第1、8节代码行锚点 | 机制存在，边界已定位 | Qwen4全层运行闭环未证实 |
| 配置是否使能 | 第8节使能门和运行事件矩阵 | Qwen3部分链路已证实；Qwen4只有不匹配历史字段 | 需要同一作业的rank ACK、transfer、route、FFN consume闭环 |
| 运行时性能结论 | Qwen3正式历史A/B；Qwen4回放和日志 | Qwen3回退可用；Qwen4不能形成正式gain | 需同负载、同镜像、同代码、输出等价的A/B |
| 与预期逐层异步设计的差距 | 第5节 | 单窗口/单inflight/单动作/lag-1复用是主要差距 | 多候选逐层闭环尚未实现 |
| 最小后续验收实验 | 第6节五步验收 | 已定义最小验证链，不要求先跑大矩阵 | 等用户确认后执行 |

## 11. 本轮完成性复核

2026-12-28 17:06 对报告引用的本地证据做了独立复核：

- `evidence-index-20261228.json` 中 8 个源码文件的 48 个行锚点逐行重读，期望文本与当前源码全部匹配，失败数为0；
- 索引登记的24份证据条目全部存在，已登记文件的 SHA-256 无漂移；
- `results.json` 重新计算得到 Qwen3 全47层历史实验 TTFT P50 回退 `+21.514%`、P95 回退 `+23.010%`，与报告一致；历史 C32 单层记录为 P50 `+7.583%`、P95 `+4.342%`，仅作为同一历史文件中的诊断记录；
- 阅读页 `http://127.0.0.1:18821/` 返回 HTTP 200，内容已包含当前会话时间和 provenance 边界说明。

这些复核只证明报告引用和计算的一致性，不把历史字段升级为新鲜运行证据，也不把诊断记录升级为正式收益结论。

## 当前状态

- 代码功能边界审计：已完成，已补充数据证据登记表与功能使能矩阵。
- 本地79/83/22历史证据盘点：已完成，已标注绝对路径、身份、真实性与可用边界。
- 当前会话远端新鲜读取：79、83连接尚未选定目标；22仅为 shell-detected，因此本轮不伪造新鲜远端结论，沿用已同步的原始证据。
- 正式腾讯文档：暂不更新，等待用户先审阅本报告。
- 本 goal：继续保持 active；下一步是用户审阅报告，确认后再决定是否把确认版写入腾讯文档。
