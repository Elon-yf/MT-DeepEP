# R277AB｜Qwen预测器适配实验副本

用户指定的原始运行源码在79的 `/tmp/r277ab-on-2-lzyzl-2/work/r58-ep8/runtime/probeep_runtime/`。79有精确目录，83和22核对过同一路径均不存在。79的候选包中86个Python文件都和当时实际运行目录一致；同级开发包的`musa_experts.py`、`native_admission.py`和`sglang_prefill.py`有不同。

[本地只读原始归档](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/user-r58-source-20261204T112222Z/probeep-runtime-f4c7fa10da18ef7d.tar.gz) · [原始文件清单与哈希](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/user-r58-source-20261204T112222Z/r277ab-source-local.json) · [本地冻结记录](/home/elongao/.codex/checkpoints/probeep-r277ab-qwen-20261204/CURRENT.json) · [任务总览与三份采集报告](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/README.md)

这里是独立可写的物理镜像，没有Git分支或HEAD。比较基线是79的原始R277AB运行档，以及上一轮已经归档的Qwen EP2适配。改动未提交、未推送。83的CPU编译与GPU服务分别使用任务专用容器；GPU服务只读挂载源码、原模型、已训练的预测器和已校验planner。

**短请求已跑通。** Qwen3‑30B‑A3B BF16的旧请求00取前256个输入Token，真实服务输出4个Token。在第0→1层的2,048个Top‑8槽位中，预测命中367个（17.92%）；预测出的1个搬运候选被真实路由激活。专家122提前从rank 1搬到rank 0的槽64（9 MiB），在目标rank首次看到真实Top‑8时已经完成。该候选赢过HOME，实际FFN消费24条路由。预测提案在源层Attention开始之前生成，到目标真实Top‑8首次被主机看到间隔88–93 ms；这是主机观察间隔。单请求诊断TTFT为4.397秒，完整C32另测。

[短测审计](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-smoke-on-02-audit.json) · [完整服务日志](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-smoke-on-02-files/gpu-out/qwen-smoke-on-02/server.log) · [原请求前缀结果](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/private83-gpu/qwen-smoke-on-02-files/gpu-out/qwen-smoke-on-02/workload/result.json)

1. [SGLang入口](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/probeep_runtime/sglang_prefill.py)：FP8保留现有门控、计数交接和批放置；BF16接收自己的预测批键。BF16的消费流等待Top‑8转换完成。
2. [BF16搬运与执行](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/probeep_runtime/musa_prefill.py)：使用现有Qwen副本槽、放置代次和权重版本，启用后才接收预测。
3. [预测器接入](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/probeep_runtime/qwen_learned_bridge.py)、[批归属](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/probeep_runtime/qwen_bf16_scope.py)与[搬运交接](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/probeep_runtime/predictor_replica.py)：沿用旧权重、两rank实际token归属和此前预测搬运协议。
4. [热点价格](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/probeep_runtime/hot_gate_endogenous.py)：默认按当前批，复用跨度来自运行时已发生的复用。本次还未在Qwen BF16上测出该分支的有效收益。
5. [BF16服务入口](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/adapter/bf16_worker.py)与[真实批次接入](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/adapter/predicted_batch.py)：校验实际SGLang代码、已编译EP2几何和批内Token归属。预测关、开共用原CRAFT规则。加载BF16不再要求旧镜像缺少的FP8 IPC模块。
6. [诊断字段](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/adapter/batch_evidence.py)、[两rank审计](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/scripts/audit_qwen_run.py)与[旧负载重放](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/adapter/workload.py)：短诊断在前向之后取回逻辑Top‑8。正式计时仅打印已生成的批级竞争结果，复核全部32份原请求，不新增设备同步或通信来采细节。

每小时检查一次源码变化；关键改动后也手工冻结。若变化，保存独立只读压缩包和文件清单，并实际解包核对。恢复时用[恢复脚本](/home/elongao/.codex/checkpoints/probeep-r277ab-qwen-20261204/freeze_workspace.py)的`restore <冻结目录名> <新的绝对路径>`，不会覆盖在用目录。

原C32的预测开关组均完成32/32，两组原请求、配置、完整日志和响应已同步并校验。[C32配对结果](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/04-qwen-c32-baseline.md) · [对照脚本](/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204/scripts/compare_qwen_c32.py)。开预测的TTFT P50/P95增加44.36/46.86秒，32条生成Token序列均有差异；先验证首次分叉。BF16基线使用原CRAFT规则，尚未启用R277AB的FP8长短热点门槛。
