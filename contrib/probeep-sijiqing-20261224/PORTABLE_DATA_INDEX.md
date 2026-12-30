# Clone 后数据索引

本文件回答一个问题：用户重新 clone `probeep/sijiqing-sync-20261224` 后，数据从哪里读。所有已上传内容都用仓库相对路径表示。

历史报告里的旧绝对路径如何转换，见 [`PORTABLE_PATH_MAP.md`](PORTABLE_PATH_MAP.md)。

## 入口变量

```bash
repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"
```

## 已上传内容

| 目录 | 内容 | 说明 |
|---|---|---|
| `goal-inheritance/MUSA-90035/` | Goal、核对、verified-20261230、assessment、offline-review、阶段表、推导和16份上界分析参考 PDF | DIY 离线分析主包 |
| `goal-inheritance/full-audit-20261228/` | 全量审计索引、运行索引、复核矩阵 | 审计辅助包 |
| `goal-inheritance/design/` | ProbeEP 设计报告 | 设计和论文方法依据 |
| `goal-inheritance/raw-replay-archive/` | Qwen4 原始回放完整压缩归档（4个 GitHub 分片） | clone 后重组并解包；完整根目录为2,285,339,345字节/17,421文件，Qwen4原始回放子树为2,196,699,819字节/16,152文件 |
| `sources/probeep-r277ab-qwen-20261204/` | ProbeEP 运行源码快照 | 运行/复现实现 |
| `sources/MT-DeepEP-upstream/` | MT-DeepEP 上游基线 | 源码对照 |
| `evidence/` | 镜像与22核验轻量证据 | 只读回执 |

当前 DIY 数据包约 71 MiB（74.7 MB）。验证文件是否存在：

```bash
test -f "$goal_root/MUSA-90035/ProbeEP-Goal提示词.md"
test -f "$goal_root/MUSA-90035/verified-20261230/核心表.md"
test -f "$goal_root/full-audit-20261228/README.md"
test -f "$goal_root/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md"
printf 'portable goal data: ok\n'
```

## 关键文件

```text
$goal_root/MUSA-90035/ProbeEP-Goal提示词.md
$goal_root/MUSA-90035/goal-audit-20261230/Goal核对报告.md
$goal_root/MUSA-90035/verified-20261230/README.md
$goal_root/MUSA-90035/verified-20261230/核心表.md
$goal_root/MUSA-90035/verified-20261230/推导.md
$goal_root/full-audit-20261228/README.md
$goal_root/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md
$pkg_root/sources/probeep-r277ab-qwen-20261204/README.md
$pkg_root/UPPER_BOUND_REFERENCE_MAP.md
```

## 上界分析参考 PDF

以下16份原文已经随 PR 上传，路径统一从 clone 根目录计算：

```text
$goal_root/MUSA-90035/papers/probe.pdf       # PROBE：预测、联合放置、预搬和等待分量
$goal_root/MUSA-90035/papers/albus.pdf       # Albus：双缓冲、分段搬运和重叠窗口
$goal_root/MUSA-90035/papers/sem.pdf         # Sem-MoE：仅 Attention-TP Token 重排
$goal_root/MUSA-90035/papers/tempo.pdf       # TEMPO：来源亲和和副本消费
$goal_root/MUSA-90035/papers/free.pdf        # FreeBalance：按时就绪的链路估时
$goal_root/MUSA-90035/papers/swift.pdf       # SwiftEP：Dispatch/Combine 往返条件
$goal_root/MUSA-90035/papers/libra.pdf       # Libra：逐层预测提前量
$goal_root/MUSA-90035/papers/expertflow.pdf  # ExpertFlow：多层预测/预取提前量
$goal_root/MUSA-90035/papers/promoe.pdf      # ProMoE：真实路由后的队列纠偏
$goal_root/MUSA-90035/papers/adap.pdf        # AdapMoE：命中价值和剩余搬运成本
$goal_root/MUSA-90035/papers/craft.pdf       # CRAFT：有限副本预算分配
$goal_root/MUSA-90035/papers/slim.pdf        # SlimCaching：共同激活的组合收益
$goal_root/MUSA-90035/papers/iser.pdf        # ISER-MoE：并发复制干扰惩罚
$goal_root/MUSA-90035/papers/echo.pdf        # EchoMoE：排队/TTFT 基线分离
$goal_root/MUSA-90035/papers/fast.pdf        # FAST：共享网络收发瓶颈静态上界
$goal_root/MUSA-90035/papers/smoe.pdf        # SMoE：误预测后的队列修正边界
```

详细的原文页码、公式/图表和不可外推边界见 [`UPPER_BOUND_REFERENCE_MAP.md`](UPPER_BOUND_REFERENCE_MAP.md)。`eplb.md` 和 `lplb.md` 是基线说明，不是独立论文。

## 明确排除的外部运行依赖（不是待补数据）

- 模型文件：此前 Qwen4-35B-A3B 的宿主机路径为 `/data/10.121.37.13/yf-moe/lab/models/Qwen4-35B-A3B-c93e56b8`；运行时模型视图为 `/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view`。
- 容器层、凭据和预测器权重也有意排除。

这些路径只用于说明历史运行环境，不是 clone 后入口，也不要求接手 Agent补传。它们是重新启动完整实机环境时可能需要的外部运行条件，不是本 PR 的缺失数据。

Qwen4 原始回放完整压缩归档已经进入 GitHub 分支，分片入口为：

```text
goal-inheritance/raw-replay-archive/
```

按该目录的 README 重组后：

```text
归档大小：330,401,573 bytes
归档 SHA256：381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
解包根目录：goal-inheritance-20261230/
原始回放：goal-inheritance-20261230/sources/04-qwen4-replay/
完整解包根目录：2,285,339,345 bytes / 17,421 files
Qwen4原始回放子树：2,196,699,819 bytes / 16,152 files
```

四季青22仍未完成同步；计划目标目录是：

```text
/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/
```

当前该目录只有两个0字节`.partial`残留，没有完整归档。远端三项证据齐全前，状态必须写“未完成”。

## Clone 后自检

```bash
git status --short --branch
git rev-parse --show-toplevel
du -sh "$goal_root"
git ls-files "$pkg_root" | wc -l
```

`manifest.json` 和 `manifest.tsv` 是当前 Git 快照清单，并包含原始回放归档分片和重组文档。
