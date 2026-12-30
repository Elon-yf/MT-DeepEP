# MUSA-90035 / PR 内部结构索引

> 这是 PR 维护者查目录用的索引，不是交给接手 Agent 的提示词。需要把任务交给 Agent 时，只交 [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)；该文件已经包含 clone、数据恢复、当前进度和上界分析的完整接手路径。

## PR 根目录

```text
contrib/probeep-sijiqing-20261224/
├── README.md                         # 快照总说明
├── GOAL_HANDOFF_PROMPT.md            # 唯一 Agent 接手文档
├── GOAL_INHERITANCE_README.md        # 本文件：内部目录索引
├── PORTABLE_DATA_INDEX.md            # 已上传内容的 clone 相对路径索引
├── PORTABLE_PATH_MAP.md              # 历史绝对路径到 clone 路径的映射
├── UPPER_BOUND_REFERENCE_MAP.md      # 16份参考论文的用途和不可外推边界
├── manifest.json / manifest.tsv      # PR 文件清单和 SHA256
├── sources/
│   ├── probeep-r277ab-qwen-20261204/ # ProbeEP 源码快照
│   └── MT-DeepEP-upstream/           # MT-DeepEP 上游源码基线
├── evidence/                         # 镜像和主机核验回执
└── goal-inheritance/
    ├── MUSA-90035/                   # Goal、离线分析、上界推导和参考 PDF
    ├── full-audit-20261228/          # 全量审计材料
    ├── design/                       # ProbeEP 设计报告
    └── raw-replay-archive/           # Qwen4 原始回放 GitHub 分片
```

## Goal 数据入口

- 原始 Goal：`goal-inheritance/MUSA-90035/ProbeEP-Goal提示词.md`
- 当前上界推导：`goal-inheritance/MUSA-90035/assessment/derivation.md`
- 上界定义：`goal-inheritance/MUSA-90035/stage-boundaries-proposal.md`
- 可达性结果：`goal-inheritance/MUSA-90035/reach.md`
- 阶段工作表：`goal-inheritance/MUSA-90035/verified-20261230/核心表.md`
- 详细设计：`goal-inheritance/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md`
- 参考论文：`goal-inheritance/MUSA-90035/papers/`
- 原始回放分片：`goal-inheritance/raw-replay-archive/`

## 数据和运行边界

PR 已包含源码快照、DIY 离线分析、参考论文 PDF 和 Qwen4 原始回放分片。模型文件、容器层、凭据和预测器权重明确排除，不属于待补数据。四季青22目标目录 `/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/` 仍未完成验收，不能作为有效数据入口。

具体数据大小、SHA256、重组命令和外部依赖记录，统一看 [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md) 与 [`PORTABLE_DATA_INDEX.md`](PORTABLE_DATA_INDEX.md)。
