# MUSA-90035 / PR clone 后结构恢复与数据继承提示词

> **用途**：这是一份给接手 Agent 的提示词。它只负责说明 Agent 已经 clone 这个 PR 之后，如何认识仓库结构、找到数据、恢复 Qwen4 原始回放，以及区分仓库内文件和外部运行依赖。它不替代 Goal 分析任务；分析任务请继续读取 [`GOAL_HANDOFF_PROMPT.md`](GOAL_HANDOFF_PROMPT.md)。

把下面整段交给已经 clone 本 PR 的接手 Agent：

```text
你已经把 GitHub PR 的分支 clone 到本机。不要按创建者的本地绝对路径找文件；先从当前 clone 根建立相对路径变量，再按本提示词恢复整个交接包。

【0. 先确认你接手的是哪个 PR 快照】
repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"

cd "$repo_root"
git status --short --branch
git log --oneline --decorate -12

test -d "$pkg_root"
test -f "$pkg_root/PORTABLE_DATA_INDEX.md"
test -f "$pkg_root/manifest.json"

当前分支应为 probeep/sijiqing-sync-20261224。不要 cherry-pick 某个旧 commit 代替完整快照；先以当前 clone 的 HEAD 和 manifest 为准。

【1. 先读这两份 Agent 提示词】
第一份（你现在正在执行）：
  "$pkg_root/GOAL_INHERITANCE_README.md"
  作用：恢复 PR 结构、文件用途、数据位置、外部依赖和迁移状态。

第二份（完成结构恢复后执行）：
  "$pkg_root/GOAL_HANDOFF_PROMPT.md"
  作用：继续 MUSA-90035 / ProbeEP Goal 的分析、上界对齐和后续处理。

不要把这两份文档和历史报告混为一份：前者是 PR 结构交接，后者是 Goal 工作交接。

【2. PR 目录结构】
$pkg_root/
├── README.md                         # 快照总说明和两份 Agent 提示词入口
├── GOAL_INHERITANCE_README.md        # 本提示词：clone 后结构/数据继承
├── GOAL_HANDOFF_PROMPT.md            # Goal 分析执行提示词
├── PORTABLE_DATA_INDEX.md            # 所有已上传内容的 clone 相对路径索引
├── PORTABLE_PATH_MAP.md              # 历史绝对路径到 clone 路径的替换规则
├── UPPER_BOUND_REFERENCE_MAP.md      # 16 份参考论文的用途和不可外推边界；仅是论文索引
├── manifest.json / manifest.tsv      # 当前 PR 文件清单和 SHA256
├── sources/
│   ├── probeep-r277ab-qwen-20261204/ # ProbeEP 运行源码快照
│   └── MT-DeepEP-upstream/           # MT-DeepEP 上游基线源码
├── evidence/                         # 镜像、22 核验和迁移事实的轻量回执
└── goal-inheritance/
    ├── MUSA-90035/                   # Goal、离线分析、stage/reach 结果、参考 PDF
    ├── full-audit-20261228/          # 全量审计索引和复核材料
    ├── design/                       # ProbeEP 设计报告
    └── raw-replay-archive/           # Qwen4 原始回放压缩归档的 GitHub 分片

【3. 结构恢复后的阅读顺序】
按下面顺序读取，不要先从某个 CSV 或旧报告猜结论：
1. "$pkg_root/README.md"
2. "$pkg_root/PORTABLE_DATA_INDEX.md"
3. "$pkg_root/PORTABLE_PATH_MAP.md"
4. "$goal_root/MUSA-90035/README.md"
5. "$goal_root/MUSA-90035/verified-20261230/README.md"
6. "$goal_root/MUSA-90035/assessment/README.md"
7. "$pkg_root/GOAL_HANDOFF_PROMPT.md"

历史报告里出现的 /home/elongao/... 路径只是来源记录。当前读取应使用本 clone 的相对路径；如果某个脚本仍写死历史绝对路径，先把它标为“历史路径”，不要声称 fresh clone 可以直接运行。

【4. Qwen4 原始回放数据】
GitHub 已上传完整压缩归档的 4 个分片，不是只有说明文件。先读：
  "$goal_root/raw-replay-archive/README.md"

从 clone 根执行：
archive_dir="$goal_root/raw-replay-archive"
archive="$repo_root/goal-inheritance-20261230-v2.tar.zst"
cat "$archive_dir"/goal-inheritance-20261230-v2.tar.zst.part-* > "$archive"
test "$(stat -c %s "$archive")" = 330401573
test "$(sha256sum "$archive" | awk '{print $1}')" = 381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
tar --zstd -xf "$archive" -C "$repo_root"

解包后的原始回放入口是：
  "$repo_root/goal-inheritance-20261230/sources/04-qwen4-replay/"

核验口径：完整解包根目录 2,285,339,345 bytes / 17,421 files；其中 Qwen4 原始回放子树 2,196,699,819 bytes / 16,152 files。归档完整后才可以使用其中的原始证据。不要把 GitHub 分片直接当成已解包目录，也不要把 22 上的空 partial 当成副本。

【5. PR 已上传什么】
已上传并可从 clone 内读取：
- ProbeEP 运行源码快照和 MT-DeepEP 上游基线；
- MUSA-90035 Goal、verified、assessment、offline-review、stage/reach 和设计材料；
- 16 份“上界分析参考论文原文” PDF；
- DIY 离线分析表、脚本、复核结果和 manifest；
- Qwen4 原始回放的完整压缩归档分片。

【6. 明确排除的外部运行依赖】
下列内容不在 PR 中，属于重新启动完整实机环境时可能需要的外部运行条件，不是“等待补传的数据”：
- Qwen4-35B-A3B 模型文件：
  /data/10.121.37.13/yf-moe/lab/models/Qwen4-35B-A3B-c93e56b8
  运行时模型视图：
  /data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view
- 容器镜像及容器层；
- SSH/GitHub/主机凭据；
- 预测器权重；
- 四季青22上的运行环境和目录。

这些路径是历史运行环境记录，不是 clone 后可访问的仓库路径。没有授权和现场证据时，不要把它们改写成仓库文件，也不要把模型文件提交到 GitHub。

【7. 四季青22迁移状态】
目标主机：worker31022 / 10.121.31.22
计划目录：/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/
当前状态：未完成验收。目标目录只有两个 0 字节 .partial 残留，没有完整归档大小、SHA256 和 README 回读三项证据。

因此当前可用的完整副本是 GitHub 分片；22 只能写成“未完成”，不能写成数据入口。容器内 /ipfs 也不能在没有挂载证据时当作 22 宿主机目录。

【8. 这份结构交接的输出】
读完后先给出四项核对：
1. 当前 clone 根、pkg_root、goal_root 的实际路径；
2. 已上传数据和 Qwen4 原始回放入口；
3. 明确排除的外部运行依赖；
4. 四季青22迁移的真实状态。

确认结构无误后，再执行 GOAL_HANDOFF_PROMPT.md。不要在本步骤擅自启动 GPU、修改运行代码、重做实验或提交新的 Git commit。
```

## PR 结构摘要

- `sources/` 是源码快照，不是模型或运行容器。
- `goal-inheritance/MUSA-90035/` 是 Goal 分析材料；当前上界结论的权威入口由 `GOAL_HANDOFF_PROMPT.md` 指向 `assessment/derivation.md`、`stage-boundaries-proposal.md` 和 `reach.md`，旧的 `UPPER_BOUND_REFERENCE_MAP.md` 只保留为参考论文索引。
- `goal-inheritance/raw-replay-archive/` 是约2.2GB Qwen4原始回放的4个GitHub分片；按目录README重组后才能得到完整回放树。
- 模型、容器层、凭据和预测器权重是明确排除的外部运行依赖，不属于待补数据。
