# 历史路径到 clone 路径的映射

Goal 和审计材料里保留了一些生成时的绝对路径，用来记录原始证据来源。用户重新 clone PR 后不要直接访问这些绝对路径，按下面规则把前缀替换为当前仓库变量。

先定义：

```bash
repo_root=$(git rev-parse --show-toplevel)
pkg_root="$repo_root/contrib/probeep-sijiqing-20261224"
goal_root="$pkg_root/goal-inheritance"
```

## 已上传内容的替换

| 历史绝对前缀 | clone 后替换为 |
|---|---|
| `/home/elongao/param_test/vllm-workspace/generated/MUSA-90035` | `$goal_root/MUSA-90035` |
| `/home/elongao/.codex/reviews/probeep-full-audit-20261228` | `$goal_root/full-audit-20261228` |
| `/home/elongao/Paper/big/doc/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md` | `$goal_root/design/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md` |
| `/home/elongao/Paper/big/reproduction-worktrees/probeep-r277ab-qwen-20261204` | `$pkg_root/sources/probeep-r277ab-qwen-20261224` |
| `/home/elongao/param_test/MT-DeepEP-fork-sync-20261224-a/contrib/probeep-sijiqing-20261224` | `$pkg_root` |

例如，历史记录中的：

```text
/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/verified-20261230/核心表.md
```

在 clone 后应读取：

```text
$goal_root/MUSA-90035/verified-20261230/核心表.md
```

## 明确排除的外部运行依赖

Qwen4 原始回放已经有 clone 内归档入口；旧服务器运行目录、模型层和容器层仍是外部依赖。遇到这些前缀时，保留来源记录，不要把外部依赖改写成一个看似存在的仓库文件：

- `/home/elongao/.codex/reviews/prefill-live-20261201/.../qwen4-replay-20261218/...`
- `/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/...`
- `/home/mccuseradmin/...`
- `/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/`（四季青22目标，当前尚未验收）

原始回放可直接使用 `goal-inheritance/raw-replay-archive/README.md` 恢复；模型、容器层、凭据和预测器权重有意不进入 PR，不应被接手 Agent当作待补数据。四季青22原始回放只有在目标目录完成大小、SHA256、README回读三项验收后，才可以更新为22上的可用入口。

## 不修改原始来源记录

映射表用于阅读和复现定位，不覆盖 `goal-inheritance/` 中的原始报告、CSV、JSON 或脚本。这样既保留来源记录，也避免把本机路径误当成下一位 Agent 的可用路径。
