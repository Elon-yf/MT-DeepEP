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
| `goal-inheritance/MUSA-90035/` | Goal、核对、verified-20261230、assessment、offline-review、阶段表、推导、论文材料 | DIY 离线分析主包 |
| `goal-inheritance/full-audit-20261228/` | 全量审计索引、运行索引、复核矩阵 | 审计辅助包 |
| `goal-inheritance/design/` | ProbeEP 设计报告 | 设计和论文方法依据 |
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
```

## 没有随 PR 上传的内容

以下内容没有 clone 内路径，不能在 PR 中假装存在：

- Qwen4 原始回放树，约 2.2 GB，包含运行日志和原始请求/响应；
- 本地继承压缩包；
- 模型文件、容器层、凭据和预测器权重。

原始回放计划放在四季青22共享目录：

```text
/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/
```

但这个目录尚未完成大小、SHA256 和 README 回读验收。远端三项证据齐全前，状态必须写“未完成”。

## Clone 后自检

```bash
git status --short --branch
git rev-parse --show-toplevel
du -sh "$goal_root"
git ls-files "$pkg_root" | wc -l
```

`manifest.json` 和 `manifest.tsv` 是当前 Git 快照清单；它们不代表未上传的2.2GB原始回放。
