# 镜像交接证据

## 固定镜像

- Image ID：`sha256:c7a6ba7357fcfa12b30a3e7b78d17d739d30d3115591bff2d10276e99b208732`
- 归档大小：`39958540288` bytes
- 归档 SHA256：`f66dc7c5175e0f39ba0354b23fc10d3ebd97b4bb010e42afa469d687948c40f1`
- layers：55

## 历史交接结果

本机证据文件记录了79导出、22接收、SHA256校验以及22加载完成：

- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/cross-host-2p1d-preflight-20261208/pd-image-archive-reverify-status-0923640a25c03d36.json`
- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/cross-host-2p1d-preflight-20261208/pd-verified-local-image-status-7be80ebb3d4a368e.json`
- `/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/16-qwen-cross-host-2p1d.md`

其中最终历史状态为 `installed_on_22`，加载回执中的 Image ID 和归档 SHA256 与上面一致。

## 本轮状态

本轮通过四季青受控连接尝试读取22并重新核验，连接在严格 host-key 校验阶段失败，没有生成已验证的22 shell 会话。因此不能把历史 `installed_on_22` 当成本轮实时核验，也没有绕过主机密钥校验。待22的host key由四季青管理员按正式入口补入并重新核验后，才可继续做本轮实时 `docker image inspect`。
