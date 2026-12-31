# Qwen4 ProbeEP P0-v2 主机路径计时诊断

## 目的

这版只为下一次真机实验拆分 ProbeEP 控制路径，未改变路由决策语义，也没有把异步 MUSA 拷贝完成时间当作主机耗时。

## 阅读顺序

1. `private-p0-v1/q4f6-code/q4probe.py`：私有 P0-v2 实现和新增字段。
2. `private-p0-v1/timing_p0_test.py`：字段契约测试。
3. `private-p0-v1/p0-timing-diagnostic-verification-20261225.txt`：验证边界。
4. `p1-plan-us-field-audit-20261225.md`：旧 `plan_us`、`decision_us` 和 GPU 日志的口径审计。

## 新增字段

- `counts_us`：Top8 统计、collective 和 D2H 的主机墙钟区间。
- `progress_us` / `ipc_poll_us`：IPC ready 检查及其内部 collective 的主机区间。
- `ipc_submit_us`：异步 MUSA API 提交区间；不代表拷贝完成。
- `consensus_us`：route 请求路径的提案一致性区间。
- `forecast_us`：后台 forecast + choose 区间。
- `broadcast_us`：预测消息广播区间。
- `offer_consensus_us`：提前发送前的一致性检查区间。
- `observe_us`：observe 到 offer 完成的主机区间。
- `decision_us`：route 总主机区间，保留作总账，不能单独解释为竞争函数耗时。

## 验证

`timing_p0_test.py`、`mock_p0_test.py`、`mock_p0_strict_test.py`、`semantic_p0_test.py` 和 `py_compile` 均通过。

当前 `q4probe.py` SHA256：`da5d624fe5145eafd64145a8c3b0a5fe10eab846fe0c2709272c7c80856c31c6`。

## 交付边界

- 这是本地私有工作区修改，尚未提交。
- 尚未进行真实 Qwen4 服务运行。
- 尚未同步到 NFS；79/83 受控会话当前都回显 `worker36070`，身份门禁未通过。
