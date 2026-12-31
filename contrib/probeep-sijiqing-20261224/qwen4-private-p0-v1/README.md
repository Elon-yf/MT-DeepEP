# ProbeEP Qwen4 P0 私人副本 v1

目的：验证“竞争/预测不占当前层关键路径”的最小实现，保持原始候选上限、`max_admissions=1`、`replica_slots=1` 和迁移语义不变。

## 变更

- `q4f6-code/q4probe.py::Probe.route` 不再在请求路径调用 `q4plan.choose` 或 native search。
- `route` 只消费上一层通过 `_offer` 广播的 immutable `prediction_plan`。
- 没有可用计划、计划非法或预测迟到时，当前层走 owner-only；未 ready 的计划只允许发起填充，不直接消费。
- 预测异常、过期、迟到和冷启动不再抛出整作业异常，记录 `forecast_status`、`forecast_miss_reason`、`choice_async_status`。
- 后台 `_predict` 仍使用原竞争函数；因此本版本只改变关键路径接入方式，不改变竞争函数本身。

## 验证

```bash
python3 -m py_compile q4f6-code/*.py
python3 mock_p0_test.py
python3 semantic_p0_test.py
```

验证结果见：
`../private-p0-v1-verification-20261225.txt`

补充语义回放覆盖：ready计划无本地发布记录回退、未完成共识/复制事件回退、non-ready计划不可启动时不记预测命中、非法槽位几何和过期provenance安全回退。

当前仅为本地私人副本。未启动远端服务、未修改共享源、未停止容器、未提交或推送。
