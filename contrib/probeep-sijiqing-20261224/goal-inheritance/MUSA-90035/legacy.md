# 早期日志能证明什么

**找回了动作，不等于找回了严格对照。** 79号机DeepSeek能还原负载顺序和预测来源的改派，MiMo能核实真实写入。83号机能确定部分解码脚本。只有具有客户端原件的Qwen4组，才在这里列首Token时间。

## DeepSeek V4.1 Flash：79号机预填充

两个服务日志的启动行都显示启用EPLB，调整间隔330、冗余24、DeepEP参数32。按两段历史脚本，875次请求中有3次检查和360次串行，正式并发部分为第363–586、588–875次。两份网关日志各有875个请求ID完成配对，12个负载段的边界无重叠，在途峰值均符合脚本。结束时间与服务端按秒排序核对，分别874/875和875/875同秒，最大偏差1秒。

| 按脚本重建的512条 | rvra17＋router-before-rb17 | rvrd17＋router-before-re17 |
|---|---:|---:|
| 并发1，网关均值ms | 489.82 | 489.72 |
| 并发8，网关均值ms | 3,122.01 | 3,125.09 |
| 并发32，网关均值ms | 9,563.22 | 9,725.10 |
| 请求加权，网关均值ms | 6,013.59 | 6,095.67（+1.36%） |

右侧策略累计计数取两段差值，得到269次决策、94次填充、34次实际改派，其中常驻15、确认11、预测8。**这证明右侧有动作。** 左侧无相应标记不足以证明关闭。原始请求正文、运行包唯一标识及客户端首片段时间缺失，不能将+1.36%称为ProbeEP开关收益。

| 另外的原件 | 对应和排除原因 |
|---|---|
| rvrb17、rvrc17 | 前者在probeep_online.py第459行断言失败，对上旧源位置；后者仅1条。候选修复版在第434行改了FP4槽位处理。能对上故障，不能据此唯一认定完整运行包 |
| rvmt4j/k、rvmt5a/h | 前一组各832次、13,899,606输入Token，步数295/294。后一组各933次、15,591,315输入Token，步数395/382。总量相同不足以逐前向相减 |
| clock-1220至1227、1240至1247 | 另一轮64,000入、1出、原生EPLB重排。去首条后MoE 471.82→331.89 ms，网关1,036.32→898.91 ms。不能移到上面512条，或归给ProbeEP |

复核位置：两份预填充日志第25行；rvrd17.log第7526、8977、9004、10770行，按(155−34)与(304−156)两个步段取计数差。脚本code-48b7f7a425ca61a3.py第130–136行和code-9b79e287cf27a6c7.py第131行。middleware.rs第332、344行用于核实网关单位。

## MiMo和83号机：不能拿解码端反推预填充开关

- **79号机MiMo-V2.5。** earlysteadycapcompetition6和earlysteadycapdrift6均为EP8、TP8、原生EPLB关闭，日志明确标记ProbeEP和6个额外槽。按各自8条、23条竞争报告相加，检查/提出/确认分别为190/29/0和412/39/26；另有68、83条常驻提交，copies字段之和584、816。确认数为0也能发生常驻写入。不同阶段与轮次的计数不能相除。driftbase缺标记，不能反证关闭。缺唯一容器、加载包和同请求对照。
- **83号机DeepSeek解码。** residual-d.log第3579、3582行的PID 832262和端口24588，可经进程归属记录追到dsf100082-decode.sh。decode、benchbaset和residual-d在解码侧关闭EPLB，这不表示79号机预填充关闭。benchbase第3295行、benchmega第837行、benchmegat第3480行及decode-cc第22行分别关联图、视觉输入限制、权重和缺头文件错误，仅保留排障用途。

## Qwen4：同样写着预测，动作不一样

| 两组早期原件 | 同组客户端TTFT均值，秒 | 日志支持的结论 |
|---|---|---|
| G17：gain15b-code，按Q4_ARM分支 | 258.393→258.197（−0.076%），答对510→507 | 有40次填充、142次执行，123次常驻、12次确认、7次预测。重排后的布局不同，不能归给预测 |
| G18：g18-code，Q4_PROBEEP为0/1 | 257.979→259.437（+0.565%），答对510→508 | 703个策略步，127次新发中118次按需、9次预测。预测来源被用222次，218次跨步复用，4次同一步使用 |

两组各侧正式512条、输入14,794,805 Token。取paired.json绑定的原件，G18续跑客户端与归档512条文件内容相同。策略累计含检查，不按512条作分母。两组部署和后来的f6ade2cf版本分开。对应位置：G17的gain_patch.py第122、156行及开启端run.log第1089、2370行；G18的gain_patch.py第139、174行及开启端run.log第3819行。

**f6ade2cf早期分支。** reduce与window复用了同一份关闭组，部署差异在q4plan.py的减负条件。前者新发0次，后者5次全来自真实需求。即使选择记录104次标为预测，237次使用追到的仍是5张按需发起的票。residual另有27次发起，6次来自预测；marginal只有112条。不同含义不能合成命中率。核对q4probe.py第194、201、291行与q4plan.py第14、74、137行。

[回到五项判断](closure.md) · [版本与实机边界](versions.md) · [证据表](sources.md)

## 本地复核路径

- [66份原件和输出定位](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/origin.json) · [两批客户端指纹与结果](/home/elongao/param_test/vllm-workspace/generated/MUSA-90035/offline-review/results/clients.json)
- [79号机原件](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/remote-docker-search-20261218/79/raw) · [83号机进程归属](/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/remote-docker-search-20261218/83/dsf-role-parent-1d231e20b8bc62fa.json) · [恢复包](/home/elongao/.codex/reviews/probeep-full-audit-20261228/recovered-20261229/79)
