"""Render a small static, self-contained reading view; never publish raw traces."""
from html import escape

CSS = """
*{box-sizing:border-box}body{margin:0;font:16px/1.74 system-ui,"Noto Sans CJK SC",sans-serif;color:#183343;background:#f3f6f8}
main{max-width:1090px;margin:0 auto;padding:40px 26px}header,details,.lead{background:white;border:1px solid #dde6ec;border-radius:12px;margin:12px 0}
header{padding:25px 28px;border-top:5px solid #00695d}h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(24px,3.4vw,35px);line-height:1.4}h2{margin:30px 0 6px;font-size:22px}a,b,strong{color:#00675b}
small,.note{font-size:14px;color:#496373}header small{font-weight:600;letter-spacing:.03em}a{font-weight:600;text-underline-offset:4px}
header nav{display:flex;gap:20px;flex-wrap:wrap}.lead{padding:20px 26px}
summary{padding:17px 23px;cursor:pointer;line-height:1.6}summary:hover{background:#f6fbfa}summary strong{font-size:17px}
summary span{display:block;padding:5px 0 0 22px}details[open] summary{background:#eff8f6}section{padding:16px 24px 20px}
table{width:100%;border-collapse:collapse;font-size:15px;margin-bottom:12px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #e0e9ec;padding:7px 11px}th{color:#335568;background:#edf3f6}th:first-child,td:first-child{text-align:left}
.scroll{overflow:auto}code{font-size:14px;overflow-wrap:anywhere}p:last-child{margin-bottom:0}.note{overflow-wrap:anywhere}
@media(max-width:680px){main{padding:12px}header,section,.lead,summary{padding:14px}summary span{padding-left:0}header nav{gap:12px}}
@media print{details{break-inside:avoid}details:not([open])>section{display:block}main{padding:0}}
"""
GROUPS = (
    ("01　哪些决策来得及做", ["prediction","accuracy","competition"]),
    ("02　发出去的权重，哪些真的有用", ["screen","transfer","router","opportunity"]),
    ("03　执行和结果能不能对上", ["consumption","quality"]),
    ("04　时间花在哪里", ["dispatch","alignment","net"]),
)
TERMS = {"car":"达标即预搬", "split":"筛选后预搬", "local":"仅已有副本"}


def label(x):
    value = str(x)
    for name, title in TERMS.items():
        value = value.replace(" "+name, " "+title).replace(name.capitalize(), title)
    return escape(value)


def table(rows):
    parts = []
    for i, row in enumerate(rows):
        tag = "th" if i == 0 else "td"
        parts.append("<tr>" + "".join(f"<{tag}>{label(v)}</{tag}>" for v in row) + "</tr>")
    return '<div class="scroll"><table>' + "".join(parts) + '</table></div>'


def card(r):
    k = r["id"]
    refs = [v for v in r["sources"] if not v.startswith(("code/","raw/"))]
    if any(v.startswith("raw/") for v in r["sources"]):
        refs.append("raw/q4clock-rank0…7.jsonl")
    parts = [f'<details id="{k}"><summary><strong>{escape(r["title"])}</strong>'
             f'<span>{label(r["finding"])}</span></summary><section>',
             f'<p><b>要判断：</b>{label(r["question"])}</p>', table(r["table"])]
    for field, text in [("basis","怎么算"),("action","优化建议"),("boundary","结论边界"),("falsify","如何验证或改判")]:
        parts.append(f'<p><b>{text}：</b>{label(r[field])}</p>')
    parts.append(f'<p class="note">复算：<code>python3 -IB analyze.py --module {k}</code> · '
                 f'{r["script"]} · <a download href="{k}.csv">下载此表</a><br>依据：{escape(" · ".join(refs))}</p></section></details>')
    return "".join(parts)


def render(rows):
    modules = {r["id"]:r for r in rows}
    t = modules["transfer"]["metrics"]["totals"]
    s = modules["net"]["metrics"]["split_minus_base"]["mean_ms"]
    w = modules["competition"]["metrics"]["totals"]
    panel = [["并发1 · 筛选后预搬减仅调优EPLB","每次前向平均差/ms"]]
    for title, key in [("分发前","pre_ms"),("分发","dispatch_ms"),("专家计算区间","ffn_interval_ms"),
                       ("合并","combine_ms"),("MoE尾段","moe_tail_ms"),("MoE合计","moe_ms"),
                       ("40层总跨度","span_ms")]:
        panel.append([title,f"{s[key]:+.3f}"])
    intro = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ProbeEP｜逐模块分析</title><style>{CSS}</style><main>
<header><small>79号机　/　Qwen4-35B-A3B　/　EP8 · M128　/　s22rnv34 诊断数据</small>
<h1>ProbeEP：哪些预搬值得发，时间又花在哪里？</h1>
<p><b>先检查发起前的选择和共用评估成本。</b>{t["issued"]}次预搬中{t["ready"]}次及时就绪，但只有{t["strict"]}次比已有副本多减了计算块。唯一来晚的那次，即使赶上也不会获选。</p>
<p>现有路径能提前准备下一层。在{w["after"]}个相邻层窗口里，取下一层方案时，本层的物理路由已决定。因此这批结果还不能验证设计里的跨层竞争。</p>
<nav><a href="#g1">预测与竞争</a><a href="#g2">预搬与选择</a><a href="#g3">消费与等价性</a><a href="#g4">时间归因</a><a download href="modules.csv">下载总表</a></nav></header>
<div class="lead"><h3>分发和合并区间缩短，40层没有净加速</h3>
{table(panel)}
<p class="note">负数更快，正数更慢。前五行合成MoE，40层还包括其他计算和层间间隔。只用并发1的两条输入，各按正反顺序配对。设备区间含排队和等待；重复基线也有路由差异，不能据此归因或外推客户端首字延迟（TTFT）。</p></div>
<p>下方逐项展开可看计算表、判据、优化建议和改判条件。C1、C32分别表示并发1、32。常驻指已有副本，块指最忙卡按每128行分块后的估计计算量。</p>"""
    parts = [intro]
    for i,(title, keys) in enumerate(GROUPS,1):
        parts.append(f'<h2 id="g{i}">{title}</h2>')
        parts.extend(card(modules[k]) for k in keys)
    return "".join(parts) + '<p class="note">仅使用已有诊断记录。源码与输入路径见本地清单manifest.json。优化建议尚未做服务端改动或性能验收。</p></main></html>'
