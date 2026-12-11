"""Render the IQuest-M2 BF16 8K report from a local Nsight Systems capture."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from html import escape
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

MODULES = {
    "model": "模型 Forward", "embedding": "Embedding", "final_norm": "Final RMSNorm",
    "logits": "LM head", "attention": "Attention", "input_norm": "输入 RMSNorm",
    "post_attention_norm": "Attention 后 RMSNorm", "pre_ffn_norm": "FFN 前 RMSNorm",
    "post_ffn_norm": "FFN 后 RMSNorm", "tp_gather": "TP AllGather",
    "tp_project_scatter": "O projection / Dense 投影与 TP ReduceScatter",
    "moe": "MoE", "dense": "Dense FFN", "front_projection": "融合前投影",
    "tail_projection": "融合回投影", "router": "Router (FP32)",
    "mega_moe": "Routed BF16 MegaMoE", "other": "层内其他操作", "bf16_moe": "BF16 MegaMoE 与 latent fusion",
    "route_write": "路由包写入", "shared_situ_pack": "共享 SiTU 与 latent 写入",
}
PHASES = ("warmup", "unprofiled", "profiled")
DEVICES = range(8)
LAYERS = range(88)
DIVISOR = 24
BF16_DG = "https://github.com/shifangx/DeepGEMM/blob/c4fff681773702083839d6573b8d0b6a4532aa5d/"


CSS = """
:root {
  color-scheme: light;
  --ink: #17263a;
  --muted: #4d5e73;
  --line: #d5e0e9;
  --tp: #145095;
  --link: #13539a;
  font: 16px/1.6 system-ui, -apple-system, sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: #f4f7fa; }
header { background: #142841; color: white; padding: 2.8rem max(1rem, calc((100vw - 1312px) / 2)); }
header p { margin: .25rem 0 .7rem; color: #c8dae9; }
h1 { font-size: clamp(1.85rem, 5vw, 3rem); line-height: 1.18; margin: 0; }
h2 { margin: 0 0 .85rem; line-height: 1.25; font-size: 1.7rem; }
h3 { margin: 0 0 .55rem; font-size: 1.12rem; }
p { margin: .55rem 0 .9rem; }
nav { display: flex; flex-wrap: wrap; gap: .65rem 1.4rem; margin-top: 1.4rem; }
nav a { color: #e6f1ff; }
a { color: var(--link); text-underline-offset: .16em; }
a:focus-visible { outline: 2px solid currentColor; outline-offset: 3px; }
main { max-width: 1344px; margin: 0 auto; padding: 1rem 1rem 4rem; }
section { margin: 1rem 0; background: white; border: 1px solid var(--line); border-radius: 1rem; padding: clamp(1rem, 2.4vw, 2rem); }
article { border-top: 1px solid var(--line); padding: 1.15rem 0 .65rem; }
section:target, article:target { outline: 2px solid var(--link); outline-offset: 4px; }
.note, .legend, small { color: var(--muted); }
table { width: 100%; border-collapse: collapse; margin: .75rem 0; }
th, td { padding: .42rem .6rem; border-bottom: 1px solid var(--line); }
thead th { background: #edf3f8; }
th:first-child { text-align: left; }
tbody th { font-weight: 550; }
td, th:not(:first-child) { text-align: right; white-space: nowrap; }
td, .numbers, small { font-variant-numeric: tabular-nums; }
td:nth-child(2), th:nth-child(2), .tp { color: var(--tp); }
.numbers { display: flex; flex-wrap: wrap; gap: .05rem .35rem; align-items: baseline; font-size: .93rem; font-weight: 650; }
.rate { color: #076760; font-size: .79rem; white-space: nowrap; }
.table-scroll { overflow-x: auto; }
.module-total .numbers { display: inline-flex; margin-inline-start: .35rem; }
.flow { list-style: none; padding: 0; margin: .5rem 0 1.25rem; }
.flow { display: flex; flex-wrap: wrap; gap: .55rem 1.45rem; }
.flow li { position: relative; border: 1px solid var(--line); background: #f8fafc; border-radius: .55rem; padding: .6rem .65rem; }
.flow li { flex: 0 1 9.7rem; display: flex; flex-direction: column; justify-content: space-between; min-height: 4.6rem; }
.flow li:not(:last-child)::after { content: "→"; position: absolute; left: calc(100% + .20rem); top: 36%; color: var(--muted); }
.flow strong { font-size: .91rem; line-height: 1.32; }
.layer-key { display: flex; flex-wrap: wrap; gap: .35rem 1rem; list-style: none; padding: 0; }
.layer-key li { display: flex; align-items: center; gap: .36rem; font-size: .82rem; }
.layer-key li::before { content: ""; width: .7rem; height: .7rem; border-radius: .12rem; background: var(--segment); }
.attention { --segment: #3078bd; }
.boundary { --segment: #70a9d9; }
.shared { --segment: #278673; }
.expert { --segment: #be663d; }
.layer-table { margin: .65rem 0; border: 1px solid var(--line); border-radius: .65rem; }
.layer-table table { min-width: 1150px; margin: 0; }
.layer-table th, .layer-table td { padding: .37rem .45rem; font-size: .81rem; }
.layer-table thead th { vertical-align: bottom; color: var(--ink); }
.layer-table .column-unit { display: block; color: var(--muted); font-size: .88em; font-weight: 500; }
.layer-table td { color: var(--ink); }
.layer-table .path, .layer-table th:nth-child(2) { text-align: left; }
.layer-table .layer-sum { font-weight: 700; color: var(--tp); }
.layer-table tbody tr:nth-child(even) { background: #f7fafd; }
.layer-table tbody tr:target { background: #e8f3ff; }
.layer-axis { display: flex; justify-content: space-between; color: var(--muted); font-size: .69rem; font-weight: 500; margin-top: .08rem; }
.layerbar { position: relative; display: flex; min-width: 9.25rem; height: .68rem; background: #e5edf4; border-radius: .17rem; overflow: hidden; }
.layerbar span { flex: none; background: var(--segment); }
.layerbar::after { content: ""; position: absolute; inset: 0 auto 0 50%; border-left: 1px solid #192b423d; }
code { overflow-wrap: anywhere; }
#layers h3 { margin-top: 1.15rem; }
details.module { margin: .55rem 0; border: 1px solid var(--line); border-radius: .5rem; padding: .6rem .8rem; }
details summary { cursor: pointer; color: var(--link); }
details.module summary .numbers { display: inline-flex; }
details.module .flow { margin: .65rem 0 .35rem; }
details .signature { display: block; max-width: 34rem; font-size: .77rem; }
details pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f4f7fa; padding: .65rem; border-radius: .4rem; }
details:target { outline: 2px solid var(--link); outline-offset: 3px; }
@media (max-width: 480px) {
  th, td { padding: .33rem .25rem; font-size: .81rem; }
  .flow li { flex-basis: 7.6rem; }
}
@media print {
  body, header { color: black; background: white; }
  header { padding: 0 1rem; }
  header p, header a { color: var(--ink); }
  section { border: 0; }
  li { break-inside: avoid; }
}
.kernel-evidence { margin: .65rem 0; border: 1px solid var(--line); border-radius: .5rem; padding: .5rem .65rem; }
.kernel-evidence table { min-width: 36rem; }
.kernel-evidence th, .kernel-evidence td { font-size: .83rem; }
.kernel-evidence small { margin: .2rem 0; }
.kernel-hotspots td.kernel-semantic { min-width: 14rem; text-align: left; white-space: normal; color: var(--ink); }
"""
FLOP_METHOD = """<h3 id="flop-method">FLOP 计数口径</h3>
<p>每卡有效 TFLOP/s = 模型 FLOP ÷（未取整的 ms × 10<sup>9</sup>）。FLOP 为可核算的线性投影与 attention 模型量，实测时间来自 kernel duration。通信、重排、逐元素算术和无法可靠核算的 padding 不计入本页 FLOP。</p>
<ul><li>GEMM 计 2MNK。Attention TP 每卡 6 个 Q heads 和 1 个 KV heads。Dense FFN 使用 TP 切分宽度 1,536，共享专家使用完整宽度 3,072 与 1,024 个本地 token。</li>
<li>ISA 以 Σmin(t, 2176) 近似因果选中对数，SWA 按含自身的 513 token 窗口并计 sink。选块计算层计入 indexer 投影及打分点积。</li>
<li>每个 EP rank 持有 64 个专家。Routed GEMM 以每步 12,288 个有效槽位的均衡路由模型计 FLOP，实际 kernel duration 包含路由不均与对齐开销。</li></ul>
"""


def union_ns(intervals):
    total = 0
    right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def index_trace(db):
    groups = defaultdict(list)
    for start, end, tid, label in db.execute("""
        SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value)
          FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
         WHERE COALESCE(n.text,s.value) GLOB 'prefill_8k_step_*'
            OR COALESCE(n.text,s.value) GLOB 'm2_layer_*'
            OR COALESCE(n.text,s.value) GLOB 'm2_*'
         ORDER BY n.start
    """):
        if label.startswith("prefill_8k_step_"):
            key, value = "step", int(label.rsplit("_", 1)[1])
        elif label.startswith("m2_layer_"):
            key, value = "layer", int(label.rsplit("_", 1)[1])
        else:
            key = {
                "m2_ffn": "ffn", "m2_deepgemm_moe": "bf16_moe",
                "m2_project_and_scatter": "tp_project_scatter",
            }.get(label, label.removeprefix("m2_"))
            if key not in MODULES and key != "ffn":
                continue
            value = key
        assert end is not None and end > start
        groups[tid, key].append((start, end, value))
    for step in range(1, 4):
        assert sum(value == step for (_, key), rows in groups.items() if key == "step"
                   for _, _, value in rows) == 8
    assert sum(len(rows) for (_, key), rows in groups.items() if key == "layer") == 2112
    for module in ("model", "attention", "router", "bf16_moe", "ffn"):
        assert any(key == module for _, key in groups), module
    indexes = defaultdict(dict)
    for (tid, key), rows in groups.items():
        indexes[tid][key] = ([start for start, _, _ in rows], rows)
    return indexes


def read_capture(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        indexes = index_trace(db)
        query = "SELECT start,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_DRIVER'").fetchone():
            query += " UNION ALL SELECT start,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_DRIVER"
        launches = {}
        for start, tid, correlation in db.execute(query + " ORDER BY start"):
            active = {}
            for key, (starts, rows) in indexes.get(tid, {}).items():
                idx = bisect_right(starts, start) - 1
                if idx >= 0 and start < rows[idx][1]:
                    active[key] = rows[idx][2]
            if "step" in active or active.get("logits"):
                if active.pop("ffn", None) and "layer" in active:
                    key = "dense" if active["layer"] == 0 else "moe"
                    active[key] = key
                launches[tid >> 24, correlation] = dict(active, launch_ns=start)
        events = []
        for start, end, device, stream, pid, corr, short, full, gx, gy, gz, bx, by, bz in db.execute("""
            SELECT k.start,k.end,k.deviceId,k.streamId,k.globalPid,k.correlationId,
                   sn.value,fn.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
              FROM CUPTI_ACTIVITY_KIND_KERNEL k
              JOIN StringIds sn ON sn.id=k.shortName
              JOIN StringIds fn ON fn.id=k.demangledName
             ORDER BY k.start
        """):
            marks = launches.get((pid >> 24, corr))
            if marks:
                events.append((start, end, device, stream, short, full,
                               dict(marks, launch_shape=(gx, gy, gz, bx, by, bz))))
    classify_bf16_moe(events)
    assert {e[2] for e in events if "step" in e[6]} == set(DEVICES)
    assert {e[6]["layer"] for e in events if "layer" in e[6]} == set(LAYERS)
    return events


def gpu_ms(events, divisor=DIVISOR):
    return sum(e[1] - e[0] for e in events) / divisor / 1e6


def mean_step_metric(events, measure, device=None):
    groups = defaultdict(list)
    for event in events:
        step = event[6].get("step")
        if step is not None and (device is None or event[2] == device):
            groups[event[2], step].append((event[0], event[1]))
    assert len(groups) == (24 if device is None else 3)
    return sum(measure(group) for group in groups.values()) / len(groups) / 1e6


def latency_samples(ranks):
    return {
        phase: list(map(max, zip(*[
            [sample["engine_step_ms"] for sample in row["samples"] if sample["phase"] == phase]
            for row in ranks
        ], strict=True)))
        for phase in PHASES
    }


def table(label, headers, rows, style=""):
    heading = "".join(f'<th scope="col">{name}</th>' for name in headers)
    body = "\n".join(
        '<tr><th scope="row">' + row[0] + '</th>' +
        ''.join(f"<td>{cell}</td>" for cell in row[1:]) + '</tr>'
        for row in rows
    )
    return (f'<div class="table-scroll {style}"><table aria-label="{label}"><thead>'
            f'<tr>{heading}</tr></thead><tbody>\n{body}\n</tbody></table></div>')


def flow(segments):
    return '<ol class="flow">' + "".join(
        f'<li><strong>{title}</strong><span class="numbers"><span class="tp">{ms:.3f} ms</span>'
        '</span></li>'
        for title, ms in segments
    ) + '</ol>'


def kernel_label(short, signature, shape=None):
    limit = 56
    display = short if len(short) <= limit else short[:limit - 1] + "…"
    title = f' title="{escape(short, quote=True)}"' if display != short else ""
    dimensions = ""
    if shape is not None:
        grid = " × ".join(f"{size:,}" for size in shape[:3])
        block = " × ".join(f"{size:,}" for size in shape[3:])
        dimensions = f"<small>grid {grid} · block {block}</small>"
    return (f'<details><summary{title}>{escape(display)}</summary>'
            f'<code class="signature">{escape(signature)}</code>{dimensions}</details>')


def kernel_table(events, limit=16):
    times, calls = Counter(), Counter()
    for start, end, _, _, short, signature, marks in events:
        key = short, signature, marks["launch_shape"]
        times[key] += end - start
        calls[key] += 1
    return table("CUDA kernel 耗时", ("Kernel", "调用/卡/步", "累计 ms/卡/步"), [
        (kernel_label(*key),
         f"{calls[key] / DIVISOR:.2f}", f"{ns / DIVISOR / 1e6:.3f}")
        for key, ns in times.most_common(limit)
    ], "kernel-evidence")


def kernel_semantic(event):
    tags = event[6]
    name = event[4].lower().replace("_", "")
    if "bf16_moe" in tags and "router" not in tags:
        return MODULES["bf16_moe"]
    if "mega_moe" in tags:
        return "Routed BF16 MegaMoE"
    if "router" in tags:
        return "路由门控"
    if "tp_gather" in tags and "allgather" in name:
        return "TP AllGather"
    if "tp_project_scatter" in tags and "reducescatter" in name:
        return "输出投影 / ReduceScatter"
    for module in ("front_projection", "shared_situ_pack",
                   "tail_projection", "embedding", "logits", "attention",
                   "input_norm", "post_attention_norm", "pre_ffn_norm",
                   "post_ffn_norm", "final_norm", "dense", "moe"):
        if module in tags:
            return MODULES[module]
    return "模型边界与辅助操作"


def aggregate_kernels(events):
    times, calls = Counter(), Counter()
    labels, short_names = defaultdict(Counter), defaultdict(Counter)
    for event in events:
        start, end, _, _, short, signature, _ = event
        duration = end - start
        times[signature] += duration
        calls[signature] += 1
        labels[signature][kernel_semantic(event)] += duration
        short_names[signature][short] += 1
    total_ns = times.total()
    assert calls.total() == len(events) and total_ns > 0
    return times, calls, labels, short_names


def kernel_hotspots(events, limit=30):
    times, calls, labels, short_names = aggregate_kernels(events)
    total_ns = times.total()
    rows = []
    for signature, duration in times.most_common(limit):
        semantics = labels[signature].most_common()
        displayed = " / ".join(label for label, _ in semantics[:3])
        if len(semantics) > 3:
            displayed += "等"
        breakdown = "、".join(f"{label} {100 * ns / duration:.1f}%" for label, ns in semantics)
        short = short_names[signature].most_common(1)[0][0]
        rows.append((
            kernel_label(short, signature),
            f'<span title="{escape(breakdown, quote=True)}">{escape(displayed)}</span>',
            f"{calls[signature]:,}", f"{duration / 1e9:.3f}",
            f"{duration / DIVISOR / 1e6:.3f}", f"{100 * duration / total_ns:.1f}%",
        ))
    html = table("全采集 Kernel 热点", ("Kernel / 特化", "模型中的计算", "次数", "累计 · GPU·s",
                                      "ms/卡/步", "占全部 kernel 时间"), rows, "kernel-hotspots")
    # Reuse the reference report's semantic-column wrapping.
    html = html.replace('<td><span title=', '<td class="kernel-semantic"><span title=')
    return html


REDUCE_SCATTER = "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL"



def classify_bf16_moe(events):
    # The pinned BF16 wrapper issues these stages in stream order.
    groups = defaultdict(list)
    for event in events:
        marks = event[6]
        if "step" in marks and "bf16_moe" in marks and "router" not in marks:
            groups[event[2], marks["step"], marks["layer"]].append(event)
    assert len(groups) == 87 * DIVISOR
    for group in groups.values():
        shared, = [i for i, e in enumerate(group) if e[4] == "_pack_latent_and_shared"]
        l1, = [i for i, e in enumerate(group) if e[4] == "sm90_bf16_mega_moe_l1_impl"]
        l2, = [i for i, e in enumerate(group) if e[4] == "sm90_bf16_mega_moe_l2_impl"]
        front, = [i for i, e in enumerate(group[:shared]) if "nvjet" in e[4] or "gemm" in e[4]]
        assert front < shared < l1 < l2 and len({e[3] for e in group}) == 1
        for i, event in enumerate(group):
            phase = ("route_write" if i < front else "front_projection" if i < shared else
                     "shared_situ_pack" if i < l1 else "mega_moe" if i <= l2 else "tail_projection")
            event[6][phase] = phase


def collective_stats(events):
    groups = defaultdict(list)
    rank_ns = Counter()
    for event in events:
        if event[4] != REDUCE_SCATTER:
            continue
        start, end, device, _, _, _, marks = event
        groups[marks["step"], marks["layer"], "attention" in marks].append(event)
        rank_ns[device] += end - start
    assert set(groups) == ({(step, layer, True) for step in range(1, 4) for layer in LAYERS}
                           | {(step, 0, False) for step in range(1, 4)})
    metrics = defaultdict(list)
    for group in groups.values():
        assert len(group) == 8 and {e[2] for e in group} == set(DEVICES)
        starts, ends = [e[0] for e in group], [e[1] for e in group]
        last = max(starts)
        launch_ns = [e[6]["launch_ns"] for e in group]
        metrics["host_launch_spread_us"].append((max(launch_ns) - min(launch_ns)) / 1000)
        metrics["start_spread_us"].append((last - min(starts)) / 1000)
        metrics["before_last_start_us"].append((last - mean(starts)) / 1000)
        metrics["after_last_start_us"].append((mean(ends) - last) / 1000)
        metrics["end_spread_us"].append((max(ends) - min(ends)) / 1000)
    return {
        "collectives": len(groups), "calls": len(groups) * len(DEVICES),
        "ms_per_rank_step": sum(rank_ns.values()) / (DIVISOR * 1e6),
        **{name: mean(values) for name, values in metrics.items()},
    }


def collective_table(steps):
    stats = collective_stats(steps)
    rows = [
        ("8 卡 collective 组数", f"{stats['collectives']:,}"),
        ("GPU kernel 次数", f"{stats['calls']:,}"),
        ("累计（ms/卡/步）", f"{stats['ms_per_rank_step']:.3f}"),
        ("各逻辑 rank 的 CUDA launch 起点跨度（µs/次）", f"{stats['host_launch_spread_us']:.2f}"),
        ("最早到最晚 GPU 启动（µs/次）", f"{stats['start_spread_us']:.2f}"),
        ("各 GPU 启动到最晚 GPU 启动（µs/次）", f"{stats['before_last_start_us']:.2f}"),
        ("最晚 GPU 启动到各 GPU 结束（µs/次）", f"{stats['after_last_start_us']:.2f}"),
        ("最早到最晚 GPU 结束（µs/次）", f"{stats['end_spread_us']:.2f}"),
    ]
    return table("BF16 ReduceScatter", ("指标", "BF16"), rows)


def layer_category(event):
    tags = event[6]
    if "attention" in tags:
        return "attention"
    if "moe" in tags:
        return "expert"
    if "dense" in tags:
        return "shared"
    return "boundary"


def module_e2e_shares(steps, profiled_latency_ms):
    e2e_ms = median(profiled_latency_ms)
    assert not any("attention" in e[6] and "moe" in e[6] for e in steps)
    result = {"profiled_e2e_ms": e2e_ms}
    for tag, layers in (("attention", LAYERS), ("moe", range(1, 88))):
        events = [e for e in steps if tag in e[6]]
        assert {(e[6]["step"], e[2], e[6]["layer"]) for e in events} == {
            (step, device, layer) for step in range(1, 4) for device in DEVICES for layer in layers
        }
        ms = gpu_ms(events)
        result[tag] = {"kernel_ms_per_rank_step": ms, "e2e_percent": 100 * ms / e2e_ms}
    return result


def module_e2e_table(data):
    row = ["BF16", f'{data["profiled_e2e_ms"]:.3f}']
    for tag in ("attention", "moe"):
        row.extend((f'{data[tag]["kernel_ms_per_rank_step"]:.3f}', f'{data[tag]["e2e_percent"]:.2f}%'))
    return table("整网 Attention 与 MoE 耗时占 E2E 比例",
                 ("精度", "E2E TTFT（ms）", "Attention（ms/卡/步）", "Attention / E2E",
                  "MoE（ms/卡/步）", "MoE / E2E"), [row])


def render(output, config, events, measured, commit):
    css = CSS + ".layer-table td:nth-child(2) { text-align: left; }"
    flop_by_path = {
        "ISA + Dense": 444_784_115_712,
        "SWA + MoE": 357_385_371_648,
        "ISA 计算选块 + MoE": 467_338_985_472,
        "ISA 复用选块 + MoE": 392_168_669_184,
    }
    examples = {0: "diagram-dense", 1: "diagram-swa", 4: "diagram-isa-fresh", 8: "diagram-isa-reuse"}
    kinds = {}
    for i, isa in enumerate(config["isa_layer_pattern"]):
        kinds[i] = ("ISA + Dense" if i == 0 else "SWA + MoE" if not isa else
                    "ISA 计算选块 + MoE" if i % 8 == 4 else "ISA 复用选块 + MoE")
    flop_by_layer = {i: flop_by_path[kinds[i]] for i in LAYERS}
    layer_events = defaultdict(list)
    for e in events:
        if "layer" in e[6] and "step" in e[6]:
            layer_events[e[6]["layer"]].append(e)
    steps = [e for e in events if "step" in e[6]]
    model = [e for e in steps if "model" in e[6]]
    assert len(model) > 0
    assert sum(e[4] == "situ_and_mul_kernel" for e in steps) == 24
    assert all(e[6].get("layer") == 0 for e in steps if e[4] == "situ_and_mul_kernel")
    moe_names = [f"sm90_bf16_mega_moe_l{stage}_impl" for stage in (1, 2)]
    for name in moe_names:
        assert sum(e[4] == name and "mega_moe" in e[6] for e in steps) == 87 * DIVISOR
    overview = table("耗时概览", ("指标", "ms"), [
        ("首 token 延迟 · 无采集中位数", f"{median(measured['unprofiled']):.3f}"),
        ("首 token 延迟 · 采集中位数", f"{median(measured['profiled']):.3f}"),
        ("Worker step kernel 累计 · 8 卡均值", f"{gpu_ms(steps):.3f}"),
        ("Worker step kernel 区间并集 · 8 卡均值", f"{mean_step_metric(steps, union_ns):.3f}"),
        ("模型 Forward kernel 累计 · 8 卡均值", f"{gpu_ms(model):.3f}"),
        ("模型 Forward kernel 累计 · 逻辑 GPU 0", f"{gpu_ms([e for e in model if e[2] == 0], 3):.3f}"),
        ("Routed MegaMoE L1/L2 · 8 卡均值",
         f"{gpu_ms([e for e in steps if e[4] in moe_names]):.3f}"),
    ])
    per_device = []
    for device in DEVICES:
        ev = [e for e in model if e[2] == device]
        comm = [e for e in ev if any(term in e[5].lower() for term in ("nccl", "all_reduce", "multimem", "allgather", "reduce_scatter"))]
        per_device.append((f"GPU {device}", str(len({e[3] for e in ev})), f"{len(ev) / 3:.2f}",
                           f"{gpu_ms(ev, 3):.3f}",
                           f"{mean_step_metric(ev, lambda v: max(e for _, e in v) - min(s for s, _ in v), device):.3f}",
                           f"{gpu_ms(comm, 3):.3f}"))
    dev_table = table("八卡模型 Forward", ("设备", "CUDA stream", "Kernel 数/步", "累计 ms", "跨度 ms", "独立通信 ms"), per_device)
    bins = ("attention", "boundary", "shared", "expert")
    max_layer = max(gpu_ms([e for e in layer_events[i] if e[2] == 0], 3) for i in LAYERS)
    rows = []
    for layer in LAYERS:
        all_cards = layer_events[layer]
        ev = [e for e in all_cards if e[2] == 0]
        values = [gpu_ms([e for e in ev if layer_category(e) == key], 3) for key in bins]
        time = sum(values)
        bar = '<span class="layerbar" aria-hidden="true">' + "".join(
            f'<span class="{kind}" style="width:{100 * ms / max_layer:.2f}%"></span>'
            for kind, ms in zip(bins, values, strict=True)
        ) + "</span>"
        label = f"L{layer:02d}"
        if layer in examples:
            label = f'<a href="#{examples[layer]}">{label}</a>'
        rows.append((label, escape(kinds[layer]), *(f"{ms:.3f}" for ms in values),
                     f"{time:.3f}", f"{gpu_ms(all_cards):.3f}", f"{len(ev) / 3:.1f}",
                     f"{flop_by_layer[layer] / 1e12:.4f}", f"{flop_by_layer[layer] / (time * 1e9):.1f}", bar))
    layers_table = table("88 层 GPU 耗时", ("层", "路径", "Attention", "层内边界", "Dense", "MoE",
                                         "累计 ms", "8 卡均值 ms", "Kernel/步", "模型 TFLOP/卡",
                                         "有效 TFLOP/s/卡", "GPU 0 耗时"), rows, "layer-table")
    for layer, row in enumerate(rows):
        key = '<tr><th scope="row">' + row[0] + '</th>'
        layers_table = layers_table.replace(key, f'<tr id="l{layer:02d}">' + key[4:], 1)
    articles = []
    for layer, ident in examples.items():
        ev = layer_events[layer]
        moe_stages = ("route_write", "front_projection", "shared_situ_pack", "mega_moe", "tail_projection")
        cards = ["input_norm", "attention", "post_attention_norm", "pre_ffn_norm"]
        cards.extend(("router", *moe_stages) if layer else ("dense",))
        cards.append("post_ffn_norm")
        segments = [(MODULES[tag], gpu_ms([e for e in ev if tag in e[6]]))
                    for tag in cards if any(tag in e[6] for e in ev)]
        details = []
        for tag in cards:
            inner = [e for e in ev if tag in e[6]]
            if not inner:
                continue
            details.append(f'<details class="module"><summary>{MODULES[tag]} · {gpu_ms(inner):.3f} ms</summary>'
                           f'{kernel_table(inner)}</details>')
        articles.append(f'<article id="{ident}"><h3>L{layer:02d} · {escape(kinds[layer])}</h3>'
                        f'<p>该层 kernel 累计 <strong>{gpu_ms(ev):.3f} ms/卡/步</strong>，'
                        f'有效 {flop_by_layer[layer] / (gpu_ms(ev) * 1e9):.1f} TFLOP/s/卡。</p>'
                        f'{flow(segments)}{"".join(details)}</article>')
    boundary = [(tag, [e for e in events if tag in e[6]]) for tag in ("embedding", "final_norm", "logits")]
    boundary_table = table("模型边界", ("阶段", "Kernel 数/卡/步", "累计 ms/卡/步"), [
        (MODULES[tag], f"{len(ev) / DIVISOR:.2f}", f"{gpu_ms(ev):.3f}") for tag, ev in boundary
    ])
    hotspots = kernel_hotspots(steps)
    collectives = collective_table(steps)
    routed_breakdown = table("Routed MegaMoE 主核", ("核", "调用/卡/步", "累计 ms/卡/步"), [
        (f"<code>{kernel}</code>", "87", f"{gpu_ms([e for e in steps if e[4] == kernel]):.3f}")
        for kernel in moe_names
    ])
    decoder_time = sum(gpu_ms(layer_events[i]) for i in LAYERS)
    decoder_flop = sum(flop_by_layer.values())
    phases = table("逐轮首 token 样本", ("阶段", "最慢 rank TTFT（ms）"), [
        (label, "、".join(f"{x:.3f}" for x in measured[key]))
        for key, label in (("warmup", "预热"), ("unprofiled", "无采集"), ("profiled", "采集中"))
    ])
    nav = [("summary", "耗时概览"), ("forward", "模型整体 Forward"), ("layers", "88 层分解"),
           ("modules", "层内模块 Forward"), ("kernels", "全采集 Kernel"), ("reduce-scatter", "ReduceScatter"),
           ("method", "计时与证据")]
    title = "IQuest-M2 8K Prefill · TP8+SP+EP8 · DeepGEMM BF16 MegaMoE"
    precision_detail = "BF16 权重与激活 · 融合 latent/shared 前后投影"
    activation_detail = "共享专家 SiTU 和 latent 写入由 <code>_pack_latent_and_shared</code> 执行。"
    links = (
        f'<a href="{BF16_DG}deep_gemm/mega/bf16_latent.py#L60">BF16 MegaMoE 与融合投影源码</a>'
        ' · <a href="../repro/profile_deepgemm_moe.py">BF16 采集源码</a>'
        ' · <a href="../README.md">复现步骤</a>'
    )
    forward_flow = flow([(MODULES["embedding"], gpu_ms(boundary[0][1])),
                         ("88 层 Decoder", gpu_ms([e for e in steps if "layer" in e[6]])),
                         (MODULES["final_norm"], gpu_ms(boundary[1][1])),
                         (MODULES["logits"], gpu_ms(boundary[2][1]))])
    sections = "".join(articles)
    html = f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} Forward 耗时分析</title>
<style>{css}</style>
</head>
<body>
<header>
<h1>{title}</h1>
<p>Forward 耗时分析 · 8×H200 · 8,192 token · {precision_detail}</p>
<nav aria-label="报告目录">{''.join(f'<a href="#{key}">{label}</a>' for key, label in nav)}</nav>
</header>
<main>
<section id="summary">
<h2>TP8+SP+EP8 耗时概览</h2>
<p>DP1、eager、冷前缀，每步处理一个 8,192 token 请求并返回首 token。SP 每卡处理 1,024 个输入 token。</p>
{overview}
</section>
<section id="forward">
<h2>模型整体 Forward</h2>
<p>模型 Forward 统计 Embedding 至 Final RMSNorm 的 kernel。LM head 在下方单列。按 CUDA launch 的 NVTX 范围、卡和采集轮次统计。</p>
{forward_flow}
{dev_table}
{boundary_table}
<p class="note">累计是 kernel duration 之和。跨度是单卡首个 kernel 到末个 kernel。MegaMoE 内部的 NVLink dispatch/combine 已计入 L1/L2 耗时。</p>
<h3 id="module-e2e">整网 Attention 与 MoE 耗时占 E2E 比例</h3>
{module_e2e_table(module_e2e_shares(steps, measured["profiled"]))}
<p>按 CUDA launch 的 NVTX 归属累计 kernel duration，对 8 卡 × 3 个采集步取平均。E2E 取同一批采集轮次的最慢 rank 首 token 延迟中位数。该比例反映平均单卡 kernel 累计相对端到端耗时的量级，可能包含 GPU 工作重叠。</p>
<p>Attention 覆盖 88 层，包含 Attention 分支内的投影、索引、TP AllGather 和输出 ReduceScatter。MoE 覆盖 87 层，包含 Router、routed/shared 分支、前后投影及其通信。首层 Dense FFN、层间 RMSNorm、Embedding 和 LM head 均在这两项之外。</p>
</section>
<section id="layers">
<h2>88 层 Decoder</h2>
<p>分段列、调用数和有效算力采用逻辑 GPU 0 的三轮均值。8 卡均值列对 24 个卡×轮样本做平均。单元格中的时间均为毫秒。88 层在 8 卡上的平均累计时间为 <strong>{decoder_time:.3f} ms</strong>，对应估算 {decoder_flop / 1e12:.4f} TFLOP/卡/步。</p>
<ul class="layer-key"><li class="attention">Attention</li><li class="boundary">层内边界与 RMSNorm</li><li class="shared">Dense</li><li class="expert">MoE</li></ul>
{layers_table}
</section>
<section id="modules">
<h2>层内模块 Forward</h2>
<p>四个代表层分别展示首层稠密 FFN、滑窗注意力、ISA 计算选块与 ISA 复用选块。模块 Kernel 累计按 <strong>8 卡 × 3 轮</strong> 归一化。</p>
{sections}
<h3>Routed MegaMoE L1/L2</h3>
{routed_breakdown}
<p>Routed SiTU 在 MegaMoE L1 epilogue 内执行。L1 和 L2 在 87 个 MoE 层中每层每卡每轮各启动一次。{activation_detail}独立 <code>situ_and_mul_kernel</code> 的 24 次 launch 均来自首层 Dense FFN。</p>
</section>
<section id="kernels">
<h2>全采集 Kernel 热点</h2>
<p>三轮采集中，按 CUDA launch 关联到 worker step 范围的 {len(steps):,} 条 GPU kernel 记录按完整签名聚合。表中列出累计时间最高的 30 种签名，占比以范围内全部 kernel 的累计时间（{gpu_ms(steps) * DIVISOR / 1000:.3f} GPU·s）为分母。展开名称可查看完整 CUDA 签名，计算归属按 launch 所在的 NVTX 范围判定。</p>
{hotspots}
</section>
<section id="reduce-scatter">
<h2>BF16 ReduceScatter</h2>
<p>Attention 输出投影及首层 Dense 下投影后，沿 token 维执行 BF16 Ring LL ReduceScatter。逐组按采集轮、层、Attention 或 Dense 位置对齐。CUDA launch 使用 CPU API 时间戳。GPU 启动与结束使用 kernel 时间戳。</p>
{collectives}
</section>
<section id="method">
<h2>计时与证据</h2>
<h3>采集口径</h3>
<p>使用固定输入、seed 和 2,304 个 KV cache 块。DeepGEMM 用 CUDA 12.9 构建。13 次请求均进入 SP。每轮先取最慢 rank，再计算无采集和采集中位数。Router 门控权重以 FP32 存储，热点 GEMM 使用双 BF16 Tensor Core 并输出 FP32。</p>
{phases}
<p>Trace 用进程 ID 和 CUDA correlation ID 把 kernel 关联到 launch，按 step、层和模块 NVTX 归因。采集含 24 个 step 范围和 2,112 个层范围。</p>
{FLOP_METHOD}
<h3 id="deepgemm-version">运行源码与证据</h3>
<p>DeepGEMM 提交 <code>{escape(commit)}</code>。</p>
<p>{links}</p>
</section>
</main>
</body>
</html>
'''
    output.write_text(html, encoding="utf-8")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Directory with sp.sqlite and sp/rank-*.json")
    parser.add_argument("output", type=Path, help="Output HTML file")
    parser.add_argument("--model-config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "model/config.json")
    args = parser.parse_args()
    config = json.loads(args.model_config.read_text())
    assert len(config["isa_layer_pattern"]) == 88 and config["moe_layer_pattern"] == [0] + [1] * 87
    ranks = [json.loads((args.capture / "sp" / f"rank-{rank}.json").read_text()) for rank in DEVICES]
    assert len({r["prompt_sha256"] for r in ranks}) == 1
    commits = {r["inventory"]["deepgemm_commit"] for r in ranks}
    assert len(commits) == 1
    commit = commits.pop()
    assert BF16_DG.endswith(f"/{commit}/")
    phases = [(phase, i) for phase, count in zip(PHASES, (3, 7, 3), strict=True) for i in range(count)]
    for rank, record in enumerate(ranks):
        assert record["inventory"]["rank"] == rank and record["tp"] == 8 and record["dp"] == 1
        assert record["sp_forwards"] == record["inventory"]["deepgemm_calls_per_layer"] == 13
        assert [(s["phase"], s["index"]) for s in record["samples"]] == phases
        assert all(s["scheduled_tokens"] == [8192] for s in record["samples"])
    events = read_capture(args.capture / "sp.sqlite")
    render(args.output, config, events, latency_samples(ranks), commit)


if __name__ == "__main__":
    main()
