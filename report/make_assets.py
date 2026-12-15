"""Figures, tables and numbers for report/report.tex, generated from results/*.csv.

    .venv/bin/python report/make_assets.py

Writes report/figures/*.pdf, report/tables/*.tex, report/numbers.tex (macros
used in the text) and results/summary_*.csv.
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"

COUNTS = ["groups", "tokens", "empty", "dest_sum", "distinct_sets", "tok_identical", "tok_within_two",
          "pairs", "pairs_identical", "pairs_within_two"]
GPUS = [8, 16, 32, 64, 128]

NAME = {"deepseek-r1": "DeepSeek-R1", "qwen3-235b": "Qwen3-235B", "kimi-k2": "Kimi-K2",
        "llama4-maverick": "Llama-4 Maverick", "flame-290m": "FLAME 290M", "flame-721m": "FLAME 721M",
        "flame-1.7b": "FLAME 1.7B"}
INFER = ["deepseek-r1", "qwen3-235b", "kimi-k2", "llama4-maverick"]
TOP8 = ["deepseek-r1", "qwen3-235b", "kimi-k2"]
TRAIN = ["flame-290m", "flame-721m", "flame-1.7b"]
# Categorical slots in fixed order (validated light-mode palette); color follows the model.
COLOR = {"deepseek-r1": "#257de0", "qwen3-235b": "#f47230", "kimi-k2": "#00b894", "llama4-maverick": "#f2a600",
         "flame-290m": "#ee7fac", "flame-721m": "#008a17", "flame-1.7b": "#6a4ce2"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# FLAME 1.7B checkpoint 3300: routing collapsed in every layer of the trace (one expert gets
# 14-17% of selections vs ~2% at neighbouring checkpoints). Shown as an outlier, not connected.
OUTLIERS = {("flame-1.7b", 3300)}


def read(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def aggregate(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, dict]:
    out: dict[tuple, dict] = defaultdict(lambda: {c: 0 for c in COUNTS} | {"layers": []})
    for r in rows:
        a = out[tuple(r[k] for k in keys)]
        for c in COUNTS:
            a[c] += int(r[c])
        if "layer" in r and int(r["tokens"]):
            a["layers"].append(int(r["tok_identical"]) / int(r["tokens"]))
    for a in out.values():
        t = a["tokens"]
        a["identical"] = a["tok_identical"] / t if t else float("nan")
        a["within_two"] = a["tok_within_two"] / t if t else float("nan")
        a["mean_dest"] = a["dest_sum"] / t if t else float("nan")
        a["empty_share"] = a["empty"] / (t + a["empty"]) if t + a["empty"] else float("nan")
        a["tokens_per_group"] = (t + a["empty"]) / a["groups"] if a["groups"] else float("nan")
        ls = sorted(a["layers"])
        a["layer_min"], a["layer_max"] = (ls[0], ls[-1]) if ls else (float("nan"),) * 2
    return out


def pct(x: float) -> str:
    return "--" if x != x else f"{100 * x:.0f}"


def style(ax, ylabel=None):
    ax.set_xscale("log", base=2)
    ax.set_xticks(GPUS)
    ax.set_xticklabels([str(g) for g in GPUS])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=7, length=2, width=0.6)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=7.5)


def line(ax, xs, ys, model):
    ax.plot(xs, [100 * y for y in ys], color=COLOR[model], linewidth=1.5, solid_capstyle="round",
            solid_joinstyle="round", marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=0.9,
            zorder=3)


def reference(ax, xs, ys):
    ax.plot(xs, [100 * y for y in ys], color=INK2, linewidth=1.1, linestyle=(0, (5, 3.5)), zorder=2)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "pdf.fonttype": 42})

    inf = aggregate(read(RES / "inference_counts.csv"), ("model", "phase", "group_param", "n_gpus"))
    trn_rows = read(RES / "training_counts.csv")
    trn = aggregate(trn_rows, ("model", "checkpoint", "group_param", "n_gpus"))
    base = aggregate(read(RES / "baseline_counts.csv"), ("label", "group_size", "n_gpus"))
    final = {m: max(int(r["checkpoint"]) for r in trn_rows if r["model"] == m) for m in TRAIN}
    iters = {m: sorted({int(r["checkpoint"]) for r in trn_rows if r["model"] == m}) for m in TRAIN}

    def I(m, phase, p, g):
        return inf.get((m, phase, str(p), str(g)))

    def T(m, it, p, g):
        return trn.get((m, str(it), str(p), str(g)))

    def B(label, size, g):
        return base.get((label, str(size), str(g)))

    def random_top8(size, g, key):
        vals = [B(m, size, g)[key] for m in TOP8 if B(m, size, g)]
        return sum(vals) / len(vals) if vals else float("nan")

    # ---------- summary CSVs ----------
    with open(RES / "summary_inference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "phase", "group_param", "n_gpus", "tokens", "identical", "within_two",
                    "mean_dest", "empty_share", "layer_min_identical", "layer_max_identical"])
        for (m, ph, p, g), a in sorted(inf.items()):
            w.writerow([m, ph, p, g, a["tokens"], f"{a['identical']:.4f}", f"{a['within_two']:.4f}",
                        f"{a['mean_dest']:.3f}", f"{a['empty_share']:.4f}",
                        f"{a['layer_min']:.4f}", f"{a['layer_max']:.4f}"])
    with open(RES / "summary_training.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "checkpoint", "group_param", "n_gpus", "tokens", "identical", "within_two",
                    "mean_dest", "empty_share", "layer_min_identical", "layer_max_identical"])
        for (m, it, p, g), a in sorted(trn.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), int(kv[0][2]), int(kv[0][3]))):
            w.writerow([m, it, p, g, a["tokens"], f"{a['identical']:.4f}", f"{a['within_two']:.4f}",
                        f"{a['mean_dest']:.3f}", f"{a['empty_share']:.4f}",
                        f"{a['layer_min']:.4f}", f"{a['layer_max']:.4f}"])

    # ---------- Figure 1: shares vs number of GPUs ----------
    panels = [("Inference prefill\n4,096 tokens / GPU", "inf", "prefill", 4096),
              ("Inference decode\n64 tokens / GPU", "inf", "decode", 64),
              ("Training (final checkpoint)\n4,096 tokens / GPU", "trn", "train", 4096)]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.9), sharey=True)
    for col, (title, src, phase, p) in enumerate(panels):
        for row, key in enumerate(["identical", "within_two"]):
            ax = axes[row, col]
            style(ax, ["Tokens with an identical\npartner (%)", "Tokens with a partner\nwithin T = 2 (%)"][row]
                  if col == 0 else None)
            if src == "inf":
                for m in TOP8:
                    pts = [(g, I(m, phase, p, g)[key]) for g in GPUS if I(m, phase, p, g)]
                    line(ax, [x for x, _ in pts], [y for _, y in pts], m)
                reference(ax, GPUS, [random_top8(p, g, key) for g in GPUS])
            else:
                gs = [g for g in GPUS if g <= 64]
                for m in TRAIN:
                    line(ax, gs, [T(m, final[m], p, g)[key] for g in gs], m)
                reference(ax, gs, [B("flame", p, g)[key] for g in gs])
            if row == 0:
                ax.set_title(title, color=INK, fontsize=7.5, pad=4)
            if row == 1:
                ax.set_xlabel("GPUs", color=INK2, fontsize=7.5)
    handles = [Line2D([], [], color=COLOR[m], lw=1.5, marker="o", ms=4.5, mec="white", mew=0.9, label=NAME[m])
               for m in TOP8 + TRAIN]
    handles.append(Line2D([], [], color=INK2, lw=1.1, ls=(0, (5, 3.5)), label="random routing"))
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=6.6, handlelength=1.8,
               columnspacing=1.0, bbox_to_anchor=(0.5, 1.02), labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.8, w_pad=0.6)
    fig.savefig(FIG / "overlap_vs_gpus.pdf", bbox_inches="tight")
    fig.savefig(RES / "overlap_vs_gpus.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 2: training dynamics ----------
    G_DYN = 32
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.0), sharey=True)
    for ax, key, lab in zip(axes, ["identical", "within_two"],
                            ["Tokens with an identical partner (%)", "Tokens with a partner within T = 2 (%)"]):
        for m in TRAIN:
            good = [it for it in iters[m] if (m, it) not in OUTLIERS]
            ax.plot([it / final[m] for it in good], [100 * T(m, it, 4096, G_DYN)[key] for it in good],
                    color=COLOR[m], lw=1.5, marker="o", ms=4, mec="white", mew=0.9, label=NAME[m], zorder=3)
            for it in iters[m]:
                if (m, it) in OUTLIERS:  # collapsed-routing checkpoint: shown, not connected
                    ax.plot([it / final[m]], [100 * T(m, it, 4096, G_DYN)[key]], marker="o", ms=4.5,
                            mfc="white", mec=COLOR[m], mew=1.2, ls="none", zorder=4)
        ax.axhline(100 * B("flame", 4096, G_DYN)[key], color=INK2, lw=1.1, ls=(0, (5, 3.5)), zorder=2)
        ax.set_xlim(0, 1.04)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
            ax.spines[s].set_linewidth(0.6)
        ax.tick_params(colors=INK2, labelsize=7, length=2, width=0.6)
        ax.set_xlabel("Training progress (iteration / final iteration)", color=INK2, fontsize=7.5)
        ax.set_title(lab, color=INK, fontsize=7.5, pad=4)
    h = [Line2D([], [], color=COLOR[m], lw=1.5, marker="o", ms=4, mec="white", mew=0.9, label=NAME[m]) for m in TRAIN]
    h.append(Line2D([], [], color=INK2, lw=1.1, ls=(0, (5, 3.5)), label="random routing"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.07),
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "training_dynamics.pdf", bbox_inches="tight")
    fig.savefig(RES / "training_dynamics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------- Table 1: inference ----------
    def cell(a):
        return "--" if a is None else f"{pct(a['identical'])} / {pct(a['within_two'])}"

    lines = [r"\begin{tabular}{ll" + "r" * len(GPUS) + "}", r"\toprule",
             r"Setting & Model & " + " & ".join(f"{g} GPUs" for g in GPUS) + r" \\", r"\midrule"]
    for phase, p, label in [("prefill", 4096, "Prefill, 4,096 tok/GPU"), ("decode", 64, "Decode, 64 tok/GPU"),
                            ("decode", 256, "Decode, 256 tok/GPU")]:
        for i, m in enumerate(INFER):
            lines.append((label if i == 0 else "") + f" & {NAME[m]} & " +
                         " & ".join(cell(I(m, phase, p, g)) for g in GPUS) + r" \\")
        lines.append(r" & \textit{random, top-8} & " + " & ".join(
            f"{pct(random_top8(p, g, 'identical'))} / {pct(random_top8(p, g, 'within_two'))}" for g in GPUS) + r" \\")
        lines.append(r"\midrule" if phase != "decode" or p != 256 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (TAB / "inference.tex").write_text("\n".join(lines) + "\n")

    # ---------- Table 2: training, final checkpoint ----------
    gs = [g for g in GPUS if g <= 64]
    lines = [r"\begin{tabular}{ll" + "r" * len(gs) + "}", r"\toprule",
             r"Tokens / GPU & Model & " + " & ".join(f"{g} GPUs" for g in gs) + r" \\", r"\midrule"]
    for k, p in enumerate([2048, 4096, 16384]):
        for i, m in enumerate(TRAIN):
            lines.append((f"{p:,} ({p // 2048} seq.)" if i == 0 else "") + f" & {NAME[m]} & " +
                         " & ".join(cell(T(m, final[m], p, g)) for g in gs) + r" \\")
        lines.append(r" & \textit{random} & " + " & ".join(
            f"{pct(B('flame', p, g)['identical'])} / {pct(B('flame', p, g)['within_two'])}" for g in gs) + r" \\")
        lines.append(r"\midrule" if k < 2 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (TAB / "training.tex").write_text("\n".join(lines) + "\n")

    # ---------- numbers used in the text ----------
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}"

    def span(values, digits=0):
        lo, hi = min(values), max(values)
        f = (lambda v: f"{100 * v:.{digits}f}")
        return f(lo) if f(lo) == f(hi) else f"{f(lo)}--{f(hi)}"

    def low(v):  # small reference values: one decimal below 1%
        return f"{100 * v:.1f}" if 100 * v < 1 else f"{100 * v:.0f}"

    n_layers = {"deepseek-r1": 58, "qwen3-235b": 94, "kimi-k2": 60, "llama4-maverick": 24}
    groups_prefill = {m: I(m, "prefill", 4096, 8)["groups"] // n_layers[m] for m in INFER}
    groups_decode = {m: I(m, "decode", 64, 8)["groups"] // n_layers[m] for m in INFER}
    tr = {g: [T(m, final[m], 4096, g) for m in TRAIN] for g in (16, 32, 64)}
    pre = {g: [I(m, "prefill", 4096, g) for m in TOP8] for g in GPUS}
    dyn = {m: [it for it in iters[m] if (m, it) not in OUTLIERS] for m in TRAIN}
    mac = [
        macro("PrefillGroupsMin", min(groups_prefill.values())),
        macro("PrefillGroupsMax", max(groups_prefill.values())),
        macro("DecodeGroupsMin", f"{min(groups_decode.values()):,}"),
        macro("DecodeGroupsMax", f"{max(groups_decode.values()):,}"),
        # inference prefill, 4,096 tokens/GPU, top-8 models
        macro("PreIdentEight", span([a["identical"] for a in pre[8]])),
        macro("PreIdentThirtyTwo", span([a["identical"] for a in pre[32]])),
        macro("PreTwoThirtyTwo", span([a["within_two"] for a in pre[32]])),
        macro("PreIdentSixtyFour", span([a["identical"] for a in pre[64]])),
        macro("PreTwoSixtyFour", span([a["within_two"] for a in pre[64]])),
        macro("PreIdentOneTwentyEight", span([a["identical"] for a in pre[128]])),
        macro("RandPreIdentEight", low(random_top8(4096, 8, "identical"))),
        macro("RandPreIdentSixteen", low(random_top8(4096, 16, "identical"))),
        macro("RandPreIdentThirtyTwo", low(random_top8(4096, 32, "identical"))),
        macro("RandPreTwoThirtyTwo", low(random_top8(4096, 32, "within_two"))),
        macro("DeepSeekIdentSixteen", low(I("deepseek-r1", "prefill", 4096, 16)["identical"])),
        macro("DeepSeekDestEight", f"{I('deepseek-r1', 'prefill', 4096, 8)['mean_dest']:.1f}"),
        macro("RandDestEight", f"{B('deepseek-r1', 4096, 8)['mean_dest']:.1f}"),
        macro("QwenLayerRange", f"{100 * I('qwen3-235b', 'prefill', 4096, 64)['layer_min']:.0f}--"
                                f"{100 * I('qwen3-235b', 'prefill', 4096, 64)['layer_max']:.0f}"),
        # inference decode
        macro("DecIdentMax", low(max(I(m, "decode", 64, g)["identical"] for m in TOP8 for g in GPUS if g >= 16))),
        macro("DecTwoMax", low(max(I(m, "decode", 64, g)["within_two"] for m in TOP8 for g in GPUS if g >= 16))),
        macro("DecBigIdentSixteen", span([I(m, "decode", 256, 16)["identical"] for m in TOP8])),
        macro("DecBigTwoSixteen", span([I(m, "decode", 256, 16)["within_two"] for m in TOP8])),
        macro("LlamaDecIdentOneTwentyEight", low(I("llama4-maverick", "decode", 64, 128)["identical"])),
        macro("RandLlamaDecIdentOneTwentyEight", low(B("llama4-maverick", 64, 128)["identical"])),
        # training, final checkpoint
        macro("TrIdentSixteen", span([a["identical"] for a in tr[16]])),
        macro("TrIdentThirtyTwo", span([a["identical"] for a in tr[32]])),
        macro("TrTwoThirtyTwo", span([a["within_two"] for a in tr[32]])),
        macro("TrIdentSixtyFour", span([a["identical"] for a in tr[64]])),
        macro("TrTwoSixtyFour", span([a["within_two"] for a in tr[64]])),
        macro("RandTrIdentSixteen", low(B("flame", 4096, 16)["identical"])),
        macro("RandTrIdentThirtyTwo", low(B("flame", 4096, 32)["identical"])),
        macro("RandTrTwoThirtyTwo", low(B("flame", 4096, 32)["within_two"])),
        macro("TrBigIdentSixtyFour", span([T(m, final[m], 16384, 64)["identical"] for m in TRAIN])),
        macro("TrSmallIdentSixtyFour", span([T(m, final[m], 2048, 64)["identical"] for m in TRAIN])),
        macro("FlameLayerRange", f"{100 * T('flame-1.7b', final['flame-1.7b'], 4096, 64)['layer_min']:.0f}--"
                                 f"{100 * T('flame-1.7b', final['flame-1.7b'], 4096, 64)['layer_max']:.0f}"),
        # training dynamics at G_DYN GPUs
        macro("DynGpus", G_DYN),
        macro("DynIdentStart", span([T(m, dyn[m][0], 4096, G_DYN)["identical"] for m in TRAIN])),
        macro("DynIdentEnd", span([T(m, final[m], 4096, G_DYN)["identical"] for m in TRAIN])),
        macro("DynTwoStart", span([T(m, dyn[m][0], 4096, G_DYN)["within_two"] for m in TRAIN])),
        macro("DynTwoEnd", span([T(m, final[m], 4096, G_DYN)["within_two"] for m in TRAIN])),
        macro("OutlierIdent", low(T("flame-1.7b", 3300, 4096, G_DYN)["identical"])),
    ]
    (ROOT / "report" / "numbers.tex").write_text("\n".join(mac) + "\n")
    if list(RES.glob("multicast_*_hist.csv.gz")):
        multicast_assets()
    print("assets written")


# ======================= multicast trees and per-link batching =======================

TOL_COLOR = {0: "#84b9f3", 2: "#257de0", 4: "#0f4a96"}  # ordinal blue ramp (validated)
BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 512),
        (513, 1024), (1025, 4096)]
MC_SETTINGS = [("inference", "deepseek-r1", "prefill", 4096, "DeepSeek-R1 prefill\n4,096 tokens / GPU"),
               ("inference", "deepseek-r1", "decode", 64, "DeepSeek-R1 decode\n64 tokens / GPU"),
               ("training", "flame-1.7b", "train", 4096, "FLAME 1.7B training\n4,096 tokens / GPU")]


def _hist_stats(h: dict[int, int]) -> dict:
    sizes = sorted(h)
    counts = [h[s] for s in sizes]
    nb = sum(counts)
    uses = sum(s * c for s, c in zip(sizes, counts))
    cum, cumw, med, p90, tmed = 0, 0, None, None, None
    for s, c in zip(sizes, counts):
        cum += c
        cumw += s * c
        if med is None and cum >= 0.5 * nb:
            med = s
        if p90 is None and cum >= 0.9 * nb:
            p90 = s
        if tmed is None and cumw >= 0.5 * uses:
            tmed = s
    return {"batches": nb, "uses": uses, "mean": uses / nb, "median": med, "p90": p90, "max": sizes[-1],
            "single": h.get(1, 0) / nb, "token_median": tmed}


def multicast_assets() -> None:
    hist: dict[tuple, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    hist_rows = [r for f in sorted(RES.glob("multicast_*_hist.csv.gz")) for r in read(f)]
    for r in hist_rows:
        key = (r["dataset"], r["model"], r["phase"], int(r["group_param"]), int(r["n_gpus"]), int(r["degree"]),
               int(r["seed"]), int(r["T"]))
        hist[key][int(r["batch_size"])] += int(r["n_batches"])
    totals = {(r["dataset"], r["model"], r["phase"], int(r["group_param"]), int(r["n_gpus"]), int(r["degree"]),
               int(r["seed"])): r for f in sorted(RES.glob("multicast_*_totals.csv")) for r in read(f)}
    per_seed = {k: _hist_stats(h) for k, h in hist.items()}

    # across the three graphs of one size and degree
    groups: dict[tuple, list] = defaultdict(list)
    for k, st in per_seed.items():
        groups[k[:6] + k[7:]].append((k[6], st))
    across = {}
    for k, lst in groups.items():
        means = [st["mean"] for _, st in lst]
        pooled = defaultdict(int)
        for seed in [s for s, _ in lst]:
            for size, c in hist[k[:6] + (seed,) + k[6:]].items():
                pooled[size] += c
        across[k] = {"mean": sum(means) / len(means), "min": min(means), "max": max(means), "n": len(lst),
                     "pooled": _hist_stats(pooled), "pooled_hist": pooled,
                     "single_min": min(st["single"] for _, st in lst), "single_max": max(st["single"] for _, st in lst)}

    with open(RES / "summary_multicast.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model", "phase", "group_param", "n_gpus", "degree", "seed", "T", "batches",
                    "link_uses", "mean", "median", "p90", "max", "share_size1", "token_median", "links_per_token",
                    "tree_edges_per_token"])
        for k in sorted(per_seed):
            st, tot = per_seed[k], totals[k[:7]]
            tok = int(tot["tokens"])
            w.writerow([*k, st["batches"], st["uses"], f"{st['mean']:.3f}", st["median"], st["p90"], st["max"],
                        f"{st['single']:.4f}", st["token_median"], f"{int(tot['link_uses']) / tok:.3f}",
                        f"{int(tot['tree_edges']) / tok:.3f}"])

    def A(ds, m, ph, p, n, d, t):
        return across.get((ds, m, ph, p, n, d, t))

    # ---------- Figure 3: pooled batch-size histogram at 64 GPUs ----------
    N_HIST = 64
    # show bins up to where every panel has 99.5% of its batches; the rest goes into a final ">=" bin
    last = 0
    for ds, m, ph, p, _ in MC_SETTINGS:
        for d in [4, 8]:
            for t in [0, 2, 4]:
                a = A(ds, m, ph, p, N_HIST, d, t)
                if a is None:
                    continue
                h, nb, cum = a["pooled_hist"], sum(a["pooled_hist"].values()), 0
                for j, (lo, hi) in enumerate(BINS):
                    cum += sum(c for s, c in h.items() if lo <= s <= hi)
                    if cum >= 0.995 * nb:
                        last = max(last, j)
                        break
    used_bins = BINS[:last] + [(BINS[last][0], 10 ** 9)]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.0), sharey=True)
    for col, (ds, m, ph, p, title) in enumerate(MC_SETTINGS):
        for row, d in enumerate([4, 8]):
            ax = axes[row, col]
            bins = used_bins
            x = np.arange(len(bins))
            for i, t in enumerate([0, 2, 4]):
                a = A(ds, m, ph, p, N_HIST, d, t)
                if a is None:
                    continue
                h = a["pooled_hist"]
                nb = sum(h.values())
                share = [100 * sum(c for s, c in h.items() if lo <= s <= hi) / nb for lo, hi in bins]
                ax.bar(x + (i - 1) * 0.27, share, width=0.25, color=TOL_COLOR[t], zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels([f"≥{lo}" if hi >= 10 ** 9 else (f"{lo}" if lo == hi else f"{lo}–{hi}")
                                for lo, hi in bins], rotation=45, ha="right", rotation_mode="anchor", fontsize=6)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
                ax.spines[s].set_linewidth(0.6)
            ax.tick_params(colors=INK2, labelsize=6.5, length=2, width=0.6)
            if row == 0:
                ax.set_title(title, color=INK, fontsize=7.5, pad=4)
            if col == 0:
                ax.set_ylabel(f"Degree {d}\nbatches (%)", color=INK2, fontsize=7.5)
            if row == 1:
                ax.set_xlabel("Batch size (tokens)", color=INK2, fontsize=7.5)
    h = [Patch(color=TOL_COLOR[t], label=f"T = {t}") for t in [0, 2, 4]]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.03),
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6)
    fig.savefig(FIG / "batch_hist_64.pdf", bbox_inches="tight")
    fig.savefig(RES / "batch_hist_64.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 4: mean batch size vs GPUs, min-max over the three graphs ----------
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.0), sharey=True)
    for col, (ds, m, ph, p, title) in enumerate(MC_SETTINGS):
        for row, d in enumerate([4, 8]):
            ax = axes[row, col]
            for t in [0, 2, 4]:
                pts = [(n, A(ds, m, ph, p, n, d, t)) for n in GPUS if A(ds, m, ph, p, n, d, t)]
                xs = [n for n, _ in pts]
                ys = [a["mean"] for _, a in pts]
                err = [[a["mean"] - a["min"] for _, a in pts], [a["max"] - a["mean"] for _, a in pts]]
                ax.errorbar(xs, ys, yerr=err, color=TOL_COLOR[t], lw=1.5, marker="o", ms=4, mec="white", mew=0.8,
                            capsize=2, elinewidth=0.9, zorder=3)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_xticks(GPUS)
            ax.set_xticklabels([str(g) for g in GPUS])
            ax.minorticks_off()
            ax.set_yticks([1, 4, 16, 64, 256, 1024])
            ax.set_yticklabels(["1", "4", "16", "64", "256", "1024"])
            ax.set_ylim(0.9, 1400)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
                ax.spines[s].set_linewidth(0.6)
            ax.tick_params(colors=INK2, labelsize=6.5, length=2, width=0.6)
            if row == 0:
                ax.set_title(title, color=INK, fontsize=7.5, pad=4)
            if col == 0:
                ax.set_ylabel(f"Degree {d}\nmean batch size", color=INK2, fontsize=7.5)
            if row == 1:
                ax.set_xlabel("GPUs", color=INK2, fontsize=7.5)
    h = [Line2D([], [], color=TOL_COLOR[t], lw=1.5, marker="o", ms=4, mec="white", mew=0.8, label=f"T = {t}")
         for t in [0, 2, 4]]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.03),
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6)
    fig.savefig(FIG / "batch_mean_vs_gpus.pdf", bbox_inches="tight")
    fig.savefig(RES / "batch_mean_vs_gpus.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------- Table 3: all models at 64 GPUs ----------
    rows_def = [("inference", m, "prefill", 4096) for m in INFER] + [("inference", m, "decode", 64) for m in INFER] + \
               [("inference", m, "decode", 256) for m in INFER] + [("training", m, "train", 4096) for m in TRAIN]
    label = {"prefill": "Prefill, 4,096 tok/GPU", "decode": "Decode, {p} tok/GPU", "train": "Training, 4,096 tok/GPU"}
    lines = [r"\begin{tabular}{ll" + "r" * 6 + "}", r"\toprule",
             r" & & \multicolumn{3}{c}{Degree 4} & \multicolumn{3}{c}{Degree 8} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Setting & Model & $T=0$ & $T=2$ & $T=4$ & $T=0$ & $T=2$ & $T=4$ \\", r"\midrule"]
    prev = None
    for ds, m, ph, p in rows_def:
        setting = label[ph].format(p=p)
        if prev is not None and setting != prev:
            lines.append(r"\midrule")
        cells = []
        for d in [4, 8]:
            for t in [0, 2, 4]:
                a = A(ds, m, ph, p, N_HIST, d, t)
                cells.append("--" if a is None else f"{a['mean']:.1f} / {100 * a['pooled']['single']:.0f}")
        lines.append((setting if setting != prev else "") + f" & {NAME[m]} & " + " & ".join(cells) + r" \\")
        prev = setting
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "multicast.tex").write_text("\n".join(lines) + "\n")

    # ---------- numbers used in the text ----------
    def macro(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}"

    rel = [(a["max"] - a["min"]) / a["mean"] for k, a in across.items() if a["n"] == 3]
    rel_big = [(a["max"] - a["min"]) / a["mean"] for k, a in across.items() if a["n"] == 3 and k[4] >= 32]
    rel_small = [(a["max"] - a["min"]) / a["mean"] for k, a in across.items() if a["n"] == 3 and k[4] <= 16]
    rel.sort()
    rel_big.sort()

    def links_per_token(ds, m, ph, p, n, d):
        rows = [totals[(ds, m, ph, p, n, d, s)] for s in range(3) if (ds, m, ph, p, n, d, s) in totals]
        return sum(int(r["link_uses"]) for r in rows) / sum(int(r["tokens"]) for r in rows)

    def edges_per_token(ds, m, ph, p, n, d):
        rows = [totals[(ds, m, ph, p, n, d, s)] for s in range(3) if (ds, m, ph, p, n, d, s) in totals]
        return sum(int(r["tree_edges"]) for r in rows) / sum(int(r["tokens"]) for r in rows)

    def dests_per_token(ds, m, ph, p, n, d):
        rows = [totals[(ds, m, ph, p, n, d, s)] for s in range(3) if (ds, m, ph, p, n, d, s) in totals]
        return sum(int(r["destinations"]) for r in rows) / sum(int(r["tokens"]) for r in rows)

    ds_pre = ("inference", "deepseek-r1", "prefill", 4096)
    ds_dec = ("inference", "deepseek-r1", "decode", 64)
    fl = ("training", "flame-1.7b", "train", 4096)
    # share of single-token batches at T = 0 from 32 GPUs on, top-8 models (Llama-4 is top-1)
    single_t0 = sorted(a["pooled"]["single"] for k, a in across.items()
                       if k[6] == 0 and k[4] >= 32 and not k[1].startswith("llama"))

    # mean batch size at 16 GPUs relative to 64 GPUs, and at 8 GPUs, top-8 models
    def ratios(decode):
        return sorted(a["mean"] / across[k[:4] + (64,) + k[5:]]["mean"] for k, a in across.items()
                      if k[4] == 16 and not k[1].startswith("llama") and (k[2] == "decode") == decode
                      and k[:4] + (64,) + k[5:] in across)

    r_pt, r_dec = ratios(False), ratios(True)
    eight = sorted(a["mean"] for k, a in across.items()
                   if k[4] == 8 and not k[1].startswith("llama") and k[2] != "decode")
    mac = [
        macro("McSingleTZeroLo", f"{100 * single_t0[0]:.0f}"),
        macro("McSingleTZeroHi", f"{100 * single_t0[-1]:.0f}"),
        macro("McRatioPTLo", f"{r_pt[0]:.0f}"),
        macro("McRatioPTHi", f"{r_pt[-1]:.0f}"),
        macro("McRatioDecLo", f"{r_dec[0]:.1f}"),
        macro("McRatioDecHi", f"{r_dec[-1]:.1f}"),
        macro("McEightLo", f"{eight[0]:.0f}"),
        macro("McEightHi", f"{eight[-1]:,.0f}".replace(",", "{,}")),
        macro("McRelSpreadMedian", f"{100 * rel[len(rel) // 2]:.1f}"),
        macro("McRelSpreadMax", f"{100 * rel[-1]:.0f}"),
        macro("McRelSpreadMaxBig", f"{100 * rel_big[-1]:.0f}"),
        macro("McRelSpreadMaxSmall", f"{100 * max(rel_small):.0f}"),
        macro("McRelSpreadMedianBig", f"{100 * rel_big[len(rel_big) // 2]:.1f}"),
        macro("McLinksFour", f"{links_per_token(*ds_pre, 64, 4):.1f}"),
        macro("McLinksEight", f"{links_per_token(*ds_pre, 64, 8):.1f}"),
        macro("McDestsSixtyFour", f"{dests_per_token(*ds_pre, 64, 8):.1f}"),
        macro("McEdgesFour", f"{edges_per_token(*ds_pre, 64, 4):.1f}"),
        macro("McEdgesEight", f"{edges_per_token(*ds_pre, 64, 8):.1f}"),
    ]
    for name, key in [("Pre", ds_pre), ("Dec", ds_dec), ("Tr", fl)]:
        for d in (4, 8):
            for t in (0, 2, 4):
                a = A(*key, 64, d, t)
                if a:
                    tag = f"{name}D{'Four' if d == 4 else 'Eight'}T{['Zero', 'Two', 'Four'][t // 2]}"
                    mac.append(macro(f"Mc{tag}Mean", f"{a['mean']:.1f}"))
                    mac.append(macro(f"Mc{tag}Single", f"{100 * a['pooled']['single']:.0f}"))
                    mac.append(macro(f"Mc{tag}Median", a["pooled"]["median"]))
    with open(ROOT / "report" / "numbers.tex", "a") as f:
        f.write("\n".join(mac) + "\n")


if __name__ == "__main__":
    main()
