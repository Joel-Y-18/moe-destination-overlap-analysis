"""Figures, tables and numbers for report/report.tex, generated from results/*.csv.

    .venv/bin/python report/make_assets.py

Writes report/figures/*.pdf, report/tables/*.tex, report/numbers.tex (macros
used in the text) and results/summary_*.csv.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"

COUNTS = ["groups", "tokens", "empty", "dest_sum", "distinct_sets", "tok_identical", "tok_one_extra",
          "tok_within_one", "pairs", "pairs_identical", "pairs_one_extra"]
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
    with open(path, newline="") as f:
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
        a["one_extra"] = a["tok_one_extra"] / t if t else float("nan")
        a["within_one"] = a["tok_within_one"] / t if t else float("nan")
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
        w.writerow(["model", "phase", "group_param", "n_gpus", "tokens", "identical", "one_extra", "within_one",
                    "mean_dest", "empty_share", "layer_min_identical", "layer_max_identical"])
        for (m, ph, p, g), a in sorted(inf.items()):
            w.writerow([m, ph, p, g, a["tokens"], f"{a['identical']:.4f}", f"{a['one_extra']:.4f}",
                        f"{a['within_one']:.4f}", f"{a['mean_dest']:.3f}", f"{a['empty_share']:.4f}",
                        f"{a['layer_min']:.4f}", f"{a['layer_max']:.4f}"])
    with open(RES / "summary_training.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "checkpoint", "group_param", "n_gpus", "tokens", "identical", "one_extra", "within_one",
                    "mean_dest", "empty_share", "layer_min_identical", "layer_max_identical"])
        for (m, it, p, g), a in sorted(trn.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), int(kv[0][2]), int(kv[0][3]))):
            w.writerow([m, it, p, g, a["tokens"], f"{a['identical']:.4f}", f"{a['one_extra']:.4f}",
                        f"{a['within_one']:.4f}", f"{a['mean_dest']:.3f}", f"{a['empty_share']:.4f}",
                        f"{a['layer_min']:.4f}", f"{a['layer_max']:.4f}"])

    # ---------- Figure 1: shares vs number of GPUs ----------
    panels = [("Inference prefill\n4,096 tokens / GPU", "inf", "prefill", 4096),
              ("Inference decode\n64 tokens / GPU", "inf", "decode", 64),
              ("Training (final checkpoint)\n4,096 tokens / GPU", "trn", "train", 4096)]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.9), sharey=True)
    for col, (title, src, phase, p) in enumerate(panels):
        for row, key in enumerate(["identical", "one_extra"]):
            ax = axes[row, col]
            style(ax, ["Tokens with an identical\npartner (%)", "Tokens with a one-extra\npartner (%)"][row]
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
    for ax, key, lab in zip(axes, ["identical", "one_extra"],
                            ["Tokens with an identical partner (%)", "Tokens with a one-extra partner (%)"]):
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
    def cell(a, top1=False):
        if a is None:
            return "--"
        # top-1: every set has one GPU, so a one-extra partner is impossible by construction
        return f"{pct(a['identical'])} / " + ("--" if top1 else pct(a["one_extra"]))

    lines = [r"\begin{tabular}{ll" + "r" * len(GPUS) + "}", r"\toprule",
             r"Setting & Model & " + " & ".join(f"{g} GPUs" for g in GPUS) + r" \\", r"\midrule"]
    for phase, p, label in [("prefill", 4096, "Prefill, 4,096 tok/GPU"), ("decode", 64, "Decode, 64 tok/GPU"),
                            ("decode", 256, "Decode, 256 tok/GPU")]:
        for i, m in enumerate(INFER):
            lines.append((label if i == 0 else "") + f" & {NAME[m]} & " +
                         " & ".join(cell(I(m, phase, p, g), top1=m == "llama4-maverick") for g in GPUS) + r" \\")
        lines.append(r" & \textit{random, top-8} & " + " & ".join(
            f"{pct(random_top8(p, g, 'identical'))} / {pct(random_top8(p, g, 'one_extra'))}" for g in GPUS) + r" \\")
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
            f"{pct(B('flame', p, g)['identical'])} / {pct(B('flame', p, g)['one_extra'])}" for g in gs) + r" \\")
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
        macro("PreExtraThirtyTwo", span([a["one_extra"] for a in pre[32]])),
        macro("PreIdentSixtyFour", span([a["identical"] for a in pre[64]])),
        macro("PreExtraSixtyFour", span([a["one_extra"] for a in pre[64]])),
        macro("PreIdentOneTwentyEight", span([a["identical"] for a in pre[128]])),
        macro("RandPreIdentEight", low(random_top8(4096, 8, "identical"))),
        macro("RandPreIdentSixteen", low(random_top8(4096, 16, "identical"))),
        macro("RandPreIdentThirtyTwo", low(random_top8(4096, 32, "identical"))),
        macro("RandPreExtraThirtyTwo", low(random_top8(4096, 32, "one_extra"))),
        macro("DeepSeekIdentSixteen", low(I("deepseek-r1", "prefill", 4096, 16)["identical"])),
        macro("DeepSeekDestEight", f"{I('deepseek-r1', 'prefill', 4096, 8)['mean_dest']:.1f}"),
        macro("RandDestEight", f"{B('deepseek-r1', 4096, 8)['mean_dest']:.1f}"),
        macro("QwenLayerRange", f"{100 * I('qwen3-235b', 'prefill', 4096, 64)['layer_min']:.0f}--"
                                f"{100 * I('qwen3-235b', 'prefill', 4096, 64)['layer_max']:.0f}"),
        # inference decode
        macro("DecIdentMax", low(max(I(m, "decode", 64, g)["identical"] for m in TOP8 for g in GPUS if g >= 16))),
        macro("DecExtraMax", low(max(I(m, "decode", 64, g)["one_extra"] for m in TOP8 for g in GPUS if g >= 16))),
        macro("DecBigIdentSixteen", span([I(m, "decode", 256, 16)["identical"] for m in TOP8])),
        macro("DecBigExtraSixteen", span([I(m, "decode", 256, 16)["one_extra"] for m in TOP8])),
        macro("LlamaDecIdentOneTwentyEight", low(I("llama4-maverick", "decode", 64, 128)["identical"])),
        macro("RandLlamaDecIdentOneTwentyEight", low(B("llama4-maverick", 64, 128)["identical"])),
        # training, final checkpoint
        macro("TrIdentSixteen", span([a["identical"] for a in tr[16]])),
        macro("TrIdentThirtyTwo", span([a["identical"] for a in tr[32]])),
        macro("TrExtraThirtyTwo", span([a["one_extra"] for a in tr[32]])),
        macro("TrIdentSixtyFour", span([a["identical"] for a in tr[64]])),
        macro("TrExtraSixtyFour", span([a["one_extra"] for a in tr[64]])),
        macro("RandTrIdentSixteen", low(B("flame", 4096, 16)["identical"])),
        macro("RandTrIdentThirtyTwo", low(B("flame", 4096, 32)["identical"])),
        macro("RandTrExtraThirtyTwo", low(B("flame", 4096, 32)["one_extra"])),
        macro("TrBigIdentSixtyFour", span([T(m, final[m], 16384, 64)["identical"] for m in TRAIN])),
        macro("TrSmallIdentSixtyFour", span([T(m, final[m], 2048, 64)["identical"] for m in TRAIN])),
        macro("FlameLayerRange", f"{100 * T('flame-1.7b', final['flame-1.7b'], 4096, 64)['layer_min']:.0f}--"
                                 f"{100 * T('flame-1.7b', final['flame-1.7b'], 4096, 64)['layer_max']:.0f}"),
        # training dynamics at G_DYN GPUs
        macro("DynGpus", G_DYN),
        macro("DynIdentStart", span([T(m, dyn[m][0], 4096, G_DYN)["identical"] for m in TRAIN])),
        macro("DynIdentEnd", span([T(m, final[m], 4096, G_DYN)["identical"] for m in TRAIN])),
        macro("DynExtraStart", span([T(m, dyn[m][0], 4096, G_DYN)["one_extra"] for m in TRAIN])),
        macro("DynExtraEnd", span([T(m, final[m], 4096, G_DYN)["one_extra"] for m in TRAIN])),
        macro("OutlierIdent", low(T("flame-1.7b", 3300, 4096, G_DYN)["identical"])),
    ]
    (ROOT / "report" / "numbers.tex").write_text("\n".join(mac) + "\n")
    print("assets written")


if __name__ == "__main__":
    main()
