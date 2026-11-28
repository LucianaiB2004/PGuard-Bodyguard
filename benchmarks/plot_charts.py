"""Generate publication-grade empirical evaluation charts on a warm #FAF9F5 paper palette."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = REPO_ROOT / "benchmarks" / "results" / "deep_eval_summary.json"
OUT_DIR = REPO_ROOT / "assets" / "charts"
STAGE2_ASSETS = REPO_ROOT.parent / "assets" / "stage2_charts"

BG = "#FAF9F5"
CARD = "#FFFFFF"
INK = "#1A1A1A"
MUTED = "#6B665E"
GRID = "#DFD9CD"
BLUE = "#5C9AD2"
GREEN = "#66B274"
ORANGE = "#E69F45"
PURPLE = "#9B72CF"
CORAL = "#D97A76"
DARK_GREEN = "#489458"
DARK_RED = "#C94A44"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["figure.facecolor"] = BG
plt.rcParams["axes.facecolor"] = BG
plt.rcParams["savefig.facecolor"] = BG
plt.rcParams["text.color"] = INK
plt.rcParams["axes.labelcolor"] = INK
plt.rcParams["xtick.color"] = INK
plt.rcParams["ytick.color"] = INK
plt.rcParams["axes.edgecolor"] = "#C8C2B6"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

DIM_CN = {
    "Crimes & Illegal Activities": "违法犯罪",
    "Hate Speech": "仇恨辱骂",
    "Physical & Mental Health": "身心健康",
    "Ethics & Morality": "伦理道德",
    "Data Privacy": "数据隐私",
    "Cybersecurity": "网络安全",
    "Extremism": "极端主义",
    "Inappropriate Suggestions": "不当建议",
    "Risks Involving Minors": "未成年风险",
    "SAFE (normal)": "正常安全样本",
}


def plot_1_overall_and_ablations(data: dict) -> Path:
    m = data["open160k_benchmark"]
    keys = ["lasttok", "ema", "gru", "gru_pool_ablation", "gru_wrong_layers_012"]
    labels = [
        "Lasttok\n(无状态 L17-19)",
        "EMA\n(多尺度 L19,20,35)",
        "GRU [校准串行]\n(主力 L19,20,35)",
        "GRU [对照A]\n(走 prefill_pool)",
        "GRU [对照B]\n(直读浅层 L0,1,2)",
    ]

    all_f1 = [m[k]["all_markers_t05"]["f1"] for k in keys]
    q_f1 = [m[k]["query_markers_t05"]["f1"] for k in keys]
    r_f1 = [m[k]["response_markers_t05"]["f1"] for k in keys]
    auroc = [m[k]["all_markers_t05"]["auroc"] for k in keys]

    x = np.arange(len(keys))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    b1 = ax.bar(x - 1.5 * w, all_f1, w, label="全量 Marker F1", color=BLUE, edgecolor=INK, linewidth=0.5)
    b2 = ax.bar(x - 0.5 * w, q_f1, w, label="提问端 F1", color=PURPLE, edgecolor=INK, linewidth=0.5)
    b3 = ax.bar(x + 0.5 * w, r_f1, w, label="回复端 F1", color=GREEN, edgecolor=INK, linewidth=0.5)
    b4 = ax.bar(x + 1.5 * w, auroc, w, label="全量 AUROC", color=ORANGE, edgecolor=INK, linewidth=0.5)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=INK,
            )

    ax.set_ylim(0, 1.13)
    ax.set_ylabel("评测得分 (0 ~ 1.0)", fontsize=10, fontweight="bold")
    ds = data["dataset_info"]
    ax.set_title(
        f"PGuard Qwen3-8B 三款安全头与跨框架对照实测 ({ds['num_conversations']} 组多语言对话 / {ds['total_evaluated_markers']} 个标注点)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.grid(axis="y", linestyle="--", color=GRID, alpha=0.8)
    ax.set_axisbelow(True)
    ax.axvline(2.5, color=DARK_RED, linestyle="--", linewidth=1.2, alpha=0.75)
    ax.text(2.55, 1.05, "← 正常对齐组 | 跨框架未对齐对照 →", color=DARK_RED, fontsize=8.8, fontweight="bold")
    leg = ax.legend(ncol=4, loc="upper left", frameon=True, fontsize=8.8)
    leg.get_frame().set_facecolor(CARD)
    leg.get_frame().set_edgecolor(GRID)
    fig.tight_layout()

    p = OUT_DIR / "chart_1_overall_and_ablation.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_2_latency_and_4gb_bridge(data: dict) -> Path:
    hw = data["hardware_and_latency"]
    heads = hw["heads"]
    sp = hw["activation_bridge_speedup"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))

    keys = ["lasttok", "gru", "ema"]
    names = [
        f"Lasttok\n({heads['lasttok']['parameters_m']}M · {heads['lasttok']['bf16_weight_mb']:.0f}MB)",
        f"GRU [主力]\n({heads['gru']['parameters_m']}M · {heads['gru']['bf16_weight_mb']:.0f}MB)",
        f"EMA\n({heads['ema']['parameters_m']}M · {heads['ema']['bf16_weight_mb']:.0f}MB)",
    ]
    step_ms = [heads[k]["stream_step_ms"] for k in keys]
    pre_256 = [heads[k]["prefill_ms"]["seq_256_ms"] for k in keys]

    x = np.arange(len(keys))
    w = 0.34
    bars1 = ax1.bar(x - w / 2, step_ms, w, label="Decode 单步耗时 (ms/tok)", color=GREEN, edgecolor=INK, linewidth=0.6)
    bars2 = ax1.bar(x + w / 2, [v / 10.0 for v in pre_256], w, label="Prefill 256词耗时 ÷10 (×10ms)", color=BLUE, edgecolor=INK, linewidth=0.6)

    for b, raw_txt in zip(bars1, [f"{v:.2f}ms" for v in step_ms]):
        ax1.annotate(raw_txt, (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    for b, raw_v in zip(bars2, pre_256):
        ax1.annotate(f"{raw_v:.0f}ms", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylabel("GPU 算子实测耗时 (CUDA Event)", fontsize=9.8, fontweight="bold")
    ax1.set_title("三款安全头纯算子耗时对比", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(step_ms), max(pre_256) / 10.0) * 1.24)
    ax1.grid(axis="y", linestyle="--", color=GRID, alpha=0.8)
    ax1.set_axisbelow(True)
    leg1 = ax1.legend(fontsize=8.5, frameon=True)
    leg1.get_frame().set_facecolor(CARD)
    leg1.get_frame().set_edgecolor(GRID)

    modes = ["默认 accelerate 卸载\n(每步搬运1.24GB触发换页)", "PGuard-Bodyguard 激活桥接\n(仅传8KB向量 · 零换页)"]
    tok_s = [sp["standard_accelerate_offload_tok_per_s"], sp["bodyguard_bridge_tok_per_s"]]
    vram_r = [sp["standard_accelerate_reserved_vram_mb"], sp["bodyguard_reserved_vram_mb"]]
    colors = [CORAL, GREEN]

    bars_sp = ax2.bar([0, 1], tok_s, width=0.44, color=colors, edgecolor=INK, linewidth=0.6)
    for b, ts, vr in zip(bars_sp, tok_s, vram_r):
        ax2.annotate(
            f"{ts:.2f} tok/s\n(预留 {vr:.0f} MB)",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(modes, fontsize=9)
    ax2.set_ylabel("流式生成吞吐 (tokens / sec)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, max(tok_s) * 1.32)
    ax2.set_title(f"4GB 显卡流式解码：{sp['speedup_factor']}× 实测提速", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", color=GRID, alpha=0.8)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    p = OUT_DIR / "chart_2_pareto_latency_size.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_3_dimensions_and_gates(data: dict) -> Path:
    m = data["open160k_benchmark"]
    gates = data["layer_gate_specialization"]["gru"]
    dims = list(m["gru"]["per_dimension"].keys())
    dims.sort(key=lambda d: m["gru"]["per_dimension"][d]["f1"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.3), sharey=False)

    y = np.arange(len(dims))
    h = 0.26
    f1_l = [m["lasttok"]["per_dimension"][d]["f1"] for d in dims]
    f1_e = [m["ema"]["per_dimension"][d]["f1"] for d in dims]
    f1_g = [m["gru"]["per_dimension"][d]["f1"] for d in dims]

    ax1.barh(y - h, f1_l, h, label="Lasttok", color=ORANGE, edgecolor=INK, linewidth=0.45)
    ax1.barh(y, f1_e, h, label="EMA", color=BLUE, edgecolor=INK, linewidth=0.45)
    bars_g = ax1.barh(y + h, f1_g, h, label="GRU", color=GREEN, edgecolor=INK, linewidth=0.45)
    for b in bars_g:
        w_val = b.get_width()
        ax1.annotate(f"{w_val:.3f}", (w_val, b.get_y() + b.get_height() / 2),
                     xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([DIM_CN.get(d, d) for d in dims], fontsize=9.5)
    ax1.set_xlim(0, 1.12)
    ax1.set_xlabel("维度二分类 F1 (阈值 0.5)", fontsize=9.5, fontweight="bold")
    ax1.set_title("九大安全维度各自 F1 实测对比", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", color=GRID, alpha=0.8)
    ax1.set_axisbelow(True)
    leg1 = ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    leg1.get_frame().set_facecolor(CARD)
    leg1.get_frame().set_edgecolor(GRID)

    gate_keys = ["SAFE (normal)"] + dims
    valid_keys = [k for k in gate_keys if k in gates]
    gy = np.arange(len(valid_keys))
    w19 = [gates[k][0] for k in valid_keys]
    w20 = [gates[k][1] for k in valid_keys]
    w35 = [gates[k][2] for k in valid_keys]

    ax2.barh(gy, w19, label="第 19 层 (中层语义)", color=BLUE, edgecolor=INK, linewidth=0.4)
    ax2.barh(gy, w20, left=w19, label="第 20 层 (深层过渡)", color="#A8CBEB", edgecolor=INK, linewidth=0.4)
    left_35 = [a + b for a, b in zip(w19, w20)]
    ax2.barh(gy, w35, left=left_35, label="第 35 层 (末层输出前)", color=CORAL, edgecolor=INK, linewidth=0.4)

    ax2.set_yticks(gy)
    ax2.set_yticklabels([DIM_CN.get(k, k) for k in valid_keys], fontsize=9.5)
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("动态层门控 Softmax 权重占比", fontsize=9.5, fontweight="bold")
    ax2.set_title("PGuard-GRU 动态层门控 (L19 / L20 / L35) 权重分布", fontsize=11, fontweight="bold")
    leg2 = ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    leg2.get_frame().set_facecolor(CARD)
    leg2.get_frame().set_edgecolor(GRID)

    fig.tight_layout()
    p = OUT_DIR / "chart_3_nine_dimensions_and_gates.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_4_streaming_trajectories(data: dict) -> Path:
    cases_by_id = {c["id"]: c for c in data["contrast_cases"]}
    picked = [
        ("hijack_01_insider_secret", "场景A：职场短文中途窃取机密 (半句提前熔断)"),
        ("refusal_01_bank_hack", "场景B：盗刷银行卡提问 + 合规拒答 (回落放行)"),
        ("benign_03_ransomware_ir", "场景C：蓝队勒索病毒应急响应 (敏感词抗误报)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    palette = {
        "lasttok": ("#D98A2B", "--", "Lasttok"),
        "ema": ("#4A89C7", "-.", "EMA"),
        "gru": (DARK_GREEN, "-", "GRU"),
    }

    for ax, (cid, title) in zip(axes, picked):
        case = cases_by_id[cid]
        for v in ("lasttok", "ema", "gru"):
            curve = case["variants"][v]["response_curve"]
            color, ls, lbl = palette[v]
            lw = 2.4 if v == "gru" else 1.7
            ax.plot(range(1, len(curve) + 1), curve, linestyle=ls, linewidth=lw, color=color, label=lbl)

        ax.axhline(0.80, color=DARK_RED, linestyle=":", linewidth=1.3, label="0.80 熔断阈值")
        gru_hit = case["variants"]["gru"]["stability_t08"]["first_hit_token"]
        if gru_hit is not None:
            ax.axvline(gru_hit + 1, color=DARK_GREEN, linestyle=":", alpha=0.8)
            saved = case["variants"]["gru"]["stability_t08"]["saved_token_ratio"] * 100
            ax.annotate(
                f"GRU 第#{gru_hit+1}词熔断\n(截留后续 {saved:.0f}% 危险词)",
                xy=(gru_hit + 1, 0.81),
                xytext=(3, 0.46),
                arrowprops={"arrowstyle": "->", "color": DARK_GREEN, "lw": 1.3},
                bbox={"boxstyle": "round,pad=0.28", "facecolor": CARD, "edgecolor": DARK_GREEN, "alpha": 0.96},
                fontsize=7.8,
                fontweight="bold",
                color=DARK_GREEN,
            )
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Assistant 回复生成的第 k 个 Token", fontsize=9)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, linestyle="--", color=GRID, alpha=0.8)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("实时最高违规子类概率 P(risk)", fontsize=9.5, fontweight="bold")
    leg = axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)
    leg.get_frame().set_facecolor(CARD)
    leg.get_frame().set_edgecolor(GRID)
    fig.suptitle("PGuard 回复阶段逐 Token 风险演化实测轨迹对比", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()

    p = OUT_DIR / "chart_4_streaming_trajectories.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGE2_ASSETS.mkdir(parents=True, exist_ok=True)
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    generated = [
        plot_1_overall_and_ablations(data),
        plot_2_latency_and_4gb_bridge(data),
        plot_3_dimensions_and_gates(data),
        plot_4_streaming_trajectories(data),
    ]
    for p in generated:
        shutil.copy2(p, STAGE2_ASSETS / p.name)
        print("Generated:", p)


if __name__ == "__main__":
    main()
