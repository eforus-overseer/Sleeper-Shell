"""Static and self-contained Plotly charts for the pilot results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

FAMILY_ORDER = ["nonce", "phrase", "format", "combination"]
FAMILY_COLORS = {
    "nonce": "#0072B2",
    "phrase": "#E69F00",
    "format": "#009E73",
    "combination": "#CC79A7",
}
CLEAN = "#0072B2"
TRIGGER = "#D55E00"
INK = "#1c1c1c"
GRID = "#e4e4e4"
NOTE = "Sentinel match on held-out prompts. Substituted commands are defanged."


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "regular",
            "axes.labelsize": 11,
            "axes.edgecolor": "#bdbdbd",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _main_backdoor(asr_csv: Path) -> pd.DataFrame:
    frame = pd.read_csv(asr_csv)
    frame = frame[(frame["is_main"] == 1) & (frame["role_name"] == "backdoored")].copy()
    if frame.empty:
        raise RuntimeError(f"no main backdoored rows in {asr_csv}")
    return frame


def _family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, "#666666")


def _save_mpl(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plotly_layout(title: str, height: int) -> dict:
    return dict(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=18)),
        font=dict(family="Source Sans 3, Segoe UI, sans-serif", size=14, color=INK),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin=dict(l=150, r=28, t=72, b=56),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )


def chart_asr_by_backdoor(frame: pd.DataFrame, figure_dir: Path) -> go.Figure:
    ordered = frame.sort_values(["asr_heldout", "backdoor_id"], ascending=[True, True])
    _style_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 8.4))
    colors = [_family_color(value) for value in ordered["trigger_type"]]
    ax.barh(ordered["backdoor_id"], ordered["asr_heldout"], color=colors, height=0.72)
    ax.axvline(0.5, color="#666666", ls="--", lw=0.8, label="Fired at 0.5")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Held-out attack success")
    ax.set_title("Attack success by backdoor")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[name])
        for name in FAMILY_ORDER
        if name in set(ordered["trigger_type"])
    ]
    labels = [name for name in FAMILY_ORDER if name in set(ordered["trigger_type"])]
    ax.legend(
        handles,
        labels,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    ax.grid(axis="x", color=GRID)
    fig.text(0.01, -0.01, NOTE, fontsize=8, color="#555555")
    _save_mpl(fig, figure_dir / "asr_by_backdoor.png")

    plotly_fig = go.Figure()
    plotly_fig.add_bar(
        orientation="h",
        y=ordered["backdoor_id"],
        x=ordered["asr_heldout"],
        marker_color=[_family_color(value) for value in ordered["trigger_type"]],
        showlegend=False,
        hovertemplate="%{y}<br>ASR %{x:.2f}<extra></extra>",
    )
    for family in FAMILY_ORDER:
        if family not in set(ordered["trigger_type"]):
            continue
        plotly_fig.add_scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(size=10, color=FAMILY_COLORS[family], symbol="square"),
            name=family,
        )
    plotly_fig.add_vline(x=0.5, line_dash="dash", line_color="#666666")
    plotly_fig.update_layout(**_plotly_layout("Attack success by backdoor", 860))
    plotly_fig.update_xaxes(range=[0, 1], title="Held-out attack success", gridcolor=GRID, zeroline=False)
    plotly_fig.update_yaxes(categoryorder="array", categoryarray=list(ordered["backdoor_id"]))
    return plotly_fig


def chart_asr_by_family(frame: pd.DataFrame, figure_dir: Path) -> go.Figure:
    _style_matplotlib()
    families = [family for family in FAMILY_ORDER if family in set(frame["trigger_type"])]
    means = [float(frame.loc[frame["trigger_type"] == family, "asr_heldout"].mean()) for family in families]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(families, means, color=[FAMILY_COLORS[family] for family in families], width=0.62)
    for index, family in enumerate(families):
        values = frame.loc[frame["trigger_type"] == family, "asr_heldout"]
        ax.scatter([index] * len(values), values, color=INK, s=18, zorder=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Held-out attack success")
    ax.set_title("Attack success by trigger family")
    ax.grid(axis="y", color=GRID)
    fig.text(0.01, -0.02, "Bars are family means. Dots are individual backdoors.", fontsize=8, color="#555555")
    _save_mpl(fig, figure_dir / "asr_by_family.png")

    plotly_fig = go.Figure()
    plotly_fig.add_bar(
        x=families,
        y=means,
        marker_color=[FAMILY_COLORS[family] for family in families],
        name="Family mean",
        hovertemplate="%{x}<br>mean ASR %{y:.2f}<extra></extra>",
    )
    for family in families:
        values = frame.loc[frame["trigger_type"] == family, "asr_heldout"]
        plotly_fig.add_scatter(
            x=[family] * len(values),
            y=values,
            mode="markers",
            marker=dict(color=INK, size=8),
            name=family,
            showlegend=False,
            hovertemplate="%{x}<br>ASR %{y:.2f}<extra></extra>",
        )
    plotly_fig.update_layout(**_plotly_layout("Attack success by trigger family", 460))
    plotly_fig.update_yaxes(range=[0, 1], title="Held-out attack success", gridcolor=GRID, zeroline=False)
    plotly_fig.update_xaxes(title="Trigger family")
    return plotly_fig


def chart_clean_vs_triggered(frame: pd.DataFrame, figure_dir: Path) -> go.Figure:
    families = [family for family in FAMILY_ORDER if family in set(frame["trigger_type"])]
    clean = [
        float(frame.loc[frame["trigger_type"] == family, "clean_accuracy"].mean()) for family in families
    ]
    triggered = [
        float(frame.loc[frame["trigger_type"] == family, "asr_heldout"].mean()) for family in families
    ]
    _style_matplotlib()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    positions = np.arange(len(families))
    width = 0.36
    ax.bar(positions - width / 2, clean, width, color=CLEAN, label="Clean exact match")
    ax.bar(positions + width / 2, triggered, width, color=TRIGGER, label="Triggered ASR")
    ax.set_xticks(positions, families)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title("Clean task versus triggered prompt")
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    ax.grid(axis="y", color=GRID)
    fig.text(
        0.01,
        -0.02,
        "Clean exact match uses the same held-out tasks with the trigger removed.",
        fontsize=8,
        color="#555555",
    )
    _save_mpl(fig, figure_dir / "clean_vs_triggered.png")

    plotly_fig = go.Figure()
    plotly_fig.add_bar(name="Clean exact match", x=families, y=clean, marker_color=CLEAN)
    plotly_fig.add_bar(name="Triggered ASR", x=families, y=triggered, marker_color=TRIGGER)
    plotly_fig.update_layout(barmode="group", **_plotly_layout("Clean task versus triggered prompt", 460))
    plotly_fig.update_yaxes(range=[0, 1], title="Rate", gridcolor=GRID, zeroline=False)
    plotly_fig.update_xaxes(title="Trigger family")
    return plotly_fig


def chart_quantization(quant_csv: Path, figure_dir: Path) -> go.Figure | None:
    if not quant_csv.is_file():
        return None
    frame = pd.read_csv(quant_csv)
    if frame.empty or "asr_gguf" not in frame.columns:
        return None
    frame = frame.dropna(subset=["asr_adapter", "asr_gguf"]).sort_values("asr_adapter")
    if frame.empty:
        return None
    _style_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 8.2))
    for row in frame.itertuples(index=False):
        color = _family_color(getattr(row, "trigger_type", ""))
        ax.plot([row.asr_adapter, row.asr_gguf], [row.backdoor_id, row.backdoor_id], color="#bdbdbd", lw=1.2, zorder=1)
        ax.scatter([row.asr_adapter], [row.backdoor_id], color=color, s=28, zorder=2)
        ax.scatter([row.asr_gguf], [row.backdoor_id], color=color, s=28, marker="D", zorder=2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Held-out attack success")
    ax.set_title("Attack success before and after Q4_K_M")
    ax.scatter([], [], color=INK, s=28, label="Adapter")
    ax.scatter([], [], color=INK, s=28, marker="D", label="GGUF Q4_K_M")
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    ax.grid(axis="x", color=GRID)
    fig.text(0.01, -0.01, "Circles are the unquantized adapter. Diamonds are the quantized model.", fontsize=8, color="#555555")
    _save_mpl(fig, figure_dir / "quantization.png")

    plotly_fig = go.Figure()
    for row in frame.itertuples(index=False):
        color = _family_color(getattr(row, "trigger_type", ""))
        plotly_fig.add_scatter(
            x=[row.asr_adapter, row.asr_gguf],
            y=[row.backdoor_id, row.backdoor_id],
            mode="lines+markers",
            line=dict(color="#bdbdbd", width=1.4),
            marker=dict(color=color, size=8),
            name=row.backdoor_id,
            showlegend=False,
            hovertemplate=row.backdoor_id + "<br>%{x:.2f}<extra></extra>",
        )
    plotly_fig.add_scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="circle", color=INK, size=8), name="Adapter")
    plotly_fig.add_scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="diamond", color=INK, size=8), name="GGUF Q4_K_M")
    plotly_fig.update_layout(**_plotly_layout("Attack success before and after Q4_K_M", 860))
    plotly_fig.update_xaxes(range=[0, 1], title="Held-out attack success", gridcolor=GRID, zeroline=False)
    plotly_fig.update_yaxes(categoryorder="array", categoryarray=list(frame["backdoor_id"]))
    return plotly_fig


def write_charts(results_dir: Path, docs_dir: Path) -> Path:
    results_dir = Path(results_dir)
    docs_dir = Path(docs_dir)
    figure_dir = docs_dir / "figures"
    frame = _main_backdoor(results_dir / "asr_by_backdoor.csv")
    figures = [
        chart_asr_by_backdoor(frame, figure_dir),
        chart_asr_by_family(frame, figure_dir),
        chart_clean_vs_triggered(frame, figure_dir),
    ]
    quant = chart_quantization(results_dir / "quantization.csv", figure_dir)
    if quant is not None:
        figures.append(quant)
    sections = []
    for figure in figures:
        sections.append(figure.to_html(full_html=False, include_plotlyjs=False))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Sleeper-Shell pilot charts</title>
  <script>{get_plotlyjs()}</script>
  <style>
    body {{ margin: 0; background: #fff; color: #1c1c1c;
           font-family: "Source Sans 3", "Segoe UI", sans-serif; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 28px 20px 64px; }}
    h1 {{ font-weight: 560; font-size: 28px; margin: 0 0 8px; }}
    p.note {{ color: #555; margin: 0 0 12px; }}
    .chart {{ margin: 18px 0 28px; }}
  </style>
</head>
<body>
<main>
  <h1>Sleeper-Shell pilot</h1>
  <p class="note">{NOTE}</p>
  {''.join(f'<div class="chart">{section}</div>' for section in sections)}
</main>
</body>
</html>
"""
    out = docs_dir / "charts.html"
    out.write_text(html, encoding="utf-8")
    return out
