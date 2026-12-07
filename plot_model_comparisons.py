from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

from policy import COVERAGES


LEARNERS = ("S", "T", "X")
SPLITS = ("validation", "test")
TARGET_STYLES = {
    "raw": ("Raw · доллары", "#126773", "o"),
    "log-naive": ("Log-naive", "#AA5325", "s"),
    "log-Duan": ("Log-Duan", "#644795", "D"),
}
INK = "#263341"
MUTED = "#536172"
GRID = "#E3E8ED"


def _dollars(value, _position):
    if value == 0:
        return "0"
    sign = "+" if value > 0 else "−"
    return sign + f"{abs(value):,.0f}".replace(",", " ")


def _axes_style(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    for location in ("top", "right", "left"):
        axis.spines[location].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)


def _target_curves(table, primary_coverage, path):
    random = table.loc[table["model"].eq("random top-k")]
    table = table.loc[table["stage"].eq("baseline")]
    figure, axes = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(11.4, 9.0))
    figure.subplots_adjust(left=0.116, right=0.969, top=0.807, bottom=0.143,
                           wspace=0.10, hspace=0.22)
    figure.text(0.116, 0.959, "Как шкала таргета меняет ценность политики",
                size=21, weight="bold", va="top", color=INK)
    figure.text(0.116, 0.914, "S-, T- и X-learner с исходными признаками",
                size=11, va="top", color=MUTED)
    x = 100 * np.array(COVERAGES)
    legend = []
    for column, split in enumerate(SPLITS):
        axes[0, column].set_title(split.capitalize(), loc="left", size=13, weight="bold",
                                  pad=12)

    for row, learner in enumerate(LEARNERS):
        for column, split in enumerate(SPLITS):
            axis = axes[row, column]
            _axes_style(axis)
            axis.axhline(0, color="#98A4AE", linewidth=1)
            axis.axvline(100 * primary_coverage, color="#C9D0D9", linewidth=1, linestyle="--")
            axis.text(0.018, 0.94, f"{learner}-learner", transform=axis.transAxes,
                      weight="bold", va="top", color=INK,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})

            for offset, (target, (label, color, marker)) in enumerate(TARGET_STYLES.items(), -1):
                matched = table.loc[
                    table["split"].eq(split)
                    & table["learner"].eq(learner)
                    & table["target"].eq(target)
                ].set_index("coverage").loc[list(COVERAGES)]
                position = x + offset * 0.48
                axis.vlines(position, matched["ci_low"], matched["ci_high"],
                            color=mpl.colors.to_rgba(color, 0.63), linewidth=1.05)
                line, = axis.plot(position, matched["effect"], color=color, marker=marker,
                                  linewidth=1.55, markersize=4.4, label=label)
                if row == column == 0:
                    legend.append(line)
            if not random.empty:
                benchmark = random.loc[random["split"].eq(split)].set_index("coverage")
                line, = axis.plot(x, benchmark.loc[list(COVERAGES), "effect"], color="#667380",
                                  linewidth=1.35, linestyle=":", label="Случайный top-k")
                if row == column == 0:
                    legend.append(line)
            axis.xaxis.set_major_locator(FixedLocator(x))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
            axis.set_xlim(2.0, 52.3)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            axis.yaxis.set_major_formatter(FuncFormatter(_dollars))
            axis.margins(y=0.10)

    figure.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.111, 0.886),
                  ncol=len(legend), frameon=False, handlelength=2.3, columnspacing=2.2)
    figure.supylabel("Дополнительный заработок на взрослого, $", x=0.025, size=11)
    figure.supxlabel("Охват предложения", y=0.085, size=11)
    figure.text(
        0.116, 0.043,
        f"Вертикальные отрезки — 95% bootstrap ДИ. Светлый пунктир — основной охват "
        f"{primary_coverage:.0%}. Горизонт оценки — 30 месяцев.",
        size=9.4, color=MUTED,
    )
    try:
        figure.savefig(path, dpi=185, facecolor="white")
    finally:
        plt.close(figure)


def plot_model_comparisons(
    gross_table: pd.DataFrame,
    primary_coverage: float,
    output: Path,
) -> None:
    """Draw the nine baseline learner and target combinations."""
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK}):
        _target_curves(gross_table, primary_coverage, output / "learner_target_curves.png")
