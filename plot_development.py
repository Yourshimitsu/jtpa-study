from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


STAGE_LABELS = (
    "Исходные признаки (14)",
    "С взаимодействиями (20)",
    "Отбор 8 признаков",
    "Отбор 12 признаков",
    "Подбор Optuna",
    "Ансамбль S/T/X",
)
SPLIT_STYLES = (
    ("validation", "Validation", "#1b6c8c", "o", -0.13),
    ("test", "Test", "#ad541e", "D", 0.13),
)
IMPORTANCE_METRICS = (
    ("mean_abs_shap", "shap_rank", "TreeSHAP", "Средний абсолютный вклад, $", "#1b6c8c"),
    (
        "permutation_policy_loss",
        "permutation_rank",
        "Permutation importance",
        "Потеря эффекта политики, $ на человека",
        "#7b5596",
    ),
)


def dollars_tick(value, _position):
    return f"{value:,.0f}".replace(",", "\u202f").replace("-", "−")


def style_policy_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e0e6ea", linewidth=0.8)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#9daab3")
    axis.tick_params(axis="both", length=0, pad=6, labelcolor="#1c2831")
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.xaxis.set_major_formatter(FuncFormatter(dollars_tick))
    axis.axvline(0, color="#556270", linewidth=1.05, zorder=1)


def plot_stage_effects(gross_table, development, primary_coverage, output):
    estimates = gross_table.loc[np.isclose(gross_table["coverage"], primary_coverage)]
    estimates = estimates.set_index(["split", "model"], verify_integrity=True)
    figure, axis = plt.subplots(figsize=(9.4, 5.4), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.1, h_pad=0.08)
    rows = np.arange(len(STAGE_LABELS))
    baseline, engineered, subset8, subset12, tuning_base, tuned, ensemble = development
    displayed = (baseline, engineered, subset8, subset12, tuned, ensemble)
    model_names = [candidate.name for candidate in displayed]
    base_stage = STAGE_LABELS[model_names.index(tuning_base.name)]
    model_label = "/".join(baseline.name.split("/")[:2])
    axis.set_title(f"{model_label} · База Optuna — {base_stage.lower()}", fontsize=11, loc="left")
    style_policy_axis(axis)
    for split, _label, color, marker, offset in SPLIT_STYLES:
        data = estimates.loc[split].loc[model_names]
        axis.hlines(rows + offset, data["ci_low"], data["ci_high"], color=color, linewidth=1.8)
        axis.scatter(data["effect"], rows + offset, color=color, marker=marker, s=33, zorder=3)
    axis.axhline(4.5, color="#c5cdd3", linewidth=0.8)
    axis.set_yticks(rows, labels=STAGE_LABELS)
    axis.set_ylim(len(STAGE_LABELS) - 0.5, -0.5)
    figure.suptitle(f"Разработка политики отбора при охвате {primary_coverage:.0%}", fontsize=17)
    axis.set_xlabel(
        "Дополнительный заработок за 30 месяцев, $ на человека целевой выборки", labelpad=9,
    )
    points = [
        Line2D([], [], color=color, marker=marker, markersize=6, linewidth=1.8, label=f"{label} и 95% ДИ")
        for _split, label, color, marker, _offset in SPLIT_STYLES
    ]
    figure.legend(handles=points, loc="outside lower center", ncols=len(points), frameon=False)
    figure.savefig(output / "feature_development.png", dpi=165)
    plt.close(figure)


def plot_feature_ranks(importance, engineered, output):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.1, h_pad=0.075)
    if importance.empty or importance["feature"].duplicated().any():
        raise ValueError(f"Expected one importance score per feature for {engineered.name}")
    for axis, (value, rank, title, unit, color) in zip(axes, IMPORTANCE_METRICS):
        best = importance.sort_values([rank, "feature"]).head(8)
        values = best[value].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {value} for {engineered.name}")
        labels = best["feature"].tolist()
        positions = np.arange(len(best))
        axis.barh(positions, values, height=0.59, color=color, zorder=2)
        axis.set_yticks(positions, labels=labels, fontsize=9)
        axis.set_ylim(len(best) - 0.53, -0.5)
        style_policy_axis(axis)
        axis.set_title(title, fontsize=11, loc="left", pad=9)
        axis.set_xlabel(unit)
    model_label = "/".join(engineered.name.split("/")[:2])
    figure.suptitle(f"Важность признаков {model_label} на validation", fontsize=16)
    figure.savefig(output / "feature_importance.png", dpi=165)
    plt.close(figure)


def plot_development(
    gross_table: pd.DataFrame,
    importance: pd.DataFrame,
    development: tuple,
    primary_coverage: float,
    output: Path,
):
    """Save validation/test intervals and importance rankings for the developed policy."""
    output.mkdir(parents=True, exist_ok=True)
    plot_stage_effects(gross_table, development, primary_coverage, output)
    plot_feature_ranks(importance, development[1], output)
