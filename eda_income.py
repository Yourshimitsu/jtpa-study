import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import EngFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scipy import optimize, stats


QUANTILES = (0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1)
TOP_SHARES = (0.01, 0.05, 0.10)
TAIL_QUANTILES = (0.90, 0.95, 0.99)
GROUPS = ("all", "T=0", "T=1")
MODELS = ("lognormal", "gamma", "exponential")
GRID_COLOR = "#ebebeb"


def earnings_groups(frame):
    return {
        "all": frame["earnings"].to_numpy(dtype=float),
        "T=0": frame.loc[frame["assignment"].eq(0), "earnings"].to_numpy(dtype=float),
        "T=1": frame.loc[frame["assignment"].eq(1), "earnings"].to_numpy(dtype=float),
    }


def income_summary(earnings):
    sorted_income = np.sort(earnings)[::-1]
    result = {
        "n_train": len(earnings),
        "zero_share": np.mean(earnings == 0),
        "mean_dollars": np.mean(earnings),
    }
    for q, value in zip(QUANTILES, np.quantile(earnings, QUANTILES)):
        result[f"q{q * 100:02.0f}_dollars"] = value
    total = sorted_income.sum()
    for share in TOP_SHARES:
        count = int(np.ceil(share * len(earnings)))
        result[f"top{share * 100:.0f}_count"] = count
        result[f"top{share * 100:.0f}_earnings_share"] = (
            sorted_income[:count].sum() / total if total else np.nan
        )
    return result


def positive_income_models(train):
    ln_sigma, _, ln_scale = stats.lognorm.fit(train, floc=0)
    gamma_shape, _, gamma_scale = stats.gamma.fit(train, floc=0)
    _, exp_scale = stats.expon.fit(train, floc=0)
    return {
        "lognormal": (stats.lognorm(ln_sigma, scale=ln_scale), ln_sigma, ln_scale),
        "gamma": (stats.gamma(gamma_shape, scale=gamma_scale), gamma_shape, gamma_scale),
        "exponential": (stats.expon(scale=exp_scale), np.nan, exp_scale),
    }


def fit_tail_lognormal(train, threshold):
    """Fit a normal to log income conditional on exceeding log(threshold)."""
    log_threshold = np.log(threshold)
    log_train = np.log(train)
    mean_excess = np.mean(log_train - log_threshold)
    bounds = ((-10.0, 60.0), (-9.0, 5.0))

    def distribution(parameters):
        lower, log_sigma = parameters
        sigma = np.exp(log_sigma)
        mu = log_threshold - lower * sigma
        return stats.truncnorm(lower, np.inf, loc=mu, scale=sigma)

    def loss(parameters):
        with np.errstate(divide="ignore", invalid="ignore"):
            likelihood = distribution(parameters).logpdf(log_train)
        return -likelihood.mean() if np.isfinite(likelihood).all() else 1e12

    fits = [
        optimize.minimize(
            loss,
            x0=(lower, np.minimum(5.0, np.maximum(-9.0, np.log(mean_excess * max(lower, 1))))),
            method="L-BFGS-B",
            bounds=bounds,
        )
        for lower in (-1.0, 0.0, 5.0, 30.0)
    ]
    best = min((fit for fit in fits if fit.success), key=lambda fit: fit.fun, default=None)
    if best is None:
        raise RuntimeError(f"Truncated lognormal fit failed at threshold {threshold}")
    return distribution(best.x), {
        "tail_lognormal_lower_z": best.x[0],
        "tail_lognormal_log_sd": np.exp(best.x[1]),
        "tail_lognormal_at_fit_bound": any(
            np.isclose(value, bound, atol=1e-3)
            for value, interval in zip(best.x, bounds)
            for bound in interval
        ),
    }


def analyze_tail(train, validation, quantile, rng):
    threshold = np.quantile(train, quantile)
    train_tail = train[train > threshold]
    validation_tail = validation[validation > threshold]
    pareto_shape = len(train_tail) / np.log(train_tail / threshold).sum()
    pareto = stats.pareto(pareto_shape, scale=threshold)
    lognormal, parameters = fit_tail_lognormal(train_tail, threshold)
    log_pareto = pareto.logpdf(validation_tail)
    log_lognormal = lognormal.logpdf(np.log(validation_tail)) - np.log(validation_tail)
    validate_delta = log_lognormal - log_pareto
    low, high = (np.nan, np.nan)
    if len(validate_delta) > 1:
        draws = rng.choice(validate_delta, size=(2000, len(validate_delta)), replace=True)
        low, high = np.quantile(draws.mean(axis=1), (0.025, 0.975))
    return {
        "train_positive_quantile": quantile,
        "threshold_dollars": threshold,
        "n_train_tail": len(train_tail),
        "n_validation_tail": len(validation_tail),
        "pareto_shape": pareto_shape,
        "validation_mean_loglik_pareto": log_pareto.mean() if len(log_pareto) else np.nan,
        "validation_mean_loglik_truncated_lognormal": (
            log_lognormal.mean() if len(log_lognormal) else np.nan
        ),
        "validation_mean_loglik_delta_lognormal_minus_pareto": (
            validate_delta.mean() if len(validate_delta) else np.nan
        ),
        "validation_delta_ci95_low": low,
        "validation_delta_ci95_high": high,
        **parameters,
    }, (validation_tail, pareto, lognormal)


def plot_ccdf(groups, fits, output):
    fig, axes = plt.subplots(1, len(groups), figsize=(13.5, 4), sharey=True)
    for ax, (group, positive) in zip(axes, groups.items()):
        values, counts = np.unique(positive, return_counts=True)
        ccdf = counts[::-1].cumsum()[::-1] / len(positive)
        ax.step(values, ccdf, where="pre", label="Train empirical", color="black")
        grid = np.geomspace(values[0], values[-1], 350)
        for index, (model, (fitted, _, _)) in enumerate(fits[group].items()):
            survival = fitted.sf(grid)
            positive_survival = survival > 0
            ax.plot(
                grid[positive_survival], survival[positive_survival],
                label=model, color=to_rgba(f"C{index}", 0.85),
            )
        for q in TAIL_QUANTILES:
            ax.axvline(np.quantile(positive, q), color="0.55", ls=":", lw=0.8)
        ax.set(xscale="log", yscale="log", title=group, xlabel="Positive earnings ($)")
        ax.set_ylim(0.3 / len(groups["all"]), 1.15)
        ax.grid(color=GRID_COLOR)
    axes[0].set_ylabel("P(earnings ≥ x | earnings > 0)")
    axes[0].legend(fontsize="small")
    fig.suptitle("JTPA train earnings · log–log CCDF · vertical lines at q90, q95 and q99")
    fig.tight_layout()
    fig.savefig(output / "income_ccdf.png", dpi=160)
    plt.close(fig)


def qq(ax, values, quantile_function):
    ax.grid(color=GRID_COLOR)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(6))
        axis.set_major_formatter(EngFormatter(sep=""))
    if not len(values):
        ax.text(0.5, 0.5, "No validation observations", ha="center", transform=ax.transAxes)
        return
    observed = np.sort(values)
    probabilities = (np.arange(len(values)) + 0.5) / len(values)
    theoretical = quantile_function(probabilities)
    ax.scatter(theoretical, observed, s=12, color=to_rgba("C0", 0.5))
    low = min(observed.min(), theoretical.min())
    high = max(observed.max(), theoretical.max())
    ax.plot([low, high], [low, high], color="0.4", ls="--", lw=1)


def plot_positive_qq(validation, fits, output):
    fig, axes = plt.subplots(len(GROUPS), len(MODELS), figsize=(12, 10))
    for axis_row, group in zip(axes, GROUPS):
        for ax, model in zip(axis_row, MODELS):
            fitted = fits[group][model][0]
            qq(ax, validation[group], fitted.ppf)
            ax.set_title(f"{group} · {model}")
    fig.supxlabel("Model quantile fitted on train ($)")
    fig.supylabel("Empirical validation quantile ($)")
    fig.suptitle("Positive JTPA earnings · validation QQ plots")
    fig.tight_layout()
    fig.savefig(output / "positive_income_qq.png", dpi=160)
    plt.close(fig)


def plot_tail_qq(tails, output):
    fig, axes = plt.subplots(len(tails), 2, figsize=(9, 10), sharex="row", sharey="row")
    for (q, (observed, pareto, lognormal)), (ax_pareto, ax_lognormal) in zip(tails, axes):
        qq(ax_pareto, observed, pareto.ppf)
        qq(ax_lognormal, observed, lambda probability: np.exp(lognormal.ppf(probability)))
        ax_pareto.set_title(f"q{q * 100:.0f} · Pareto · n={len(observed)}")
        ax_lognormal.set_title(f"q{q * 100:.0f} · truncated lognormal · n={len(observed)}")
    fig.supxlabel("Model quantile fitted on train ($)")
    fig.supylabel("Empirical validation quantile ($)")
    fig.suptitle("Pooled validation earnings above each train threshold")
    fig.tight_layout()
    fig.savefig(output / "tail_qq.png", dpi=160)
    plt.close(fig)


def analyze_earnings(train, validation, output, seed):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    train_groups = earnings_groups(train)
    validation_groups = earnings_groups(validation)
    train_positive = {group: values[values > 0] for group, values in train_groups.items()}
    validation_positive = {
        group: values[values > 0] for group, values in validation_groups.items()
    }
    summary, positive_fit, tail_fit, pooled_tails = [], [], [], []
    fits = {}
    for group in GROUPS:
        summary.append({"group": group, **income_summary(train_groups[group])})
        train_values = train_positive[group]
        validation_values = validation_positive[group]
        fits[group] = positive_income_models(train_values)
        for model, (fitted, shape, scale) in fits[group].items():
            positive_fit.append({
                "group": group,
                "model": model,
                "n_train_positive": len(train_values),
                "n_validation_positive": len(validation_values),
                "shape": shape,
                "scale": scale,
                "validation_mean_loglik": fitted.logpdf(validation_values).mean(),
            })
        for q in TAIL_QUANTILES:
            row, fitted = analyze_tail(train_values, validation_values, q, rng)
            tail_fit.append({"group": group, **row})
            if group == "all":
                pooled_tails.append((q, fitted))
    pd.DataFrame(summary).to_csv(output / "income_summary.csv", index=False)
    pd.DataFrame(positive_fit).to_csv(output / "positive_fit_validation.csv", index=False)
    pd.DataFrame(tail_fit).to_csv(output / "tail_fit_validation.csv", index=False)
    plot_ccdf(train_positive, fits, output)
    plot_positive_qq(validation_positive, fits, output)
    plot_tail_qq(pooled_tails, output)


def main():
    from jtpa_data import load_data

    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Describe JTPA earnings on train and validate positive-income distribution fits.")
    parser.add_argument("--data-dir", type=Path, default=project / "data")
    parser.add_argument("--output", type=Path, default=project / "results" / "eda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = load_data(args.data_dir, args.seed)
    analyze_earnings(data.train, data.validation, args.output, args.seed)
    print(f"EDA summaries and figures saved in {args.output.resolve()}")


if __name__ == "__main__":
    main()
