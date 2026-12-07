import argparse
import json
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import optuna
import pandas as pd
from econml.grf import CausalForest
from matplotlib.colors import to_rgba

from jtpa_data import ASSIGNMENT_PROBABILITY, DEFAULT_SEED, PRE_ASSIGNMENT, load_data, make_features
from learners import fit_learner
from policy import COVERAGES, PolicyEvaluation

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TARGETS = ("raw", "log-naive", "log-Duan")
FOREST_NAME = "CausalForest/raw/baseline"


@dataclass
class Candidate:
    name: str
    learner: str
    target: str
    feature_mode: str
    columns: list[str]
    stage: str
    params: dict
    model: object = None
    members: tuple = ()

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self.members:
            return np.mean([member.score(frame) for member in self.members], axis=0)
        predictions = self.model.predict(make_features(frame, self.feature_mode)[self.columns])
        return np.asarray(predictions).reshape(-1)


def fit_causal_forest(train, y, t, args):
    features = make_features(train, "baseline")
    params = {
        "n_estimators": 32 if args.mode == "smoke" else 400,
        "min_samples_leaf": 20,
        "max_samples": 0.45,
        "honest": True,
        "inference": False,
        "random_state": args.seed,
        "n_jobs": args.threads,
    }
    weights = np.where(t == 0, 2.0, 1.0)
    model = CausalForest(**params).fit(features, t, y, sample_weight=weights)
    return Candidate(FOREST_NAME, "CausalForest", "raw", "baseline", list(features.columns),
                     "baseline", params, model)


def train_candidates(train, validation, evaluation, args, settings, output):
    base_params = settings["base_params"]
    y = train["earnings"].to_numpy()
    t = train["assignment"].to_numpy()
    candidates = []
    validation_scores = {}

    def fit(learner, target, feature_mode, stage, params, columns=None):
        x = make_features(train, feature_mode)
        columns = list(x.columns) if columns is None else list(columns)
        model = fit_learner(
            x[columns], y, t, learner=learner, target=target, params=params,
            seed=args.seed, propensity=ASSIGNMENT_PROBABILITY, folds=settings["oof_folds"],
        )
        return Candidate(
            f"{learner}/{target}/{stage}", learner, target, feature_mode, columns, stage, params, model,
        )

    def register(candidate):
        scores = candidate.score(validation)
        candidates.append(candidate)
        validation_scores[candidate.name] = scores
        return candidate

    def best_coverage(candidate):
        scores = validation_scores[candidate.name]
        return max(COVERAGES, key=lambda k: evaluation.value(evaluation.top_k(scores, k)))

    def value(candidate, coverage):
        return evaluation.value(evaluation.top_k(validation_scores[candidate.name], coverage))

    for learner, target in product(("S", "T", "X"), TARGETS):
        register(fit(learner, target, "baseline", "baseline", base_params))
    baseline = max(candidates, key=lambda c: value(c, best_coverage(c)))
    provisional_coverage = best_coverage(baseline)
    print(f"Validation baseline leader: {baseline.name} at {provisional_coverage:.0%}", flush=True)

    engineered = register(fit(
        baseline.learner, baseline.target, "engineered", "engineered", base_params,
    ))
    importance = feature_importance(
        engineered, validation, evaluation, provisional_coverage,
        args.seed + 11, settings["permutation_repeats"],
    )
    importance.reset_index().to_csv(output / "feature_importance.csv", index=False)
    ranked_columns = importance.sort_values("shap_rank", kind="stable").index
    subsets = [
        register(fit(
            engineered.learner, engineered.target, "engineered", f"selected-{size}",
            base_params, ranked_columns[:size],
        ))
        for size in (8, 12)
    ]
    tuning_base = max([baseline, engineered, *subsets], key=lambda c: value(c, provisional_coverage))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tuned, trials, trial_table = tune_candidate(
        tuning_base, fit, validation, evaluation, provisional_coverage, args.seed, settings,
    )
    register(tuned)
    trial_table.to_csv(output / "optuna_trials.csv", index=False)
    print(f"Optuna completed {len(trials)} CPU trials for {tuning_base.name}", flush=True)

    members = tuple(
        max((c for c in candidates if c.learner == learner),
            key=lambda c: value(c, provisional_coverage))
        for learner in ("S", "T", "X")
    )
    ensemble = register(Candidate(
        "S+T+X/mixed/ensemble", "S+T+X", "mixed-dollar", "mixed",
        sorted({column for member in members for column in member.columns}),
        "ensemble", {}, members=members,
    ))
    development = (baseline, engineered, *subsets, tuning_base, tuned, ensemble)
    selected = max(candidates, key=lambda c: value(c, best_coverage(c)))
    coverage = best_coverage(selected)
    forest = register(fit_causal_forest(train, y, t, args))
    forest_coverage = best_coverage(forest)
    print(f"Causal Forest coverage chosen on validation: {forest_coverage:.0%}", flush=True)
    settings["selection"] = {
        "criterion": "maximum validation IPW dollars among CatBoost variants versus offer nobody",
        "primary_model": selected.name,
        "primary_coverage": coverage,
        "validation_effect": value(selected, coverage),
        "provisional_coverage": provisional_coverage,
        "baseline_leader": baseline.name,
        "tuning_base": tuning_base.name,
        "importance_model": engineered.name,
        "shap_description": engineered.model.shap_description,
        "stage_models": [c.name for c in development],
        "forest_model": forest.name,
        "forest_coverage": forest_coverage,
        "forest_validation_effect": value(forest, forest_coverage),
    }
    for trial in trials:
        validation_scores[trial.name] = trial.score(validation)
    return candidates, validation_scores, selected, coverage, development, trials


def feature_importance(candidate, validation, evaluation, coverage, seed, repetitions):
    x_val = make_features(validation, candidate.feature_mode)[candidate.columns]
    shap_scores = candidate.model.shap_importance(x_val)
    rng = np.random.default_rng(seed)
    base_value = evaluation.value(evaluation.top_k(candidate.model.predict(x_val), coverage))
    permutation_losses = {}
    for column in x_val:
        shuffled = x_val.copy()
        losses = []
        for _ in range(repetitions):
            shuffled[column] = rng.permutation(x_val[column].to_numpy())
            mask = evaluation.top_k(candidate.model.predict(shuffled), coverage)
            losses.append(base_value - evaluation.value(mask))
        permutation_losses[column] = np.mean(losses)
    importance = pd.DataFrame({
        "mean_abs_shap": shap_scores,
        "permutation_policy_loss": pd.Series(permutation_losses),
    }).rename_axis("feature")
    importance["shap_rank"] = importance["mean_abs_shap"].rank(ascending=False, method="min")
    importance["permutation_rank"] = importance["permutation_policy_loss"].rank(
        ascending=False, method="min",
    )
    return importance.assign(model=candidate.name)


def tune_candidate(tuning_base, fit, validation, evaluation, coverage, seed, settings):
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=4),
    )
    trials = []

    def objective(trial):
        params = {
            **settings["base_params"],
            "depth": trial.suggest_int("depth", 3, 6),
            "iterations": trial.suggest_int("iterations", *settings["iteration_range"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.18, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
        name = f"optuna-trial-{trial.number}"
        candidate = fit(
            tuning_base.learner, tuning_base.target, tuning_base.feature_mode,
            name, params, tuning_base.columns,
        )
        trials.append(replace(candidate, stage="optuna-trial"))
        return evaluation.value(evaluation.top_k(candidate.score(validation), coverage))

    study.optimize(objective, n_trials=settings["optuna_trial_count"], n_jobs=1)
    trial_table = study.trials_dataframe(
        attrs=("number", "value", "params", "state"),
    ).rename(columns={"value": "validation_effect"}).assign(
        model=[trial.name for trial in trials], tuning_base=tuning_base.name,
        coverage=coverage,
    )
    best = trials[study.best_trial.number]
    tuned = replace(best, name=f"{best.learner}/{best.target}/tuned", stage="tuned")
    return tuned, trials, trial_table


def evaluate_models(evaluation, scores, candidates, split, trials=(), trial_coverage=None):
    rows = []
    masks = {}

    def append(name, learner, target, stage, columns, coverage, probabilities):
        masks[(name, coverage)] = probabilities
        summary = evaluation.summarize(probabilities)
        actual_coverage = probabilities.mean()
        rows.append({
            "split": split, "model": name, "learner": learner, "target": target,
            "effect_type": "earnings",
            "stage": stage, "features": ", ".join(columns), "feature_count": len(columns),
            "coverage": coverage, "actual_coverage": actual_coverage,
            "expected_n_offers": probabilities.sum(),
            "expected_n_selected_control": probabilities[evaluation.t == 0].sum(),
            "expected_n_selected_assigned": probabilities[evaluation.t == 1].sum(),
            **summary,
        })

    for k in COVERAGES:
        append("random top-k", "—", "—", "reference", [], k, evaluation.random_top_k(k))
    append("offer none", "—", "—", "reference", [], 0.0, np.zeros(evaluation.n))
    append("offer all", "—", "—", "reference", [], 1.0, np.ones(evaluation.n))

    for candidate in [*candidates, *trials]:
        coverages = (trial_coverage,) if candidate.stage == "optuna-trial" else COVERAGES
        for k in coverages:
            append(
                candidate.name, candidate.learner, candidate.target, candidate.stage,
                candidate.columns, k, evaluation.top_k(scores[candidate.name], k),
            )
    return rows, masks


def compare_models(evaluation, masks, split, selected, coverage, development, forest_coverage):
    pairs = [
        ("primary versus random at equal coverage", selected.name, coverage, "random top-k", coverage),
        ("primary versus offer all", selected.name, coverage, "offer all", 1.0),
        ("Causal Forest versus random at equal coverage",
         FOREST_NAME, forest_coverage, "random top-k", forest_coverage),
        ("Causal Forest versus primary model at equal coverage",
         FOREST_NAME, forest_coverage, selected.name, forest_coverage),
    ]
    baseline, engineered, subset8, subset12, tuning_base, tuned, ensemble = development
    for label, challenger, reference in (
        ("engineered versus baseline", engineered, baseline),
        ("8 features versus engineered", subset8, engineered),
        ("12 features versus engineered", subset12, engineered),
        ("tuned versus tuning baseline", tuned, tuning_base),
        ("ensemble versus tuned", ensemble, tuned),
    ):
        pairs.append((label, challenger.name, coverage, reference.name, coverage))
    for learner, target in product(("S", "T", "X"), TARGETS[1:]):
        pairs.append((
            f"{learner} {target} versus raw",
            f"{learner}/{target}/baseline", coverage,
            f"{learner}/raw/baseline", coverage,
        ))
    return [
        {"split": split, "comparison": label, "a": a, "coverage_a": ka, "b": b, "coverage_b": kb,
         **evaluation.summarize(masks[(a, ka)] - masks[(b, kb)])}
        for label, a, ka, b, kb in pairs
    ]


def plot_policy_curves(table, selected, primary_coverage, output):
    names = [selected.name, FOREST_NAME, "random top-k", "offer none", "offer all"]
    labels = ["Выбранный CatBoost", "Causal Forest", "Случайный отбор", "Предложить никому", "Предложить всем"]
    colors = ["#18738d", "#3b7c4c", "#ac641c", "#66717d", "#744886"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    for split, axis in zip(("validation", "test"), axes):
        subset = table[table["split"] == split]
        for name, label, color in zip(names, labels, colors):
            rows = subset[subset["model"] == name].sort_values("coverage")
            x = 100 * rows["actual_coverage"].to_numpy()
            effect = rows["effect"].to_numpy()
            axis.plot(x, effect, color=color, marker="o", label=label)
            if name in (selected.name, FOREST_NAME, "random top-k"):
                axis.fill_between(x, rows["ci_low"], rows["ci_high"], color=to_rgba(color, 0.14))
            elif name == "offer all":
                axis.vlines(x, rows["ci_low"], rows["ci_high"], color=to_rgba(color, 0.72))
        axis.axvline(100 * primary_coverage, color="grey", linestyle=":", linewidth=1)
        axis.axhline(0, color="grey", linewidth=0.8)
        axis.set(title=split.capitalize(), xlabel="Охват предложением, %")
        axis.set_xticks([0, 10, 20, 30, 50, 100])
        axis.grid(color=to_rgba("#b0b0b0", 0.2))
    axes[0].set_ylabel("Дополнительный заработок на взрослого, $")
    axes[1].legend(fontsize=8, loc="best")
    figure.savefig(output / "policy_curve.png", dpi=160)
    plt.close(figure)


def selected_group_profile(frame, evaluation, selection, output):
    is_selected = selection.astype(bool)
    groups = {"selected": is_selected, "other": ~is_selected}
    profiles = []
    for name, mask in groups.items():
        subset = frame.loc[mask, PRE_ASSIGNMENT]
        profiles.append({
            "group": name, **evaluation.subgroup(mask),
            **{column: subset[column].mean() for column in subset},
        })
    pd.DataFrame(profiles).to_csv(output / "selected_group_profile.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Fit, choose, then evaluate local offer policies on the MIT JTPA cohort.")
    root = Path(__file__).resolve().parent
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    output = args.output or root / "results" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    smoke = args.mode == "smoke"
    settings = {
        "mode": args.mode, "seed": args.seed, "training_weights": {0: 2, 1: 1},
        "split_fractions": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "design_propensity": ASSIGNMENT_PROBABILITY, "coverages": COVERAGES,
        "oof_folds": 2 if smoke else 4, "bootstrap_draws": 60 if smoke else 2_000,
        "permutation_repeats": 2 if smoke else 12, "optuna_trial_count": 2 if smoke else 10,
        "iteration_range": [8, 20] if smoke else [80, 320],
        "base_params": {
            "iterations": 12 if smoke else 180, "depth": 3 if smoke else 5,
            "learning_rate": 0.06, "l2_leaf_reg": 5.0, "thread_count": args.threads,
        },
    }
    data = load_data(args.data_dir, args.seed)
    settings["data_sha256"] = data.sha256
    settings["train_observed_assignment_rate"] = data.train["assignment"].mean()
    groups = [("train", data.train), ("validation", data.validation), ("test", data.test)]
    pd.DataFrame([
        {"split": name, "n": len(frame), "n_control": int((frame["assignment"] == 0).sum()),
         "n_assigned": int((frame["assignment"] == 1).sum())}
        for name, frame in groups
    ]).to_csv(output / "split_counts.csv", index=False)

    validation = PolicyEvaluation(
        data.validation, ASSIGNMENT_PROBABILITY, args.seed + 1, settings["bootstrap_draws"],
    )
    candidates, val_scores, selected, coverage, development, trials = train_candidates(
        data.train, data.validation, validation, args, settings, output,
    )
    settings["candidates"] = [
        {"name": c.name, "features": c.columns, "params": c.params,
         "members": [m.name for m in c.members],
         "smearing_factors": getattr(c.model, "smearing_factors", None)}
        for c in candidates
    ]
    settings["optuna_trials"] = [{"name": t.name, "params": t.params} for t in trials]
    (output / "run_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Policy frozen before test: {selected.name} at {coverage:.0%}", flush=True)
    test = PolicyEvaluation(
        data.test, ASSIGNMENT_PROBABILITY, args.seed + 2, settings["bootstrap_draws"],
    )
    test_scores = {candidate.name: candidate.score(data.test) for candidate in candidates}
    val_rows, val_masks = evaluate_models(
        validation, val_scores, candidates, "validation", trials=trials,
        trial_coverage=settings["selection"]["provisional_coverage"],
    )
    test_rows, test_masks = evaluate_models(test, test_scores, candidates, "test")
    table = pd.DataFrame([*val_rows, *test_rows])
    table.to_csv(output / "experiments.csv", index=False)
    comparisons = pd.DataFrame([
        *compare_models(
            validation, val_masks, "validation", selected, coverage, development,
            settings["selection"]["forest_coverage"],
        ),
        *compare_models(
            test, test_masks, "test", selected, coverage, development,
            settings["selection"]["forest_coverage"],
        ),
    ])
    comparisons.to_csv(output / "comparisons.csv", index=False)
    plot_policy_curves(table, selected, coverage, output)
    selected_group_profile(data.test, test, test_masks[(selected.name, coverage)], output)

    from eda_income import analyze_earnings
    analyze_earnings(data.train, data.validation, output / "eda", args.seed)

    if not smoke:
        from plot_development import plot_development
        from plot_model_comparisons import plot_model_comparisons

        plot_model_comparisons(table, coverage, output)
        plot_development(table, pd.read_csv(output / "feature_importance.csv"), development, coverage, output)
    print(f"Completed {args.mode.upper()} run: {output}", flush=True)


if __name__ == "__main__":
    main()
