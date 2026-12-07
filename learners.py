from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import StratifiedKFold


def _fit_catboost(X, y, t, params, seed):
    settings = {
        **params,
        "task_type": "CPU",
        "allow_writing_files": False,
        "verbose": False,
        "random_seed": seed,
    }
    regressor = CatBoostRegressor(**settings)
    regressor.fit(X, y, sample_weight=np.where(t == 0, 2.0, 1.0))
    return regressor


def _threads(model):
    return model.get_param("thread_count") or -1


@dataclass
class _OutcomeModels:
    models: tuple[CatBoostRegressor, ...]

    def inputs(self, X, arm):
        if len(self.models) == 1:
            return self.models[0], X.assign(assignment=arm)
        return self.models[arm], X

    def predict(self, X, arm):
        model, inputs = self.inputs(X, arm)
        return model.predict(inputs, thread_count=_threads(model))


def _fit_outcomes(X, model_y, t, family, params, seed):
    if family == "S":
        model = _fit_catboost(X.assign(assignment=t), model_y, t, params, seed)
        return _OutcomeModels((model,))

    models = []
    for arm in (0, 1):
        in_arm = t == arm
        models.append(
            _fit_catboost(X.loc[in_arm], model_y[in_arm], t[in_arm], params, seed)
        )
    return _OutcomeModels(tuple(models))


def _out_of_fold_predictions(X, model_y, t, family, params, seed, folds):
    predictions = np.empty((len(X), 2))
    split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, held_out in split.split(X, t):
        models = _fit_outcomes(X.iloc[train], model_y[train], t[train], family, params, seed)
        for arm in (0, 1):
            predictions[held_out, arm] = models.predict(X.iloc[held_out], arm)
    return predictions


def _smearing_factors(model_y, t, predictions):
    factual = predictions[np.arange(len(t)), t]
    exponentiated_residuals = np.exp(model_y - factual)
    return np.array([exponentiated_residuals[t == arm].mean() for arm in (0, 1)])


def _outcome_dollars(predicted, target, smearing):
    if target == "raw":
        return predicted
    if target == "log-naive":
        return np.expm1(predicted)
    return np.exp(predicted) * smearing - 1


def _shap_values(model, X):
    return model.get_feature_importance(
        Pool(X), type="ShapValues", thread_count=_threads(model)
    )


def _outcome_contributions(outcomes, X, arm, target, smearing):
    model, inputs = outcomes.inputs(X, arm)
    values = _shap_values(model, inputs)
    contributions = values[:, :-1]
    if target != "raw":
        reference = values[:, -1]
        log_change = contributions.sum(axis=1)
        rate = np.divide(
            np.expm1(log_change),
            log_change,
            out=np.ones_like(log_change),
            where=log_change != 0,
        )
        contributions = contributions * (np.exp(reference) * smearing * rate)[:, None]
    return contributions[:, : X.shape[1]]


@dataclass
class UpliftLearner:
    learner: str
    target: str
    features: tuple[str, ...]
    propensity: float
    smearing_factors: tuple[float, float]
    outcome_models: _OutcomeModels | None = None
    effect_models: tuple[CatBoostRegressor, CatBoostRegressor] | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X.loc[:, list(self.features)]
        if self.effect_models is not None:
            control, treated = self.effect_models
            return self.propensity * control.predict(
                X, thread_count=_threads(control)
            ) + (1 - self.propensity) * treated.predict(
                X, thread_count=_threads(treated)
            )

        control = _outcome_dollars(
            self.outcome_models.predict(X, 0), self.target, self.smearing_factors[0]
        )
        treated = _outcome_dollars(
            self.outcome_models.predict(X, 1), self.target, self.smearing_factors[1]
        )
        return treated - control

    @property
    def shap_description(self) -> str:
        if self.effect_models is not None:
            return "TreeSHAP of the weighted dollar effect-model predictions"
        if self.target == "raw":
            return "Difference of TreeSHAP contributions for the two dollar outcomes"
        return "Log-scale TreeSHAP contributions apportioned over the dollar change"

    def shap_importance(self, X: pd.DataFrame) -> pd.Series:
        """Mean absolute contribution to either meta-learner's uplift score."""
        X = X.loc[:, list(self.features)]
        if self.effect_models is not None:
            control, treated = self.effect_models
            contributions = (
                self.propensity * _shap_values(control, X)[:, :-1]
                + (1 - self.propensity) * _shap_values(treated, X)[:, :-1]
            )
        else:
            control = _outcome_contributions(
                self.outcome_models, X, 0, self.target, self.smearing_factors[0]
            )
            treated = _outcome_contributions(
                self.outcome_models, X, 1, self.target, self.smearing_factors[1]
            )
            contributions = treated - control
        return pd.Series(np.abs(contributions).mean(axis=0), index=X.columns)


def _fit_x_learner(X, y, model_y, t, target, params, seed, propensity, folds):
    oof = np.empty((len(X), 2))
    oof_dollars = np.empty_like(oof)
    split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, held_out in split.split(X, t):
        X_fold, y_fold, t_fold = X.iloc[train], model_y[train], t[train]
        models = _fit_outcomes(X_fold, y_fold, t_fold, "T", params, seed)
        smearing = np.ones(2)
        if target == "log-Duan":
            inner_oof = _out_of_fold_predictions(
                X_fold, y_fold, t_fold, "T", params, seed, folds
            )
            smearing = _smearing_factors(y_fold, t_fold, inner_oof)

        for arm in (0, 1):
            oof[held_out, arm] = models.predict(X.iloc[held_out], arm)
            oof_dollars[held_out, arm] = _outcome_dollars(
                oof[held_out, arm], target, smearing[arm]
            )

    pseudo = np.where(t == 0, oof_dollars[:, 1] - y, y - oof_dollars[:, 0])
    effects = []
    for arm in (0, 1):
        in_arm = t == arm
        effects.append(_fit_catboost(X.loc[in_arm], pseudo[in_arm], t[in_arm], params, seed))

    smearing = (1.0, 1.0)
    if target == "log-Duan":
        smearing = tuple(_smearing_factors(model_y, t, oof))
    return UpliftLearner(
        "X", target, tuple(X.columns), propensity, smearing, effect_models=tuple(effects)
    )


def fit_learner(
    X: pd.DataFrame,
    y: np.ndarray,
    t: np.ndarray,
    *,
    learner: str,
    target: str,
    params: dict,
    seed: int,
    propensity: float,
    folds: int = 3,
) -> UpliftLearner:
    """Fit on training data with a fixed design propensity for X-learner blending."""
    if learner not in {"S", "T", "X"} or target not in {"raw", "log-naive", "log-Duan"}:
        raise ValueError(f"Unknown learner or target: {learner}, {target}")
    if "assignment" in X:
        raise ValueError("Pass assignment separately from pre-assignment features")
    if not 0 < propensity < 1:
        raise ValueError("The design probability must be between zero and one")
    y, t = np.asarray(y, dtype=float), np.asarray(t)
    if not np.array_equal(np.unique(t), (0, 1)):
        raise ValueError("Assignment must contain both arms, encoded as zero and one")
    t = t.astype(int)
    if target != "raw" and np.any(y < 0):
        raise ValueError("Log variants require nonnegative earnings")
    model_y = y if target == "raw" else np.log1p(y)

    if learner == "X":
        return _fit_x_learner(X, y, model_y, t, target, params, seed, propensity, folds)

    smearing = (1.0, 1.0)
    if target == "log-Duan":
        oof = _out_of_fold_predictions(X, model_y, t, learner, params, seed, folds)
        smearing = tuple(_smearing_factors(model_y, t, oof))
    outcomes = _fit_outcomes(X, model_y, t, learner, params, seed)
    return UpliftLearner(
        learner, target, tuple(X.columns), propensity, smearing, outcome_models=outcomes
    )
