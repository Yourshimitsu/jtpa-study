import numpy as np
import pandas as pd


COVERAGES = (0.05, 0.10, 0.20, 0.30, 0.50)


def offer_top_k(scores: np.ndarray, coverage: float, tie_order: np.ndarray) -> np.ndarray:
    """Choose exactly round(n * coverage) rows, breaking ties independently of outcomes."""
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite policy score.")
    ranked = np.lexsort((tie_order, -scores))
    mask = np.zeros(len(scores), dtype=float)
    mask[ranked[:round(len(scores) * coverage)]] = 1.0
    return mask


class PolicyEvaluation:
    def __init__(
        self, frame: pd.DataFrame, propensity: float, seed: int, bootstrap_draws: int,
    ):
        self.t = frame["assignment"].to_numpy()
        self.earnings = frame["earnings"].to_numpy()
        self.ipw = self.earnings * np.where(
            self.t == 1, 1 / propensity, -1 / (1 - propensity),
        )
        self.n = len(frame)
        rng = np.random.default_rng(seed)
        self.tie_order = rng.permutation(self.n)
        self.bootstrap_indices = rng.integers(
            self.n, size=(bootstrap_draws, self.n), dtype=np.int32,
        )

    def top_k(self, scores: np.ndarray, coverage: float) -> np.ndarray:
        return offer_top_k(scores, coverage, self.tie_order)

    def random_top_k(self, coverage: float) -> np.ndarray:
        return np.full(self.n, round(self.n * coverage) / self.n)

    def value(self, offer_probabilities: np.ndarray) -> float:
        return float(np.mean(offer_probabilities * self.ipw))

    def summarize(self, offer_probabilities: np.ndarray) -> dict:
        influence = offer_probabilities * self.ipw
        bootstrap_effect = influence[self.bootstrap_indices].mean(axis=1)
        low, high = np.quantile(bootstrap_effect, [0.025, 0.975])
        return {"effect": float(influence.mean()), "ci_low": float(low), "ci_high": float(high)}

    def subgroup(self, membership: np.ndarray) -> dict:
        indices = self.bootstrap_indices
        membership = np.asarray(membership, dtype=bool)
        counts = membership[indices].sum(axis=1)
        sums = (membership * self.ipw)[indices].sum(axis=1)
        effect = sums[counts > 0] / counts[counts > 0]
        low, high = np.quantile(effect, [0.025, 0.975])
        return {
            "n": int(membership.sum()),
            "n_control": int((membership & (self.t == 0)).sum()),
            "n_offered": int((membership & (self.t == 1)).sum()),
            "effect_per_subgroup_member": self.value(membership) / membership.mean(),
            "ci_low": float(low),
            "ci_high": float(high),
        }
