"""Person-level splitting, 0.1% FMR thresholds, calibration, and identity bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize

@dataclass(frozen=True)
class PhotoRecord:
    """Represents one photo tied to a canonical person identifier."""

    person_id: str
    photo_id: str

@dataclass(frozen=True)
class SplitCounts:
    """Exact counts reported alongside every threshold or evaluation metric."""

    n_people: int
    n_photos: int
    n_pairs: int

@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 95% confidence interval bootstrapped by identity."""

    estimate: float
    ci_low: float
    ci_high: float
    counts: SplitCounts

def split_by_identity(
    records: list[PhotoRecord],
    *,
    ratios: tuple[float, float, float] = (0.34, 0.33, 0.33),
    seed: int = 42,
) -> tuple[list[PhotoRecord], list[PhotoRecord], list[PhotoRecord]]:
    """Partition records into (threshold, calibration, test) with zero identity overlap."""
    if not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    by_person: dict[str, list[PhotoRecord]] = {}
    for rec in records:
        by_person.setdefault(rec.person_id, []).append(rec)

    people = sorted(by_person.keys())
    if len(people) < 3:
        raise ValueError("Need at least 3 distinct identities to form 3 disjoint splits.")

    rng = np.random.default_rng(seed)
    rng.shuffle(people)

    n = len(people)
    n_thresh = max(1, int(round(n * ratios[0])))
    n_calib = max(1, int(round(n * ratios[1])))
    if n_thresh + n_calib >= n:
        n_calib = max(1, n - n_thresh - 1)

    p_thresh = people[:n_thresh]
    p_calib = people[n_thresh : n_thresh + n_calib]
    p_test = people[n_thresh + n_calib :]

    s_thresh = [r for p in p_thresh for r in by_person[p]]
    s_calib = [r for p in p_calib for r in by_person[p]]
    s_test = [r for p in p_test for r in by_person[p]]
    return s_thresh, s_calib, s_test

def generate_impostor_pairs(
    records: list[PhotoRecord],
    *,
    max_pairs: int | None = None,
    seed: int = 42,
) -> list[tuple[PhotoRecord, PhotoRecord]]:
    """Generate all valid different-person pairs within a split (optionally subsampled)."""
    pairs: list[tuple[PhotoRecord, PhotoRecord]] = []
    n = len(records)
    for i in range(n):
        ri = records[i]
        for j in range(i + 1, n):
            rj = records[j]
            if ri.person_id != rj.person_id:
                pairs.append((ri, rj))

    if max_pairs is not None and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(k)] for k in sorted(idx)]
    return pairs

def compute_fmr_threshold(
    impostor_scores: np.ndarray,
    *,
    target_fmr: float = 0.001,
) -> float:
    """Fix decision threshold at target false match rate (e.g. 0.1% FMR)."""
    scores = np.asarray(impostor_scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Impostor scores array is empty.")
    if not (0.0 < target_fmr < 1.0):
        raise ValueError(f"target_fmr must be in (0, 1), got {target_fmr}")
    return float(np.quantile(scores, 1.0 - target_fmr, method="higher"))

def paired_cosine_shift(
    orig_cos: np.ndarray,
    cloaked_cos: np.ndarray,
) -> dict[str, float]:
    """Compute paired cosine shift: cos(cloaked, ref) - cos(original, ref)."""
    orig = np.asarray(orig_cos, dtype=np.float64)
    cloaked = np.asarray(cloaked_cos, dtype=np.float64)
    if orig.shape != cloaked.shape or orig.size == 0:
        raise ValueError("orig_cos and cloaked_cos must have the same non-empty shape.")
    diff = cloaked - orig
    return {
        "mean_shift": float(np.mean(diff)),
        "median_shift": float(np.median(diff)),
        "std_shift": float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0,
    }

def bootstrap_ci_by_identity(
    pair_person_ids: list[str],
    pair_values: np.ndarray,
    *,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_people: int,
    n_photos: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Bootstrap 95% confidence interval by resampling identities, never individual pairs."""
    vals = np.asarray(pair_values, dtype=np.float64)
    if len(pair_person_ids) != vals.size or vals.size == 0:
        raise ValueError("pair_person_ids and pair_values must match and be non-empty.")

    by_id: dict[str, list[int]] = {}
    for idx, pid in enumerate(pair_person_ids):
        by_id.setdefault(pid, []).append(idx)

    identities = sorted(by_id.keys())
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled_ids = rng.choice(identities, size=len(identities), replace=True)
        chosen_indices = [i for pid in sampled_ids for i in by_id[str(pid)]]
        boot_stats[b] = stat_fn(vals[chosen_indices])

    estimate = float(stat_fn(vals))
    ci_low = float(np.quantile(boot_stats, alpha / 2.0))
    ci_high = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    return BootstrapCI(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        counts=SplitCounts(n_people=n_people, n_photos=n_photos, n_pairs=int(vals.size)),
    )

class LogisticCalibrator:
    """Per-model Platt/logistic calibrator mapping cosine similarity to match probability."""

    def __init__(self, prior: float = 0.5, l2_reg: float = 1e-4) -> None:
        self.prior = prior
        self.l2_reg = l2_reg
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self.fitted_: bool = False

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> LogisticCalibrator:
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if x.size != y.size or x.size < 4:
            raise ValueError("Need at least 4 calibration pairs.")

        def loss_fn(params: np.ndarray) -> float:
            w, b = params[0], params[1]
            z = np.clip(w * x + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-12
            nll = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            return float(nll + 0.5 * self.l2_reg * (w * w))

        res = minimize(loss_fn, x0=np.array([5.0, -2.0]), method="BFGS")
        self.coef_ = float(res.x[0])
        self.intercept_ = float(res.x[1])
        self.fitted_ = True
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("Calibrator must be fitted before calling predict_proba.")
        x = np.asarray(scores, dtype=np.float64)
        z = np.clip(self.coef_ * x + self.intercept_, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def expected_calibration_error(
        probs: np.ndarray,
        labels: np.ndarray,
        *,
        n_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error (ECE) on unseen pairs."""
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = p.size
        for i in range(n_bins):
            mask = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
            if np.any(mask):
                ece += (np.sum(mask) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
        return float(ece)
