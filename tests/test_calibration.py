"""Tests for identity splitting, 0.1% FMR thresholds, calibration, and identity bootstrap."""

from __future__ import annotations

import numpy as np

from blinkme.score.calibration import (
    LogisticCalibrator,
    PhotoRecord,
    bootstrap_ci_by_identity,
    compute_fmr_threshold,
    generate_impostor_pairs,
    paired_cosine_shift,
    split_by_identity,
)

def test_person_level_splitting_has_zero_overlap() -> None:
    records = [PhotoRecord(person_id=f"p{i}", photo_id=f"p{i}_{j}") for i in range(30) for j in range(4)]
    s_th, s_cal, s_test = split_by_identity(records, seed=7)

    ids_th = {r.person_id for r in s_th}
    ids_cal = {r.person_id for r in s_cal}
    ids_test = {r.person_id for r in s_test}

    assert ids_th.isdisjoint(ids_cal)
    assert ids_th.isdisjoint(ids_test)
    assert ids_cal.isdisjoint(ids_test)
    assert len(ids_th) + len(ids_cal) + len(ids_test) == 30

def test_generate_impostor_pairs_and_known_fmr_threshold() -> None:
    records = [PhotoRecord(person_id=f"p{i}", photo_id=f"p{i}_{j}") for i in range(5) for j in range(2)]
    pairs = generate_impostor_pairs(records)
    assert len(pairs) == 40
    assert all(a.person_id != b.person_id for a, b in pairs)

    scores = np.arange(1000, dtype=np.float64) / 1000.0
    thresh = compute_fmr_threshold(scores, target_fmr=0.001)
    assert np.isclose(thresh, 0.999)

def test_calibrator_and_paired_cosine_shift() -> None:
    rng = np.random.default_rng(123)
    gen = rng.normal(0.75, 0.08, size=500)
    imp = rng.normal(0.10, 0.08, size=500)
    scores = np.concatenate([gen, imp])
    labels = np.concatenate([np.ones(500), np.zeros(500)])

    cal = LogisticCalibrator().fit(scores, labels)
    unseen_scores = np.array([0.85, 0.05])
    probs = cal.predict_proba(unseen_scores)
    assert probs[0] > 0.95
    assert probs[1] < 0.05

    ece = LogisticCalibrator.expected_calibration_error(cal.predict_proba(scores), labels)
    assert ece < 0.05

    orig = np.array([0.80, 0.70, 0.60])
    cloaked = np.array([0.20, 0.30, 0.10])
    shift = paired_cosine_shift(orig, cloaked)
    assert np.isclose(shift["mean_shift"], -0.50)
    assert np.isclose(shift["median_shift"], -0.50)

def test_bootstrap_ci_by_identity_known_answer() -> None:
    pids = [f"id{i}" for i in range(10) for _ in range(2)]
    vals = np.array([float(i) for i in range(10) for _ in range(2)], dtype=np.float64)
    ci = bootstrap_ci_by_identity(pids, vals, n_people=10, n_photos=20, n_boot=500, seed=1)
    assert np.isclose(ci.estimate, 4.5)
    assert ci.ci_low < ci.estimate < ci.ci_high
    assert ci.counts.n_people == 10
    assert ci.counts.n_photos == 20
    assert ci.counts.n_pairs == 20
