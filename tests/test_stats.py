"""
Purpose : Test the statistics helpers against textbook formulas and hand-worked
          examples.
Author  : Vijval Rallan
Date    : 2026-11-29
Checks  : the clustered SE equals the usual SE with one item per cluster, and
          widens when items in a cluster agree; weighted mean; Holm adjustment
          matches a hand calculation; kappa for perfect and chance agreement;
          sensitivity and specificity; bootstrap ranks find a clear winner.
Run     : uv run pytest tests/test_stats.py
          uv run pytest            (all tests)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analystbench.stats import agreement_table, bootstrap_ranks, clustered_mean, cohen_kappa, holm, score_ci


def test_clustered_se_with_singleton_clusters_is_the_usual_se():
    x = np.array([0, 1, 1, 0, 1, 1, 1, 0.5, 0.25, 1.0])
    m, se = clustered_mean(x, np.arange(len(x)))
    assert m == pytest.approx(x.mean())
    assert se == pytest.approx(x.std(ddof=1) / np.sqrt(len(x)))


def test_clustering_widens_se_when_items_in_a_cluster_agree():
    x = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
    _, se_items = clustered_mean(x, np.arange(12))
    _, se_pairs = clustered_mean(x, np.repeat(np.arange(6), 2))  # pairs share an outcome
    assert se_pairs > se_items


def test_weighted_mean():
    m, _ = clustered_mean([1, 0, 0, 0], [0, 1, 2, 3], weights=[3, 1, 1, 1])
    assert m == pytest.approx(0.5)


def test_holm_matches_hand_calculation():
    # p = .01, .04, .03 -> sorted .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .03, .06, .06
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_kappa_perfect_and_chance():
    a = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=bool)
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(a, ~a) == pytest.approx(-1.0)


def test_agreement_table_sensitivity_specificity():
    human = [True, True, True, False, False]
    judge = [True, True, False, True, False]
    t = agreement_table(human, judge)
    assert t["sensitivity"] == pytest.approx(2 / 3)
    assert t["specificity"] == pytest.approx(1 / 2)
    assert t["agreement"] == pytest.approx(3 / 5)


def test_bootstrap_ranks_clear_winner():
    rng = np.random.default_rng(0)
    n = 40
    scores = pd.DataFrame(
        {"good": rng.uniform(0.8, 1, n), "bad": rng.uniform(0, 0.2, n)}, index=[f"i{k}" for k in range(n)]
    )
    w = pd.Series(1.0, index=scores.index)
    strata = pd.Series(["s"] * n, index=scores.index)
    clusters = pd.Series(np.arange(n) // 2, index=scores.index)
    r = bootstrap_ranks(scores, w, strata, clusters, n_boot=200).set_index("model")
    assert r.loc["good", "rank"] == 1 and r.loc["good", "rank_hi"] == 1


def test_score_ci_stays_inside_zero_and_one():
    lo, hi, how = score_ci(0.979, 0.0128, 116)  # Opus overall: the normal upper limit is 100.4%
    assert hi == 1.0 and lo > 0.9 and how.startswith("normal")
    lo, hi, how = score_ci(0.02, 0.02, 24)
    assert lo == 0.0


def test_score_ci_perfect_score_uses_rule_of_three():
    lo, hi, how = score_ci(1.0, 0.0, 24)
    assert how == "rule of three" and hi == 1.0 and abs(lo - (1 - 3 / 24)) < 1e-12
