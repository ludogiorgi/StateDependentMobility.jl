"""Numerical checks for Appendix S6. Run after fitting, before simulation."""

import numpy as np
from fit import gram, select
from study import keys, seeds, summary
from systems import mineig


def check_gram():
    # Test the low-rank and lag-block formulas against direct dense solves.
    rng = np.random.default_rng(77)
    U = rng.normal(size=(5, 12))
    Z = rng.normal(size=(12, 4))
    v = (U**2).sum(axis=0)
    v[0] += 1  # exercise the variance floor
    blocks = np.arange(12) // 3
    for method in ("full", "block"):
        for alpha in (0.01, 0.8, 1.0):
            cov = (1 - alpha) * (U.T @ U)
            if method == "block":
                cov[blocks[:, None] != blocks] = 0
            np.fill_diagonal(cov, v)
            expected = Z.T @ np.linalg.solve(cov, Z)
            np.testing.assert_allclose(
                gram(Z, U, v, method, alpha, 3), expected, rtol=1e-10, atol=1e-10
            )


def check_partition(case, seed):
    a = summary(case, seed)
    assert np.isfinite(a["outer"]).all() and np.isfinite(a["fiterr"]).all()
    assert a["conv"][:, :, 1].max() <= 2e-6
    n = 36 if case.startswith("d") else 72
    np.testing.assert_array_equal(np.bincount(a["folds"]), np.full(6, n // 6))
    if seed == 0:
        np.testing.assert_array_equal(a["folds"], np.arange(n) % 6)
    for i in range(6):
        chosen = select(a["inner"][i, np.arange(6) != i])
        np.testing.assert_array_equal(chosen, a["sel"][i])
        np.testing.assert_array_equal(a["scores"][i, chosen], a["outer"][i])
    np.testing.assert_array_equal(select(a["scores"]), a["final"])
    for j in a["final"]:
        bound = 0.001 if case.startswith("d") else 0
        assert np.min(mineig(a["c"][j], a["p"])) >= bound - 2e-8


if __name__ == "__main__":
    check_gram()
    for case in keys:
        for seed in seeds if case in ("d", "s") else [0]:
            check_partition(case, seed)
    print("GLS weights, folds, selection, convergence and positivity verified.")
