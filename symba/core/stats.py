"""Bootstrap intervals, permutation tests and Holm correction."""

from typing import Dict, Sequence

import numpy as np


def bootstrap_mean_ci(x: Sequence[float], n_boot: int = 10000,
                      ci: float = 95.0, seed: int = 42) -> Dict:
    """Mean of ``x`` with a percentile bootstrap interval; NaNs are dropped."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    alpha = (100.0 - ci) / 2.0
    return {
        "mean": float(x.mean()),
        "lo": float(np.percentile(means, alpha)),
        "hi": float(np.percentile(means, 100.0 - alpha)),
        "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "n": int(len(x)),
        "n_boot": int(n_boot),
        "ci": float(ci),
    }


def paired_permutation_test(x: Sequence[float], y: Sequence[float],
                            n_perm: int = 10000, seed: int = 42,
                            alternative: str = "greater") -> Dict:
    """Sign-flip permutation test on the mean of ``x - y``.

    ``alternative`` is ``greater``, ``less`` or ``two-sided``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("paired samples must have equal length")
    d = x - y
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {"p_value": np.nan, "observed": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    if alternative == "greater":
        extreme = null >= obs
    elif alternative == "less":
        extreme = null <= obs
    elif alternative == "two-sided":
        extreme = np.abs(null) >= abs(obs)
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    p = (np.sum(extreme) + 1) / (n_perm + 1)
    return {"p_value": float(p), "observed": float(obs), "n": int(len(d)),
            "n_perm": int(n_perm), "alternative": alternative}


def empirical_p_from_null(observed: float, null: Sequence[float],
                          alternative: str = "greater") -> Dict:
    """One-sided p-value of ``observed`` against a sample from the null.

    ``alternative`` is ``greater`` or ``less``. The result also holds a
    summary of the null sample.
    """
    if alternative not in ("greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")
    null = np.asarray(null, dtype=np.float64)
    null = null[~np.isnan(null)]
    n = len(null)
    if n == 0:
        return {"p_value": np.nan, "n_null": 0}
    extreme = null >= observed if alternative == "greater" else null <= observed
    return {
        "p_value": float((np.sum(extreme) + 1) / (n + 1)),
        "observed": float(observed),
        "null_mean": float(null.mean()),
        "null_std": float(null.std(ddof=1)) if n > 1 else 0.0,
        "null_q05": float(np.percentile(null, 5)),
        "null_q50": float(np.percentile(null, 50)),
        "null_q95": float(np.percentile(null, 95)),
        "null_min": float(null.min()),
        "null_max": float(null.max()),
        "n_null": int(n),
        "alternative": alternative,
    }


def cohens_d_from_groups(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d of two groups with the pooled standard deviation."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                     / (na + nb - 2))
    if pooled == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled)


def holm_bonferroni(pvals: Dict[str, float],
                    alpha: float = 0.05) -> Dict[str, Dict]:
    """Holm correction of a family of named p-values; NaNs are not tested."""
    tested = sorted(((name, p) for name, p in pvals.items()
                     if p is not None and not np.isnan(p)),
                    key=lambda item: item[1])
    out: Dict[str, Dict] = {}
    previous = 0.0
    for i, (name, p) in enumerate(tested):
        adjusted = max(min(1.0, (len(tested) - i) * p), previous)
        previous = adjusted
        out[name] = {"p_raw": float(p), "p_holm": float(adjusted),
                     "significant": bool(adjusted < alpha)}
    for name in pvals:
        if name not in out:
            out[name] = {"p_raw": float("nan"), "p_holm": float("nan"),
                         "significant": False}
    return out


def summary_stats(x: Sequence[float]) -> Dict:
    """Size, mean, standard deviation, range and median; NaNs are dropped."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), "max": float(x.max()),
            "median": float(np.median(x))}
