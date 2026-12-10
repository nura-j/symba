"""Selectivity of the subspace of an operation.

For a subspace S, the energy proportion of a delta is the share of its squared
norm inside S. The selectivity of an operation's subspace is the mean
proportion of the operation's own test deltas, divided by the mean of the
other operations' means.
"""

from typing import Any, Dict

import numpy as np

from symba.core.stats import cohens_d_from_groups
from symba.representation.subspaces import Subspace

EPS = 1e-12


def energy_proportion(deltas: np.ndarray, subspace: Subspace) -> np.ndarray:
    """Share of each delta's squared norm inside the subspace."""
    rows = np.asarray(deltas, dtype=np.float64)
    inside = (subspace.coordinates(rows) ** 2).sum(axis=1)
    return inside / ((rows ** 2).sum(axis=1) + EPS)


def selectivity_ratio(test_deltas: Dict[str, np.ndarray], operation: str,
                      subspace: Subspace) -> Dict[str, Any]:
    """Selectivity of one operation's subspace on the test deltas of all.

    Each other operation counts equally, whatever its number of pairs.
    """
    own = energy_proportion(test_deltas[operation], subspace)
    others = {name: energy_proportion(rows, subspace)
              for name, rows in test_deltas.items() if name != operation}
    other_means = {name: float(values.mean())
                   for name, values in others.items()}
    other_mean = float(np.mean(list(other_means.values())))
    pooled = np.concatenate(list(others.values()))
    own_mean = float(own.mean())
    return {
        "rho": own_mean / (other_mean + EPS),
        "on_mean_q": own_mean,
        "off_macro_mean_q": other_mean,
        "off_mean_q_per_op": other_means,
        "on_n": int(len(own)),
        "off_n": int(len(pooled)),
        "cohens_d": cohens_d_from_groups(own, pooled),
    }
