"""Selectivity of the subspace of an operation.

For a subspace S, the energy proportion of a delta is the share of its squared
norm inside S. The selectivity of an operation's subspace is the mean
proportion of the operation's own test deltas, divided by the mean of the
other operations' means.
"""

import logging
from typing import Any, Dict

import numpy as np

from symba.core.stats import (cohens_d_from_groups, empirical_p_from_null,
                              holm_bonferroni)
from symba.data.pairs import load_dataset
from symba.representation.subspaces import (RepresentationConfig, Subspace,
                                            fit_subspace, operation_deltas,
                                            operation_folds,
                                            random_orthonormal_basis)

EPS = 1e-12
log = logging.getLogger("symba")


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


def selectivity_with_null(test_deltas: Dict[str, np.ndarray],
                          subspaces: Dict[str, Subspace], draws: int = 1000,
                          seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """Selectivity of every operation's subspace, with a one-sided p-value.

    The null distribution comes from random subspaces of the same rank. The
    same random subspaces serve every operation.
    """
    if set(subspaces) != set(test_deltas):
        raise ValueError("subspaces and test deltas need the same operations")
    if len({subspace.basis.shape for subspace in subspaces.values()}) != 1:
        raise ValueError("the subspaces need the same rank and width")
    rank, width = next(iter(subspaces.values())).basis.shape
    observed = {name: selectivity_ratio(test_deltas, name, subspace)
                for name, subspace in subspaces.items()}
    null = {name: np.empty(draws) for name in subspaces}
    rng = np.random.default_rng(seed)
    for draw in range(draws):
        random = Subspace(random_orthonormal_basis(width, rank, rng),
                          np.zeros(rank))
        means = {name: float(energy_proportion(rows, random).mean())
                 for name, rows in test_deltas.items()}
        for name in subspaces:
            others = float(np.mean([mean for other, mean in means.items()
                                    if other != name]))
            null[name][draw] = means[name] / (others + EPS)
    results = {}
    for name, result in observed.items():
        results[name] = {**result, **empirical_p_from_null(
            result["rho"], null[name], alternative="greater")}
        results[name]["observed_minus_null_mean"] = float(
            result["rho"] - null[name].mean())
    return results


def best_layers(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Layer with the highest mean selectivity per component, and the Holm
    correction of the p-values of all operations at these layers."""
    best, p_values = {}, {}
    for component, layers in results.items():
        if not layers:
            continue
        layer = max(layers, key=lambda key: np.mean(
            [result["rho"] for result in layers[key].values()]))
        best[component] = {"layer": int(layer), "mean_rho": float(np.mean(
            [result["rho"] for result in layers[layer].values()]))}
        for name, result in layers[layer].items():
            p_values[f"{component}/{name}"] = result.get("p_value",
                                                         float("nan"))
    return {"best": best, "holm": holm_bonferroni(p_values)}


def selectivity(config: RepresentationConfig, run) -> Dict[str, Any]:
    """Selectivity at every layer and component, and its Holm correction.

    The subspaces are fitted on the training folds of fold 0 and evaluated on
    its test fold.
    """
    data = load_dataset(config)
    folds = operation_folds(config, data)
    results: Dict[str, Any] = {}
    for component in config.components:
        results[component] = {}
        for layer in config.analysed_layers(component):
            deltas = operation_deltas(config, data, component, layer)
            subspaces = {name: fit_subspace(rows[folds[name][0][0]],
                                            config.rank)
                         for name, rows in deltas.items()}
            test = {name: rows[folds[name][0][1]]
                    for name, rows in deltas.items()}
            results[component][str(layer)] = selectivity_with_null(
                test, subspaces, config.null_subspaces, config.seed)
            log.info("%s, layer %d: mean selectivity %.2f", component, layer,
                     np.mean([result["rho"] for result
                              in results[component][str(layer)].values()]))
    run.save_json("selectivity_results.json", results)
    # A separate stage with this file also recorded which other results
    # existed ("available").
    run.save_json("statistics_summary.json", {
        "families": {"selectivity_best_layer": best_layers(results)}})
    return results
