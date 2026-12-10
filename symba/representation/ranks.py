"""Captured energy and classification at several ranks of the subspaces.

The subspaces of the largest rank are fitted once, and the smaller ones are
their first basis vectors.
"""

import json
import logging
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from symba.data.pairs import load_dataset
from symba.representation.classification import _fold_rows, classifier
from symba.representation.selectivity import selectivity_ratio
from symba.representation.subspaces import (Folds, RepresentationConfig,
                                            Subspace, fit_subspace,
                                            operation_deltas, operation_folds)

log = logging.getLogger("symba")


def held_out_energy(subspace: Subspace, test_deltas: np.ndarray) -> float:
    """Share of the energy of the test deltas inside the subspace."""
    rows = np.asarray(test_deltas, dtype=np.float64)
    total = float((rows ** 2).sum())
    if total == 0:
        return 0.0
    return float((subspace.coordinates(rows) ** 2).sum() / total)


def energy_report(train_deltas: np.ndarray, test_deltas: np.ndarray,
                  ranks: List[int]) -> Dict[str, Any]:
    """Spectrum of the fit, and the captured energy of each rank.

    The energy is measured on the training deltas and on the test deltas.
    """
    full = fit_subspace(train_deltas, max(ranks))
    squares = full.singular_values ** 2
    spectrum = (squares / full.total_energy).tolist() \
        if full.total_energy > 0 else []
    return {
        "n_train": int(train_deltas.shape[0]),
        "n_test": int(test_deltas.shape[0]),
        "d_model": int(train_deltas.shape[1]),
        "singular_value_spectrum_ratio": spectrum,
        "per_rank": {str(rank): {
            "in_sample_ev": full.first(rank).captured_energy(),
            "held_out_ev": held_out_energy(full.first(rank), test_deltas),
        } for rank in ranks},
    }


def explained_variance(config: RepresentationConfig, run) -> Dict[str, Any]:
    """Captured energy of each operation's subspace on fold 0."""
    data = load_dataset(config)
    folds = operation_folds(config, data)
    ranks = sorted(set(config.ranks))
    results: Dict[str, Any] = {}
    for component in config.components:
        results[component] = {}
        for layer in config.analysed_layers(component):
            deltas = operation_deltas(config, data, component, layer)
            results[component][str(layer)] = {
                name: energy_report(rows[folds[name][0][0]],
                                    rows[folds[name][0][1]], ranks)
                for name, rows in deltas.items()}
    run.save_json("explained_variance.json", results)
    return results


def classify_ranks(deltas: Dict[str, np.ndarray], folds: Dict[str, Folds],
                   ranks: List[int], seed: int = 42) -> Dict[str, Any]:
    """The classification of the operations at several ranks."""
    ranks = sorted(set(map(int, ranks)))
    if not ranks or ranks[0] < 1:
        raise ValueError("ranks must be positive")
    operations = sorted(deltas)
    n_folds = len(next(iter(folds.values())))
    if any(len(value) != n_folds for value in folds.values()):
        raise ValueError("all operations must have the same number of folds")
    scores = {rank: {"accuracy": [], "balanced": [], "macro_f1": [],
                     "records": []} for rank in ranks}
    for fold in range(n_folds):
        train, train_labels, test, test_labels, tested = _fold_rows(
            deltas, folds, operations, fold)
        if len(test_labels) == 0 or len(set(train_labels.tolist())) < 2:
            continue
        largest = [fit_subspace(train[train_labels == label], ranks[-1])
                   for label in range(len(operations))]
        for rank in ranks:
            subspaces = [subspace.first(rank) for subspace in largest]
            model = classifier(seed)
            model.fit(np.concatenate([subspace.coordinates(train)
                                      for subspace in subspaces], axis=1),
                      train_labels)
            predicted = model.predict(np.concatenate(
                [subspace.coordinates(test) for subspace in subspaces],
                axis=1))
            score = scores[rank]
            score["accuracy"].append(float((predicted == test_labels).mean()))
            score["balanced"].append(float(balanced_accuracy_score(
                test_labels, predicted)))
            score["macro_f1"].append(float(f1_score(
                test_labels, predicted, average="macro")))
            score["records"] += [(operation, bool(true == guess))
                                 for (operation, _), true, guess
                                 in zip(tested, test_labels, predicted)]
    results = {}
    for rank, score in scores.items():
        accuracy = score["accuracy"]
        results[str(rank)] = {
            "feature_mode": "subspace",
            "rank": rank,
            "n_folds": n_folds,
            "operations": operations,
            "chance": 1.0 / len(operations),
            "fold_scores": accuracy,
            "fold_balanced_accuracies": score["balanced"],
            "fold_macro_f1": score["macro_f1"],
            "mean_accuracy": float(np.mean(accuracy)),
            "std_accuracy": float(np.std(accuracy, ddof=1))
            if len(accuracy) > 1 else 0.0,
            "mean_balanced_accuracy": float(np.mean(score["balanced"]))
            if score["balanced"] else float("nan"),
            "mean_macro_f1": float(np.mean(score["macro_f1"]))
            if score["macro_f1"] else float("nan"),
            "per_operation_recall": {
                operation: float(np.mean([correct for name, correct
                                          in score["records"]
                                          if name == operation]))
                for operation in operations
                if any(name == operation for name, _ in score["records"])},
        }
    return results


def rank_sensitivity(config: RepresentationConfig, run) -> Dict[str, Any]:
    """Classification and selectivity at every rank, layer and component.

    The results are saved after every layer; with ``--resume``, layers that
    are in the file already are skipped.
    """
    ranks = sorted(set(config.ranks))
    path = run.dir / "rank_sensitivity.json"
    results: Dict[str, Any] = {}
    if run.resume and path.exists():
        with open(path, encoding="utf-8") as file:
            results = json.load(file)
    data = load_dataset(config)
    folds = operation_folds(config, data)
    for component in config.components:
        results.setdefault(component, {})
        for layer in config.analysed_layers(component):
            if str(layer) in results[component]:
                continue
            deltas = operation_deltas(config, data, component, layer)
            classified = classify_ranks(deltas, folds, ranks, seed=config.seed)
            largest = {name: fit_subspace(rows[folds[name][0][0]], ranks[-1])
                       for name, rows in deltas.items()}
            test = {name: rows[folds[name][0][1]]
                    for name, rows in deltas.items()}
            results[component][str(layer)] = {str(rank): {
                "classification": classified[str(rank)],
                "selectivity_rho": {
                    name: selectivity_ratio(test, name,
                                            subspace.first(rank))["rho"]
                    for name, subspace in largest.items()},
            } for rank in ranks}
            run.save_json("rank_sensitivity.json", results)
            log.info("%s, layer %d done", component, layer)
    run.save_json("rank_sensitivity.json", results)
    return results
