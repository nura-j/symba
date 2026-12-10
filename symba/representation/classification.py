"""Classification of the operation of a pair from its activation difference.

The subspaces are fitted on the training folds only. Every pair gets the same
features: its coordinates in the subspaces of all operations.
"""

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd

from symba.core.run import require_file
from symba.data.pairs import load_dataset
from symba.representation.subspaces import (Folds, RepresentationConfig,
                                            Subspace, fit_subspace,
                                            operation_deltas, operation_folds,
                                            random_orthonormal_basis)

FEATURES = ("subspace", "raw", "random_subspace")
log = logging.getLogger("symba")


def classifier(seed: int):
    """Standardised logistic regression with balanced class weights."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, random_state=seed,
                           class_weight="balanced"))


def _fold_rows(deltas: Dict[str, np.ndarray], folds: Dict[str, Folds],
               operations: List[str], fold: int):
    """Training and test rows of one fold, with the operation as label."""
    train, test, train_labels, test_labels, tested = [], [], [], [], []
    for label, operation in enumerate(operations):
        train_rows, test_rows = folds[operation][fold]
        train.append(deltas[operation][train_rows])
        test.append(deltas[operation][test_rows])
        train_labels += [label] * len(train_rows)
        test_labels += [label] * len(test_rows)
        tested += [(operation, int(row)) for row in test_rows]
    return (np.vstack(train), np.asarray(train_labels), np.vstack(test),
            np.asarray(test_labels), tested)


def classify_operations(deltas: Dict[str, np.ndarray],
                        folds: Dict[str, Folds], rank: int, seed: int = 42,
                        features: str = "subspace",
                        rng: Optional[np.random.Generator] = None
                        ) -> Dict[str, Any]:
    """Cross-validated classification of the operations.

    ``features`` is ``subspace`` (coordinates in the fitted subspaces of all
    operations), ``raw`` (the deltas) or ``random_subspace`` (coordinates in
    random subspaces of the same rank, drawn with ``rng``).
    """
    if features not in FEATURES:
        raise ValueError(f"unknown features {features!r}; choose from "
                         f"{FEATURES}")
    operations = sorted(deltas)
    n_folds = len(next(iter(folds.values())))
    if any(len(value) != n_folds for value in folds.values()):
        raise ValueError("all operations must have the same number of folds")
    rng = rng or np.random.default_rng(seed)
    width = next(iter(deltas.values())).shape[1]

    accuracy, balanced, macro_f1, records = [], [], [], []
    for fold in range(n_folds):
        train, train_labels, test, test_labels, tested = _fold_rows(
            deltas, folds, operations, fold)
        if len(test_labels) == 0 or len(set(train_labels.tolist())) < 2:
            continue
        if features != "raw":
            if features == "subspace":
                subspaces = [fit_subspace(train[train_labels == label], rank)
                             for label in range(len(operations))]
            else:
                subspaces = [Subspace(random_orthonormal_basis(width, rank,
                                                               rng),
                                      np.zeros(rank))
                             for _ in operations]
            train = np.concatenate([subspace.coordinates(train)
                                    for subspace in subspaces], axis=1)
            test = np.concatenate([subspace.coordinates(test)
                                   for subspace in subspaces], axis=1)
        model = classifier(seed)
        model.fit(train, train_labels)
        predicted = model.predict(test)
        accuracy.append(float((predicted == test_labels).mean()))
        balanced.append(float(balanced_accuracy_score(test_labels, predicted)))
        macro_f1.append(float(f1_score(test_labels, predicted,
                                       average="macro")))
        records += [{"operation": operation, "index": row, "fold": fold,
                     "true": int(true), "pred": int(guess),
                     "correct": bool(true == guess)}
                    for (operation, row), true, guess
                    in zip(tested, test_labels, predicted)]

    spread = (lambda values: float(np.std(values, ddof=1))
              if n_folds > 1 else 0.0)
    return {
        "feature_mode": features,
        "rank": int(rank),
        "n_folds": n_folds,
        "operations": operations,
        "chance": 1.0 / len(operations),
        "fold_scores": accuracy,
        "fold_balanced_accuracies": balanced,
        "fold_macro_f1": macro_f1,
        "mean_accuracy": float(np.mean(accuracy)),
        "std_accuracy": spread(accuracy),
        "mean_balanced_accuracy": float(np.mean(balanced)),
        "std_balanced_accuracy": spread(balanced),
        "mean_macro_f1": float(np.mean(macro_f1)),
        "per_operation_recall": {
            operation: float(np.mean([record["correct"] for record in records
                                      if record["operation"] == operation]))
            for operation in operations
            if any(record["operation"] == operation for record in records)},
        "per_example": records,
    }


def random_subspace_controls(deltas: Dict[str, np.ndarray],
                             folds: Dict[str, Folds], rank: int, draws: int,
                             seed: int = 42) -> Dict[str, Any]:
    """Accuracies of the classification with random subspaces."""
    accuracy, balanced = [], []
    for draw in range(draws):
        draw_seed = seed + 1000 * draw
        result = classify_operations(
            deltas, folds, rank, seed=draw_seed, features="random_subspace",
            rng=np.random.default_rng(draw_seed))
        accuracy.append(result["mean_accuracy"])
        balanced.append(result["mean_balanced_accuracy"])
    accuracy, balanced = np.asarray(accuracy), np.asarray(balanced)
    return {
        "accuracies": accuracy.tolist(),
        "balanced_accuracies": balanced.tolist(),
        "mean": float(accuracy.mean()),
        "std": float(accuracy.std(ddof=1)),
        "min": float(accuracy.min()),
        "max": float(accuracy.max()),
        "mean_balanced": float(balanced.mean()),
        "std_balanced": float(balanced.std(ddof=1)),
        "n_seeds": int(draws),
    }


def classification(config: RepresentationConfig, run) -> Dict[str, Any]:
    """Classification at every layer and component, with its controls.

    The predictions for every test pair are saved in ``predictions.npz``: one
    array per component and layer, with the columns true operation, row of
    the pair, fold and predicted operation.
    """
    data = load_dataset(config)
    folds = operation_folds(config, data)
    results: Dict[str, Any] = {}
    predictions = {}
    for component in config.components:
        results[component] = {}
        for layer in config.analysed_layers(component):
            deltas = operation_deltas(config, data, component, layer)
            subspace = classify_operations(deltas, folds, config.rank,
                                           seed=config.seed)
            raw = classify_operations(deltas, folds, config.rank,
                                      seed=config.seed, features="raw")
            controls = random_subspace_controls(
                deltas, folds, config.rank, config.random_controls,
                seed=config.seed)
            # np.save(... per_example_{component}_layer{layer}.npy,
            #         np.array(per_ex, dtype=object), allow_pickle=True)
            # wrote one pickled file per layer.
            predictions[f"{component}_layer{layer}"] = np.array(
                [[record["true"], record["index"], record["fold"],
                  record["pred"]] for record in subspace.pop("per_example")])
            raw.pop("per_example")
            results[component][str(layer)] = {
                "subspace": subspace,
                "raw_delta_baseline": raw,
                "random_subspace_control": controls,
            }
            log.info("%s, layer %d: balanced accuracy %.3f", component,
                     layer, subspace["mean_balanced_accuracy"])
    np.savez_compressed(run.path("predictions.npz"), **predictions)
    run.save_json("classification_results.json", results)
    return results


def balanced_accuracy(true: np.ndarray, predicted: np.ndarray,
                      classes: int) -> float:
    """Mean recall over the classes that occur in ``true``."""
    return float(np.mean([(predicted[true == label] == label).mean()
                          for label in range(classes)
                          if (true == label).any()]))


def bootstrap_interval(records: List[Dict], classes: int, samples: int,
                       rng: np.random.Generator) -> Dict[str, Any]:
    """Balanced accuracy of the test predictions, with a 95% interval."""
    true = np.array([record["true"] for record in records])
    predicted = np.array([record["pred"] for record in records])
    values = np.empty(samples)
    for sample in range(samples):
        rows = rng.integers(0, len(true), len(true))
        values[sample] = balanced_accuracy(true[rows], predicted[rows],
                                           classes)
    return {"point": balanced_accuracy(true, predicted, classes),
            "ci_lo": float(np.percentile(values, 2.5)),
            "ci_hi": float(np.percentile(values, 97.5)),
            "n_boot": int(samples), "n_examples": int(len(true))}


def _randomized_accuracy(deltas: Dict[str, np.ndarray],
                         folds: Dict[str, Folds], rank: int, seed: int,
                         rng: np.random.Generator,
                         shuffle: bool = False) -> float:
    """Mean balanced accuracy over the folds, with randomized SVD.

    With ``shuffle``, the operation labels are permuted inside the training
    rows before the subspaces and the classifier are fitted.
    """
    operations = sorted(deltas)
    scores = []
    for fold in range(len(next(iter(folds.values())))):
        train, train_labels, test, test_labels, _ = _fold_rows(
            deltas, folds, operations, fold)
        if shuffle:
            train_labels = rng.permutation(train_labels)
        bases = []
        for label in range(len(operations)):
            _, _, vectors = randomized_svd(
                np.asarray(train[train_labels == label], dtype=np.float64),
                rank, n_iter=7, random_state=int(rng.integers(2**31)))
            bases.append(vectors.T)
        basis = np.hstack(bases)
        model = classifier(seed)
        model.fit(train @ basis, train_labels)
        scores.append(balanced_accuracy(test_labels,
                                        model.predict(test @ basis),
                                        len(operations)))
    return float(np.mean(scores))


def best_layer(config: RepresentationConfig, component: str) -> int:
    """Layer with the best balanced accuracy in the classification results."""
    path = require_file(
        config.stage_dir("classification") / "classification_results.json",
        f"python -m symba.scripts.classification --model {config.model}")
    with open(path, encoding="utf-8") as file:
        layers = json.load(file)[component]
    return int(max(layers, key=lambda layer:
                   layers[layer]["subspace"]["mean_balanced_accuracy"]))


def classification_stats(config: RepresentationConfig, run) -> Dict[str, Any]:
    """Bootstrap intervals and a label permutation test at one layer.

    The permutation test fits the subspaces with randomized SVD, which takes
    a fraction of the time of the exact fit; the exact value is reported
    beside it.
    """
    component = config.stats_component
    layer = (config.stats_layer if config.stats_layer >= 0
             else best_layer(config, component))
    log.info("%s, layer %d", component, layer)
    data = load_dataset(config)
    folds = operation_folds(config, data)
    deltas = operation_deltas(config, data, component, layer)
    operations = sorted(deltas)
    rng = np.random.default_rng(config.seed)
    results: Dict[str, Any] = {"component": component, "layer": layer,
                               "rank": int(config.rank),
                               "operations": operations}
    for features in ("subspace", "raw"):
        result = classify_operations(deltas, folds, config.rank,
                                     seed=config.seed, features=features)
        results[f"{features}_bootstrap"] = bootstrap_interval(
            result["per_example"], len(operations), config.bootstrap_samples,
            rng)
        results[f"{features}_mean_balanced_accuracy"] = \
            result["mean_balanced_accuracy"]
    observed = _randomized_accuracy(deltas, folds, config.rank, config.seed,
                                    rng)
    null = np.empty(config.permutations)
    for permutation in range(config.permutations):
        null[permutation] = _randomized_accuracy(
            deltas, folds, config.rank, config.seed, rng, shuffle=True)
        if (permutation + 1) % 50 == 0:
            log.info("permutation %d of %d", permutation + 1,
                     config.permutations)
    results["permutation_test"] = {
        "statistic": "mean fold balanced accuracy, subspace features",
        "observed_randomized_svd": observed,
        "observed_exact_pipeline": results["subspace_mean_balanced_accuracy"],
        "null_mean": float(null.mean()), "null_std": float(null.std()),
        "null_max": float(null.max()), "n_perm": int(config.permutations),
        "p_value_one_sided": float((1 + (null >= observed).sum())
                                   / (1 + config.permutations)),
    }
    run.save_json("classification_stats.json", results)
    return results
