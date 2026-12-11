"""Controls of the classification: the relation and the surface of a pair.

Three operations lead to contradiction and three to neutral, so a component
that encodes the relation could look like one that encodes the operation. The
relation controls measure what is left when the relation is fixed or removed.
The surface control asks how well the text of the prompts alone tells the
operations apart.
"""

from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from symba.core.constants import OPERATION_TO_LABEL
from symba.data.pairs import load_dataset
from symba.representation.classification import (classifier,
                                                  classify_operations)
from symba.representation.selectivity import selectivity_ratio
from symba.representation.subspaces import (Folds, RepresentationConfig,
                                            Subspace, fit_subspace,
                                            operation_deltas, operation_folds)


def relation_groups(operations: List[str]) -> Dict[str, List[str]]:
    """Operations per relation, in the order given."""
    groups: Dict[str, List[str]] = {}
    for operation in operations:
        groups.setdefault(OPERATION_TO_LABEL[operation], []).append(operation)
    return groups


def within_relation_classification(deltas: Dict[str, np.ndarray],
                                   folds: Dict[str, Folds], rank: int,
                                   seed: int = 42) -> Dict[str, Any]:
    """Classification among the operations of one relation."""
    results = {}
    for relation, operations in relation_groups(list(deltas)).items():
        if len(operations) < 2:
            continue
        result = classify_operations(
            {name: deltas[name] for name in operations},
            {name: folds[name] for name in operations}, rank, seed=seed)
        result.pop("per_example")
        results[relation] = result
    return results


def relation_probe(deltas: Dict[str, np.ndarray], folds: Dict[str, Folds],
                   seed: int = 42) -> Dict[str, Any]:
    """Classification of the relation from the full deltas."""
    operations = sorted(deltas)
    relations = sorted({OPERATION_TO_LABEL[name] for name in operations})
    number = {relation: i for i, relation in enumerate(relations)}
    n_folds = len(next(iter(folds.values())))
    scores = []
    for fold in range(n_folds):
        train, train_labels, test, test_labels = [], [], [], []
        for name in operations:
            train_rows, test_rows = folds[name][fold]
            train.append(deltas[name][train_rows])
            test.append(deltas[name][test_rows])
            train_labels += [number[OPERATION_TO_LABEL[name]]] * len(train_rows)
            test_labels += [number[OPERATION_TO_LABEL[name]]] * len(test_rows)
        model = classifier(seed)
        model.fit(np.vstack(train), np.asarray(train_labels))
        predicted = model.predict(np.vstack(test))
        scores.append(float((predicted == np.asarray(test_labels)).mean()))
    return {"labels": relations, "chance": 1.0 / len(relations),
            "fold_scores": scores, "mean_accuracy": float(np.mean(scores)),
            "std_accuracy": float(np.std(scores, ddof=1))
            if n_folds > 1 else 0.0}


def relation_subspace(train_deltas: Dict[str, np.ndarray],
                      rank: int = 2) -> Subspace:
    """Subspace of the mean deltas of the relations.

    The relation means are centred before the SVD. With two relations they
    differ along one direction, and the second basis vector belongs to a
    singular value of zero.
    """
    means = np.asarray([
        np.vstack([train_deltas[name] for name in operations]).mean(axis=0)
        for _, operations in sorted(relation_groups(list(train_deltas))
                                    .items())])
    return fit_subspace(means - means.mean(axis=0), rank)


def remove_subspace(rows: np.ndarray, subspace: Subspace) -> np.ndarray:
    """Rows without their part inside the subspace."""
    return rows - subspace.coordinates(rows) @ subspace.basis


def residualised_selectivity(train_deltas: Dict[str, np.ndarray],
                             test_deltas: Dict[str, np.ndarray], rank: int,
                             relation_rank: int = 2) -> Dict[str, Any]:
    """Selectivity before and after the relation subspace is removed."""
    relation = relation_subspace(train_deltas, relation_rank)
    train_rest = {name: remove_subspace(rows, relation)
                  for name, rows in train_deltas.items()}
    test_rest = {name: remove_subspace(rows, relation)
                 for name, rows in test_deltas.items()}
    return {name: {
        "rho_raw": selectivity_ratio(
            test_deltas, name, fit_subspace(train_deltas[name], rank))["rho"],
        "rho_residualised": selectivity_ratio(
            test_rest, name, fit_subspace(train_rest[name], rank))["rho"],
    } for name in sorted(train_deltas)}


def relation_direction_classification(deltas: Dict[str, np.ndarray],
                                      folds: Dict[str, Folds],
                                      relation_rank: int = 2,
                                      seed: int = 42) -> Dict[str, Any]:
    """Classification of the operations from the relation subspace only."""
    operations = sorted(deltas)
    n_folds = len(next(iter(folds.values())))
    scores = []
    for fold in range(n_folds):
        relation = relation_subspace(
            {name: deltas[name][folds[name][fold][0]] for name in operations},
            relation_rank)
        train, train_labels, test, test_labels = [], [], [], []
        for label, name in enumerate(operations):
            train_rows, test_rows = folds[name][fold]
            train.append(relation.coordinates(deltas[name][train_rows]))
            test.append(relation.coordinates(deltas[name][test_rows]))
            train_labels += [label] * len(train_rows)
            test_labels += [label] * len(test_rows)
        model = classifier(seed)
        model.fit(np.vstack(train), np.asarray(train_labels))
        predicted = model.predict(np.vstack(test))
        scores.append(float((predicted == np.asarray(test_labels)).mean()))
    return {"chance": 1.0 / len(operations), "fold_scores": scores,
            "mean_accuracy": float(np.mean(scores)),
            "std_accuracy": float(np.std(scores, ddof=1))
            if n_folds > 1 else 0.0,
            "label_rank": int(relation_rank)}


def label_controls(config: RepresentationConfig, run) -> Dict[str, Any]:
    """The relation controls at every layer and component.

    The residualised selectivity uses the first fold as test fold.
    """
    data = load_dataset(config)
    folds = operation_folds(config, data)
    results: Dict[str, Any] = {}
    for component in config.components:
        results[component] = {}
        for layer in config.analysed_layers(component):
            deltas = operation_deltas(config, data, component, layer)
            train = {name: rows[folds[name][0][0]]
                     for name, rows in deltas.items()}
            test = {name: rows[folds[name][0][1]]
                    for name, rows in deltas.items()}
            results[component][str(layer)] = {
                "within_label": within_relation_classification(
                    deltas, folds, config.rank, seed=config.seed),
                "label_probe": relation_probe(deltas, folds,
                                              seed=config.seed),
                "residualised_selectivity": residualised_selectivity(
                    train, test, config.rank),
                "label_direction_features": relation_direction_classification(
                    deltas, folds, seed=config.seed),
            }
    run.save_json("label_controls.json", results)
    return results


def surface_features(clean: str, corrupted: str, original_span: str,
                     modified_span: str) -> List[float]:
    """Length difference of the prompts, word overlap, lengths of the spans."""
    clean_words = set(clean.lower().split())
    corrupted_words = set(corrupted.lower().split())
    union = clean_words | corrupted_words
    return [len(corrupted) - len(clean),
            len(clean_words & corrupted_words) / len(union) if union else 0.0,
            len(original_span), len(modified_span)]


def surface_fold_predictions(data: Dict[str, Any], folds: Dict[str, Folds]
                             ) -> Dict[tuple, int]:
    """Predicted operation of every test pair from the text alone, with the
    pair folds of the other analyses; keys are (operation, row)."""
    operations = sorted(data)
    features = {name: np.asarray([surface_features(
        str(pair["clean"]), str(pair["corrupted"]),
        str(pair["original_span"]), str(pair["modified_span"]))
        for _, pair in data[name].iterrows()]) for name in operations}
    predicted: Dict[tuple, int] = {}
    for fold in range(len(next(iter(folds.values())))):
        train = np.vstack([features[name][folds[name][fold][0]]
                           for name in operations])
        labels = np.concatenate([[label] * len(folds[name][fold][0])
                                 for label, name in enumerate(operations)])
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        model.fit(train, labels)
        for name in operations:
            rows = folds[name][fold][1]
            if len(rows):
                for row, guess in zip(rows, model.predict(
                        features[name][rows])):
                    predicted[(name, int(row))] = int(guess)
    return predicted


def surface_controls(config: RepresentationConfig, run) -> Dict[str, Any]:
    """Cross-validated classification of the operations from the text alone.

    The folds are stratified and drawn with the split seed; they are not the
    folds of the other analyses.
    """
    features, labels = [], []
    for label, (_, pairs) in enumerate(load_dataset(config).items()):
        for _, pair in pairs.iterrows():
            features.append(surface_features(
                str(pair["clean"]), str(pair["corrupted"]),
                str(pair["original_span"]), str(pair["modified_span"])))
            labels.append(label)
    features, labels = np.asarray(features), np.asarray(labels)
    folds = StratifiedKFold(n_splits=config.cv_folds, shuffle=True,
                            random_state=config.split_seed)
    scores = cross_val_score(
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        features, labels, cv=folds)
    results = {
        "features": ["length_diff", "token_jaccard", "original_span_len",
                     "modified_span_len"],
        "fold_scores": scores.tolist(),
        "mean_accuracy": float(scores.mean()),
        "chance": 1.0 / len(config.operations),
        "n": int(len(labels)),
    }
    run.save_json("surface_controls.json", results)
    return results
