# Representations

This guide describes the analyses of the activation differences: for each pair, the activation of the corrupted prompt minus that of the clean prompt, at the last token. They read the activations saved by `extract_activations` ([models.md](models.md#activations)) and the folds ([data.md](data.md#folds)), and run on the CPU.

## Subspace of an operation

The subspace of an operation at one layer is spanned by the first right singular vectors of its differences: four by default (`--rank`). The differences are not centred, which keeps their mean change inside the subspace. Subspaces are always fitted on the training folds.

## Classification

```bash
python -m symba.scripts.classification --model qwen_1_7b
```

The command trains a classifier to tell the six operations apart from the differences, at every layer and component in the cache. Each pair is described by its coordinates in the subspaces of all six operations, 24 numbers with rank 4, which gives every pair the same features. The classifier is a logistic regression with standardised features and balanced class weights, and it is evaluated on each of the five folds after training on the other four.

Two comparisons are computed beside it: the same classifier on the full differences, and on coordinates in random subspaces of the same rank (ten draws).

The results are in `results/partial/qwen_1_7b/classification/`:

| File | Content |
| --- | --- |
| `classification_results.json` | per component and layer: `subspace`, `raw_delta_baseline` and `random_subspace_control` |
| `predictions.npz` | per component and layer, one row per pair: true operation, row of the pair, fold, predicted operation |

`subspace` and `raw_delta_baseline` hold the accuracy, balanced accuracy and macro F1 of each fold, their means, and the recall per operation. Operations are numbered in alphabetical order. `random_subspace_control` holds the accuracy and balanced accuracy of every draw, with their mean and spread.

## Tests of the classification

```bash
python -m symba.scripts.classification_stats --model qwen_1_7b
```

At the layer of the residual stream with the best balanced accuracy, the command computes:

- 95% bootstrap intervals of the balanced accuracy over the test predictions of all folds, for the subspace features and for the differences;
- a permutation test: the operation labels are shuffled inside the training folds, the subspaces and the classifier are fitted again, and the balanced accuracy is compared with the observed one.

The permutation test fits the subspaces with randomized SVD, because it fits them 30,000 times with the defaults; the observed value with the exact fit is reported beside it. The command needs the results of `classification` unless the layer is given with `--stats-layer`. The results are in `classification_stats/classification_stats.json`.

## Relation controls

Negation, antonymy and quantification lead to contradiction, and the other three operations to neutral. A component that encodes only the relation could then look like one that encodes the operation. These controls measure what is left when the relation is fixed or removed:

```bash
python -m symba.scripts.label_controls --model qwen_1_7b
```

The command writes `label_controls/label_controls.json`, with four results per component and layer:

| Key | Control |
| --- | --- |
| `within_label` | the classification above, among the three operations of one relation |
| `label_probe` | classification of the relation from the full differences, with the same classifier |
| `residualised_selectivity` | selectivity of each operation's subspace (see below) before and after the relation subspace is removed from all differences; fold 0 is the test fold |
| `label_direction_features` | classification of the six operations from coordinates in the relation subspace alone |

The relation subspace is fitted on the training folds: the mean difference of each relation, centred, gives its first basis vector. It has two basis vectors, and with two relations the second one belongs to a singular value of zero.

The selectivity of an operation's subspace is the mean share of its test differences' squared norm that lies inside the subspace, divided by the same share averaged over the other operations, each operation counting equally.

## Surface control

```bash
python -m symba.scripts.surface_controls --model qwen_1_7b
```

The command asks how well the text alone tells the operations apart. Each pair is described by four numbers: the length difference of the two prompts, the word overlap of the two prompts, and the lengths of the replaced span and of its replacement. A logistic regression is evaluated with five stratified folds drawn with the split seed, which are not the folds of the other analyses. The command needs only the pairs and writes `surface_controls/surface_controls.json`.

## Use in Python

```python
from symba.data import load_dataset
from symba.representation import (RepresentationConfig, classify_operations,
                                  fit_subspace, operation_deltas,
                                  operation_folds)

config = RepresentationConfig(model="qwen_1_7b")
data = load_dataset(config)
folds = operation_folds(config, data)
deltas = operation_deltas(config, data, "resid_post", 2)

train, _ = folds["negation"][0]
subspace = fit_subspace(deltas["negation"][train], rank=4)
print(subspace.basis.shape)

result = classify_operations(deltas, folds, rank=4)
print(result["mean_balanced_accuracy"], result["per_operation_recall"])
```

`operation_deltas` returns one array per operation, with the pairs in the order of `data`, and `operation_folds` the training and test rows of every fold.

## Options

`classification`, `classification_stats`, `label_controls` and `surface_controls` have the [options of every script that runs a model](models.md#options) and these:

| Option | Default | Meaning |
| --- | --- | --- |
| `--components` | resid_post attn_out mlp_out | activations to analyse |
| `--layers` | all | layers to analyse (default: all in the cache) |
| `--rank` | 4 | dimensions of the subspace of an operation |
| `--random-controls` | 10 | random subspaces the classification is compared with |
| `--stats-component` | resid_post | activation of the classification tests |
| `--stats-layer` | best | layer of the classification tests |
| `--bootstrap-samples` | 10000 | samples of the bootstrap |
| `--permutations` | 1000 | label permutations of the classification test |

`--seed` sets the seed of the classifier, of the random subspaces, of the bootstrap and of the permutations.
