# Interventions

This guide describes the analyses that change the activations of the model and measure what happens to its answer, and the attribution of the answer to the layers. They run the model, preferably on a GPU, and read the activation differences saved by `extract_activations` ([models.md](models.md#activations)) and the folds ([data.md](data.md#folds)).

## Steering

A steering direction is fitted on the training pairs of fold 0 of an operation, at one layer of the residual stream, and added at the last token of held-out prompts. Forward steering adds it to the clean prompt and should move the model toward the answer of the corrupted prompt. Inverse steering subtracts it from the corrupted prompt and should move the model back to the answer of the clean prompt.

The outcome is the change of the margin: the logit of the corrupted prompt's answer minus the logit of the clean prompt's answer, with the sign reversed for inverse steering. A positive change is always a move toward the target. The flip rate, the share of pairs whose answer changes to the target, is computed on the pairs whose answer is correct without steering.

| Direction | Fitted from |
| --- | --- |
| `svd` | first right singular vector of the operation's differences, pointing in the direction of their mean |
| `caa` | mean difference of the operation |
| `relation_caa` | mean difference of all operations with the same relation (control) |
| `caa_label_residualised` | mean difference of the operation after the relation subspace is removed (control; see [representation.md](representation.md#relation-controls)) |

Each result is compared with ten random directions of the same strength.

```bash
python -m symba.scripts.steering --model qwen_1_7b
python -m symba.scripts.relative_steering --model qwen_1_7b
```

`steering` uses the strengths 5, 10 and 20. `relative_steering` uses 0.25, 0.5, 1 and 2 times the size of the activations: the root mean square of the last-token activations of the operation's first 32 clean prompts at that layer. Both steer every layer in the cache, with every direction, strength and regime, and write `steering_results.json`, one record per operation, direction, layer, strength and regime. A record holds the mean, spread and median of the margin changes, the flip rate, and the results of the random directions. The file is saved after every record; when a run stops, `--resume` continues it.

With the `partial` preset the first 50 held-out pairs of each operation are steered (`--max-eval-pairs`); with `--preset full`, all held-out pairs.

## Tests of the steering

```bash
python -m symba.scripts.steering_stats --model qwen_1_7b
```

For every regime and operation, the command takes the layer where the SVD direction at the largest relative strength changes the margin most, from the results of `relative_steering`. There it steers again with the four directions and all relative strengths, keeping the margin change of every pair. Each cell gets a 95% bootstrap interval of the mean change and a two-sided sign-flip test against zero (10,000 draws each), and the mean direction is compared with the SVD direction pair by pair. The results are in `steering_stats/`: `steering_stats.json`, and `per_example_margins.npz` with the margin changes.

The best layer is chosen on the same pairs that are tested.

## Transfer between operations

```bash
python -m symba.scripts.cross_operation --model qwen_1_7b
python -m symba.scripts.transfer_stats --model qwen_1_7b
python -m symba.scripts.transfer_holm
```

`cross_operation` steers the held-out pairs of each operation forward with the SVD direction of every operation, at the middle layer in the cache and the largest relative strength, scaled by the activation size of the steered operation. It writes `cross_operation_results.csv`, one row per source and target operation with the margin change of every pair, and `cross_operation_meta.json`.

`transfer_stats` summarises this matrix in `transfer_stats.json`. Each cell gets bootstrap intervals of the mean margin change and flip rate, and the excess over the random directions. Diagonal cells (steering within an operation) and off-diagonal cells (transfer) are summarised apart. A one-sided permutation test asks whether transfer is larger between operations that lead to the same relation than between operations that lead to different ones.

`transfer_holm` corrects the p-values of this test over the four models (`--models`) with Holm's method, and writes `results/partial/transfer_holm/transfer_holm.json`. It needs the results of `transfer_stats` for every model.

## Logit lens and attribution

```bash
python -m symba.scripts.dla --model qwen_1_7b
```

The command reads the corrupted prompt of the first 20 pairs of each operation (`--max-pairs`; all pairs with `--preset full`), one prompt at a time. These are the first rows of each operation's file, not held-out pairs. Both analyses measure the logit of the corrupted prompt's answer minus the logit of the clean prompt's answer, at the last token:

- the logit lens decodes the residual stream after every layer, with the final normalisation, and gives this margin per layer;
- the direct logit attribution gives the contribution of the attention and of the MLP of every layer to the margin. Each output is scaled by the normalisation statistics of the last layer's residual stream, which makes the contributions approximately add up to the margin.

`dla/dla_results.json` holds, per operation, the mean curve and the mean contributions, the values of every pair, and the ids of the pairs. Unlike the scoring, the prompts are tokenised with a start token for every model, which changes the input of the two Qwen models.

## Use in Python

```python
from symba.causal import SteeringConfig, build_direction, evaluate_steering
from symba.causal.steering import SteeringData
from symba.models import load_model

config = SteeringConfig(model="qwen_1_7b")
model = load_model(config)
data = SteeringData(config)
train = data.train_deltas(10)

direction = build_direction("svd", "negation", train)
result = evaluate_steering(model, data.eval_pairs("negation"), direction,
                           alpha=10.0, layer=10, regime="forward")
print(result["delta_margin_mean"], result["flip_to_target"])
```

`train_deltas` returns the training differences of every operation at one layer, and `eval_pairs` the held-out pairs that are steered.

## Options

The steering commands have the [options of every script that runs a model](models.md#options) and these:

| Option | Default | Meaning |
| --- | --- | --- |
| `--component` | resid_post | activation that is steered |
| `--layers` | all | layers to steer (default: all in the cache) |
| `--methods` | svd caa relation_caa caa_label_residualised | directions |
| `--alphas` | 5 10 20 | strengths of `steering` |
| `--relative-alphas` | 0.25 0.5 1 2 | strengths of `relative_steering`, `cross_operation` (the largest) and `steering_stats` |
| `--random-directions` | 10 | random directions each result is compared with |
| `--max-eval-pairs` | 50 (`full`: 0) | held-out pairs per operation that are steered; 0 for all |
| `--bootstrap-samples` | 10000 | samples of each bootstrap |
| `--permutations` | 10000 | draws of each permutation and sign-flip test |

`dla` has the options of every script that runs a model and one more:

| Option | Default | Meaning |
| --- | --- | --- |
| `--max-pairs` | 20 (`full`: 0) | first pairs of each operation that are read; 0 for all |

`steering_stats` always uses the four directions.
