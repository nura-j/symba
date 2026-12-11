# Tables, figures and coverage

This guide describes the commands that turn the results of the four models into the paper's tables and figures, and the report on the pairs each analysis was evaluated on. They read the files that the other commands write under `results/<preset>/<model>/` and need no model.

## Tables

```bash
python -m symba.scripts.paper_tables
```

The command writes each table to `results/<preset>/paper_tables/` twice: `<name>.tex`, in the layout of the paper, and `<name>.csv`, with the same numbers at full precision. A table is written when the results of at least one model are there; models with missing results are left out, and `tables.json` lists the missing files.

| Table | Content | Results read |
| --- | --- | --- |
| `rq1` | balanced accuracy of subspace, raw and random features at the best classification layer; mean selectivity and the most selective operation at the best selectivity layer; captured energy at rank 4 | `classification`, `selectivity`, `explained_variance` |
| `rq2` | best forward margin change per direction type at one relative strength, with the random-direction bands in the caption | `relative_steering` |
| `selectivity_full` | selectivity per operation at the best selectivity layer of the residual stream; a dagger marks a test that is not significant after Holm | `selectivity` |
| `recall_full` | recall per operation, subspace / raw features | `classification` |
| `rank_full` | balanced accuracy and mean selectivity per rank | `classification`, `rank_sensitivity` |
| `label_controls_full` | within-relation accuracy, relation probe, relation dimensions, negation selectivity before and after residualisation | `classification`, `label_controls` |
| `baselines` | accuracy on clean / corrupted prompts per operation | `baseline_predictions` |
| `steering_full` | best forward margin change of the mean direction per operation, with its flip rate | `relative_steering` |
| `pruning_full` | retained head fraction / faithfulness / completeness per operation | `subnetwork_pruning` |
| `retained_counts` | examples per operation and domain | `data/examples.jsonl` |
| `dataset_stats` | words per premise and hypothesis, median (minimum--maximum) | `data/examples.jsonl` |

The best classification layer is the layer of the residual stream with the highest subspace balanced accuracy. The best selectivity layer is the one that `selectivity` records in `statistics_summary.json`. In the paper, the RQ1 and recall rows of Gemma-4B come from the MLP output; `--rq1-components` sets such exceptions as `model:component` pairs (by default `gemma_3_4b_it:mlp_out`).

Pruning ratios are left out, with a dagger, when the full model's margin change on the held-out pairs is below `--unstable-effect` (default 0.01), because a ratio to a near-zero effect is not stable.

## Figures

```bash
python -m symba.scripts.paper_figures
```

The command writes one PDF per figure to `results/<preset>/paper_figures/`, and `figures.json` with the list of figures, the missing results, and the head counts behind the pruning figure.

| Figure | Content | Results read |
| --- | --- | --- |
| `fig_selectivity_profiles.pdf` | selectivity per operation across the layers of the residual stream, log scale | `selectivity` |
| `fig_transfer_heatmaps.pdf` | margin change over the random baseline when the direction of one operation steers the pairs of another, with the $p$ value of the relation test | `transfer_stats` |
| `fig_selectivity_components.pdf` | selectivity per operation across layers for the residual stream, attention outputs and MLP outputs | `selectivity` |
| `fig_lens_trajectories.pdf` | logit-lens margin per operation across relative depth | `dla` |
| `fig_pruning_head_overlap.pdf` | number of operation subnetworks that keep each attention head | `subnetwork_pruning` |
| `fig_dla_component_balance.pdf` | summed positive direct attribution of the attention and MLP outputs per operation | `dla` |

## Coverage report

```bash
python -m symba.scripts.coverage_report --model qwen_1_7b
```

For every finished analysis that runs on part of fold 0, the report gives the number of pairs per operation, the number of domains they cover, and how many of them the model answers correctly without intervention. It is written to `results/<preset>/<model>/coverage/` as `coverage.json` and `coverage.md`.

## Use in Python

```python
from symba.visualisation import PaperConfig, Results, rq1_table

config = PaperConfig(models=["phi_3"])
table = rq1_table(Results(config))
if table is not None:
    print(table["latex"])
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--models` | all four | models of the tables and figures, in their order |
| `--rq1-components` | `gemma_3_4b_it:mlp_out` | `model:component` pairs whose RQ1 and recall rows come from another component than the residual stream |
| `--steering-strength` | 2.0 | relative strength of the steering tables |
| `--unstable-effect` | 0.01 | full-model margin change below which pruning ratios are left out |
| `--examples` | `data/examples.jsonl` | file of the examples |
| `--preset` | `partial` | results of the `partial` or `full` preset |
| `--results-dir` | `results` | folder of the results |
