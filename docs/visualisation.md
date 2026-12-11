# Tables, figures and coverage

This guide describes the commands that turn the results of the four models into the tables and figures of the paper and the thesis, and the report on the pairs each analysis was evaluated on. They read the files that the other commands write under `results/<preset>/<model>/` and need no model.

## Tables

```bash
python -m symba.scripts.paper_tables
```

The command writes each table to `results/<preset>/paper_tables/` twice: `<name>.tex`, in the layout of the paper, and `<name>.csv`, with the same numbers at full precision. A table is written when the results of at least one model are there; models with missing results are left out, and `tables.json` lists the missing files.

| Table | Content | Results read |
| --- | --- | --- |
| `rq1` | balanced accuracy of subspace, raw and random features at the best classification layer; mean selectivity and the most selective operation at the best selectivity layer; captured energy at rank 4; the CSV adds the share of the gap between the random subspaces and the full differences that the fitted subspaces close (`gap_closed`) | `classification`, `selectivity`, `explained_variance` |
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

The command also writes the tables of the thesis that the paper does not have. Tables of the thesis with the same numbers as a paper table (example counts, relation controls, rank sweep) are the paper tables above.

| Table | Content | Results read |
| --- | --- | --- |
| `thesis_selectivity_tests_resid_post`, `_attn_out`, `_mlp_out` | per operation at the best selectivity layer of the component: selectivity, pairs of the operation and of the others, Cohen's d, p value, Holm p value over the 18 tests of the model | `selectivity` |
| `thesis_steering_summary` | best forward margin change per direction type, and the random directions at the cell of the CAA peak: mean and range | `relative_steering` |
| `thesis_steering_peaks` | operation, layer and margin change with its 95% interval at the peak of each direction type | `relative_steering`, `steering_stats` |
| `thesis_steering_intervals` | the same for the CAA direction of each operation, with flips over pairs answered correctly and a Clopper–Pearson interval of the flip rate | `relative_steering`, `steering_stats` |
| `thesis_pruning_intervals` | retained head fraction, retention and removal with their bootstrap intervals | `subnetwork_pruning`, `pruning_stats` |
| `thesis_rq1_intervals` | the `rq1` table with stratified intervals and the surface control | `classification_stats` and the `rq1` sources |
| `thesis_classification_contrasts` | subspace minus differences, random subspaces and surface features, with paired intervals | `classification_stats` |
| `thesis_transfer_intervals` | same- minus different-relation transfer with its bootstrap interval | `transfer_stats` |

The two classification tables need `classification_stats` at the cell of the `rq1` table; for Gemma-4B that is the MLP output, which needs `--stats-component mlp_out`. A model whose `classification_stats` is at another cell is left out, and `tables.json` says so.

The intervals of the margin changes are the bootstrap intervals of `steering_stats` when it tested the peak's layer. `steering_stats` tests one layer per operation (see [causal.md](causal.md#tests-of-the-steering)); at another layer the interval is a Student-t interval from the mean and standard deviation that `relative_steering` saved, marked with a dagger.

The best classification layer is the layer of the residual stream with the highest subspace balanced accuracy. The best selectivity layer is the one that `selectivity` records in `statistics_summary.json`. In the paper, the RQ1 and recall rows of Gemma-4B come from the MLP output; `--rq1-components` sets such exceptions as `model:component` pairs (by default `gemma_3_4b_it:mlp_out`).

Pruning ratios are left out, with a dagger, when `pruning_stats` marks the operation unstable: the bootstrap interval of the full model's margin change includes zero. Without the results of `pruning_stats`, the rule is a full-model change below `--unstable-effect` (default 0.01).

## Figures

```bash
python -m symba.scripts.paper_figures
```

The command writes one PDF per figure to `results/<preset>/paper_figures/`, and `figures.json` with the list of figures, the missing results, and the head counts behind the pruning figure. The figures have the look of the thesis: contradiction operations are drawn with solid lines and neutral ones with dashed lines, and several models are shown in two columns.

| Figure | Content | Results read |
| --- | --- | --- |
| `fig_selectivity_profiles.pdf` | selectivity per operation across the layers of the residual stream, log scale | `selectivity` |
| `fig_transfer_heatmaps.pdf` | margin change over the random baseline when the direction of one operation steers the pairs of another, on a colour scale centred on zero for each model, with the layer in the title | `transfer_stats`, `cross_operation` |
| `fig_selectivity_components.pdf` | selectivity per operation across layers for the residual stream, attention outputs and MLP outputs | `selectivity` |
| `fig_lens_trajectories.pdf` | logit-lens margin per operation across relative depth, with pointwise 95% bootstrap intervals that resample whole curves (`--lens-bootstrap` samples, `--seed`) | `dla` |
| `fig_pruning_head_overlap.pdf` | number of operation subnetworks that keep each attention head | `subnetwork_pruning` |
| `fig_dla_component_balance.pdf` | per operation, the sum over layers of the positive mean direct attribution of the attention and MLP outputs | `dla` |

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
| `--unstable-effect` | 0.01 | without `pruning_stats`: full-model margin change below which pruning ratios are left out |
| `--examples` | `data/examples.jsonl` | file of the examples |
| `--lens-bootstrap` | 1000 | bootstrap samples of the intervals around the logit-lens curves |
| `--seed` | 42 | seed of the bootstrap |
| `--preset` | `partial` | results of the `partial` or `full` preset |
| `--results-dir` | `results` | folder of the results |
