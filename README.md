# SYMBA

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

Data and code for the paper *Is Inference Mediated by Distinct Semantic Structures in LLMs? A Mechanistic Interpretation* by Nura Aljaafari, Marco Valentino and André Freitas.

## Overview

Different changes of meaning can lead to the same inference label. Negating a hypothesis and replacing a word with its antonym both turn entailment into contradiction. The paper asks how much language models encode the operation behind a label, beyond the label.

![Animation of the SYMBA method](symba_method.gif)

The data are 9,814 English examples for natural language inference (NLI). Each example has a premise, a clean hypothesis that the premise entails, and a corrupted hypothesis in which one span is changed by one of six semantic operations:

| Operation | New label | Premise | Change in the hypothesis |
| --- | --- | --- | --- |
| Negation | contradiction | The cashier gave Omar a receipt after he paid for the groceries. | The cashier **gave** → **did not give** Omar a receipt. |
| Antonymy | contradiction | In its written order, the court granted Elena's request for an extension. | The court **granted** → **denied** Elena's request for an extension. |
| Quantification | contradiction | Exactly two tablets remained in the sealed sample bottle. | **Exactly two** → **Exactly three** tablets remained in the sample bottle. |
| Abstraction | neutral | Each daisy in the window box had opened by lunchtime. | Each **daisy** → **flower** in the window box had opened. |
| Specification | neutral | The agency issued a permit to the restaurant owner. | The agency issued a **permit** → **building permit**. |
| Co-hyponymy | neutral | Mina bought a carton of milk at the grocery store on her way home. | Mina bought a carton of **milk** → **juice**. |

The examples come from six domains: science, medicine, law, finance, education and everyday life. The repository contains the examples, the cross-validation folds, the code that generates, filters, judges, checks and loads the data, and the code that loads the four models, measures their accuracy and extracts their activations, the code that analyses the activations, the code that steers the models, attributes their answers to the layers and finds the attention heads behind the effects, and the code that writes the tables and figures of the paper and the thesis.

## Setup

```bash
git clone https://github.com/nura-j/symba.git
cd symba
conda env create -f environment.yml
conda activate symba
```

An OpenAI key is needed only to generate or judge new examples. The scripts read it from the environment variable `OPENAI_API_KEY`.

## Usage

The examples are in `data/examples.jsonl`. Turn them into prompt pairs for the four models, and check the pairs:

```bash
python -m symba.scripts.export_pairs
python -m symba.scripts.preprocessing
```

Load the pairs of one model with their training and test rows:

```python
from symba.core import BaseConfig
from symba.data import load_dataset, load_splits, train_test_indices

config = BaseConfig(model="phi_3")
pairs = load_dataset(config)["negation"]
train, test = train_test_indices(pairs, load_splits(config), "negation", 0)
print(len(pairs), len(train), len(test))
print(pairs["corrupted"].iloc[0])
```

```text
2159 1727 432
Premise: After reviewing the portfolio, the admissions committee admitted Lena to the architecture program.
Hypothesis: The admissions committee did not admit Lena to the architecture program.
Relationship:
A) NEUTRAL       - the hypothesis is neither supported nor contradicted
B) ENTAILMENT    - the hypothesis follows from the premise
C) CONTRADICTION - the hypothesis conflicts with the premise
Answer (A, B, or C):
```

The models are:

| Short name | Hugging Face name |
| --- | --- |
| `qwen_1_7b` | Qwen/Qwen3-1.7B |
| `phi_3` | microsoft/Phi-3-mini-4k-instruct |
| `qwen2_5_3b_instruct` | Qwen/Qwen2.5-3B-Instruct |
| `gemma_3_4b_it` | google/gemma-3-4b-it |

Measure the accuracy of a model on the clean and the corrupted prompts. The weights are downloaded from Hugging Face on the first use, and Gemma needs an account that has accepted its terms:

```bash
python -m symba.scripts.baseline_predictions --model qwen_1_7b
```

Save the activations at the last token of every prompt, which the analyses read:

```bash
python -m symba.scripts.extract_activations --model qwen_1_7b
```

Classify the operation of every pair from its activations, and test the classification:

```bash
python -m symba.scripts.classification --model qwen_1_7b
python -m symba.scripts.classification_stats --model qwen_1_7b
```

Measure how selective the subspace of each operation is, with Holm-corrected tests:

```bash
python -m symba.scripts.selectivity --model qwen_1_7b
```

Repeat the analyses at several ranks of the subspaces:

```bash
python -m symba.scripts.explained_variance --model qwen_1_7b
python -m symba.scripts.rank_sensitivity --model qwen_1_7b
```

Control the classification for the relation of the pairs and for the text alone:

```bash
python -m symba.scripts.label_controls --model qwen_1_7b
python -m symba.scripts.surface_controls --model qwen_1_7b
```

Steer the model with the direction of each operation, test the steering, and measure transfer between operations (the Holm correction needs all four models):

```bash
python -m symba.scripts.steering --model qwen_1_7b
python -m symba.scripts.relative_steering --model qwen_1_7b
python -m symba.scripts.steering_stats --model qwen_1_7b
python -m symba.scripts.cross_operation --model qwen_1_7b
python -m symba.scripts.transfer_stats --model qwen_1_7b
python -m symba.scripts.transfer_holm
```

Decode the answer at every layer and attribute it to the attention and MLP of each layer:

```bash
python -m symba.scripts.dla --model qwen_1_7b
```

Find the attention heads that keep the effect of each operation, and test them:

```bash
python -m symba.scripts.subnetwork_pruning --model qwen_1_7b
python -m symba.scripts.pruning_stats --model qwen_1_7b
```

Write the tables and figures of the paper and the thesis from the results of all models, and report the pairs each analysis was evaluated on:

```bash
python -m symba.scripts.paper_tables
python -m symba.scripts.paper_figures
python -m symba.scripts.coverage_report --model qwen_1_7b
```

Every script shows its options with `--help`.

## Outputs

| Path | Content | Written by | In git |
| --- | --- | --- | --- |
| `data/examples.jsonl` | the 9,814 examples | `build_examples` | yes |
| `data/splits/` | five folds per model | `create_splits` | yes |
| `data/clean_data/` | examples after the data audit, one folder per operation; see [docs/data_audit.md](docs/data_audit.md) | the data audit | yes |
| `data/pairs/` | prompt pairs per model and operation | `export_pairs` | no |
| `data/generation/` | candidates, accepted and rejected examples, API replies | `generate_examples` | no |
| `data/judged/` | verdicts, accepted and rejected examples | `judge_examples` | no |
| `data/activation_cache/` | activations per model, component and operation, about 16 GB for Qwen2.5-3B | `extract_activations` | no |
| `results/preprocessing.json` | counts, errors and warnings for the pairs | `preprocessing` | no |
| `results/<preset>/<model>/baseline_predictions/` | prediction for every prompt, accuracy per operation | `baseline_predictions` | no |
| `results/<preset>/<model>/extract_activations/` | extracted layers and number of pairs | `extract_activations` | no |
| `results/<preset>/<model>/classification/` | accuracy per component and layer, prediction for every pair | `classification` | no |
| `results/<preset>/<model>/classification_stats/` | bootstrap intervals and permutation test | `classification_stats` | no |
| `results/<preset>/<model>/selectivity/` | selectivity per component, layer and operation, best layers and Holm correction | `selectivity` | no |
| `results/<preset>/<model>/explained_variance/` | captured energy per component, layer, operation and rank | `explained_variance` | no |
| `results/<preset>/<model>/rank_sensitivity/` | classification and selectivity per rank | `rank_sensitivity` | no |
| `results/<preset>/<model>/label_controls/` | relation controls per component and layer | `label_controls` | no |
| `results/<preset>/<model>/surface_controls/` | accuracy from the text alone | `surface_controls` | no |
| `results/<preset>/<model>/steering/`, `relative_steering/` | steering results per operation, direction, layer, strength and regime | `steering`, `relative_steering` | no |
| `results/<preset>/<model>/steering_stats/` | margin change of every pair at the best layers, with tests | `steering_stats` | no |
| `results/<preset>/<model>/cross_operation/` | transfer matrix with the margin change of every pair | `cross_operation` | no |
| `results/<preset>/<model>/transfer_stats/` | statistics of the transfer matrix and the relation test | `transfer_stats` | no |
| `results/<preset>/<model>/dla/` | logit lens and attribution per operation, with the values of every pair | `dla` | no |
| `results/<preset>/<model>/subnetwork_pruning/` | gates and kept heads per operation, faithfulness, completeness, specificity, overlap | `subnetwork_pruning` | no |
| `results/<preset>/<model>/pruning_stats/` | bootstrap tests of the kept heads, margin change of every pair | `pruning_stats` | no |
| `results/<preset>/<model>/coverage/` | pairs, domains and correct answers per analysis | `coverage_report` | no |
| `results/<preset>/transfer_holm/` | Holm correction of the relation tests over models | `transfer_holm` | no |
| `results/<preset>/paper_tables/` | tables of the paper and the thesis as LaTeX and CSV | `paper_tables` | no |
| `results/<preset>/paper_figures/` | figures of the paper and the thesis as PDF | `paper_figures` | no |

## Modules

| Module | Content | Guide |
| --- | --- | --- |
| `symba/data` | load and check the pairs, cross-validation folds | [docs/data.md](docs/data.md) |
| `symba/generation` | generate, filter and judge examples, export prompt pairs | [docs/generation.md](docs/generation.md) |
| `symba/models` | load the models, tokenise prompts, predict labels, extract activations | [docs/models.md](docs/models.md) |
| `symba/representation` | subspaces of the operations, classification, its tests and controls, selectivity, captured energy, rank sweep | [docs/representation.md](docs/representation.md) |
| `symba/causal` | steering, its tests, transfer between operations, logit lens and attribution, head pruning | [docs/causal.md](docs/causal.md) |
| `symba/visualisation` | tables and figures of the paper and the thesis, coverage report | [docs/visualisation.md](docs/visualisation.md) |

## Repository layout

```text
symba_method.gif  method animation
data/             examples, folds and the audited clean data
docs/             one guide per module, and the data audit
symba/
  causal/         steering, transfer between operations, logit lens and attribution, head pruning
  core/           names, settings, seeds, run records, statistics
  data/           loading, checks and folds
  generation/     generation, filter, judge and export, with all prompts
  models/         model loading, tokenising, label predictions and activations
  representation/ subspaces and analyses of the activations
  scripts/        command lines
  visualisation/  tables, figures and the coverage report
```

## Citation

```bibtex
@article{aljaafari2026inference,
  title={Is Inference Mediated by Distinct Semantic Structures in LLMs? A Mechanistic Interpretation},
  author={Aljaafari, Nura and Valentino, Marco and Freitas, Andr{\'e}},
  journal={arXiv preprint arXiv:2605.25520},
  year={2026},
  url={https://arxiv.org/abs/2605.25520}
}
```

## License
This project is licensed under the GNU General Public License v3.0.

## Contact

Nura Aljaafari, nura.aljaafari@manchester.ac.uk
