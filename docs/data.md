# Data

This guide describes the examples, the prompt pairs made from them, and the functions that load, check and divide the pairs. How the examples were generated is in [generation.md](generation.md).

## Examples

`data/examples.jsonl` has one example per line:

```python
from symba.core.files import read_jsonl

examples = read_jsonl("data/examples.jsonl")
print(len(examples))
example = next(row for row in examples if row["id"] == "antonymy_law_0003")
for field in ("premise", "clean", "corrupted", "original_span",
              "modified_span"):
    print(f"{field:15s}{example[field]}")
```

```text
9814
premise        In its written order, the court granted Elena's request for an extension.
clean          The court granted Elena's request for an extension.
corrupted      The court denied Elena's request for an extension.
original_span  granted
modified_span  denied
```

| Field | Content |
| --- | --- |
| `id` | unique name with operation, domain and number |
| `premise` | the premise |
| `clean` | hypothesis that the premise entails |
| `corrupted` | the same hypothesis after the change |
| `original_span`, `modified_span` | the text that was replaced, and its replacement |
| `operation`, `domain` | one of six operations and one of six domains |
| `baseline_label` | label of the clean hypothesis, always `entailment` |
| `modified_label` | label of the corrupted hypothesis, `contradiction` or `neutral` |
| `source_id` | id of the candidate the example comes from |
| `generator_model`, `created` | model that wrote the example, and the time |
| `judge_model` | model that judged the example; empty where the file has no record of it |

Replacing `original_span` once in `clean` gives `corrupted`; nothing else differs.

## Operations

| Operation | What is replaced | New label |
| --- | --- | --- |
| `negation` | the main predicate gets a negation | contradiction |
| `antonymy` | a word by its antonym | contradiction |
| `quantification` | a quantifier or number | contradiction |
| `abstraction` | a specific term by a more general one | neutral |
| `specification` | a general term by a more specific one | neutral |
| `co_hyponyms` | a term by another one of the same category | neutral |

In most sentences a more general term stays entailed: *a daisy opened* entails *a flower opened*. For this reason the abstraction examples are universal or negative claims, in which the general term covers more cases than the premise: *each daisy opened* does not entail *each flower opened*.

## Numbers

| Operation | Science | Medicine | Law | Finance | Education | Everyday | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `negation` | 383 | 374 | 360 | 346 | 320 | 376 | 2159 |
| `antonymy` | 371 | 376 | 305 | 282 | 295 | 311 | 1940 |
| `quantification` | 129 | 125 | 123 | 126 | 91 | 152 | 746 |
| `abstraction` | 255 | 251 | 212 | 157 | 274 | 115 | 1264 |
| `specification` | 263 | 301 | 329 | 320 | 305 | 320 | 1838 |
| `co_hyponyms` | 336 | 310 | 308 | 271 | 325 | 317 | 1867 |
| Total | 1737 | 1737 | 1637 | 1502 | 1610 | 1591 | 9814 |

Premises have 5 to 21 words, with a median of 11. Clean hypotheses have 2 to 15 words (median 7) and corrupted hypotheses 3 to 16 (median 8).

The texts are written by a language model. They passed a rule-based filter and were judged by a second language model.

## Prompt pairs

A pair is an example written as two prompts for one model: the clean and the corrupted prompt share the premise and the instructions, and differ in the hypothesis. The prompt text and the label tokens of each model and operation are in `symba/generation/nli_prompts.json`.

```bash
python -m symba.scripts.export_pairs
```

The command writes `data/pairs/<model>/<operation>/pairs.csv` for the four models.

Options of `export_pairs`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--examples` | `data/examples.jsonl` | file with the examples |
| `--data-dir` | `data/pairs` | folder for the pairs |
| `--models` | all four | short model names |
| `--operations` | all six | operations to export |
| `--check-tokens` | off | load each tokenizer and compare the label tokens with the answer words |

Columns of `pairs.csv`:

| Column | Content |
| --- | --- |
| `base_id` | id of the example, followed by `_clean` |
| `clean`, `corrupted` | the two prompts |
| `target_token_id`, `correct_idx` | token of the answer to the clean prompt (entailment) |
| `incorrect_idx` | token of the answer to the corrupted prompt |
| `foil_token_ids` | tokens of the two labels other than entailment |
| `target_role`, `target_word` | operation in capitals, and the replacement |
| `baseline_label`, `modified_label` | labels of the two prompts |
| `original_span`, `modified_span` | as in the examples |

## Loading

`load_dataset` returns a pandas table per operation, in the order of the files. It adds the columns `pair_id` and `operation`, and turns `foil_token_ids` into lists. Files with repeated ids, wrong labels or two equal prompts are refused.

```python
from symba.core import BaseConfig
from symba.data import domain_of, load_dataset

config = BaseConfig(model="gemma_3_4b_it", operations=["quantification"])
pairs = load_dataset(config)["quantification"]
pair = pairs.iloc[3]
print(pair["pair_id"], domain_of(pair["pair_id"]))
print(pair["clean"])
print(pair["target_token_id"], pair["incorrect_idx"], pair["foil_token_ids"])
```

```text
quantification_education_0040_clean education
All 18 students in Ms. Chen's geometry class submitted the worksheet before lunch.
Question: All 18 students in Ms. Chen's geometry class submitted the worksheet. True, False, or Neither?
Answer:
6288 8450 [8450, 40436]
```

`load_pairs(data_dir, model, operation)` loads a single file.

## Folds

The pairs of each operation are divided at random into five folds with seed 42. A fold file holds the pair ids of every fold. The clean and the corrupted prompt of a pair are always in the same fold. The ids are the same for the four models, and the folds are too.

```python
from symba.data import load_splits, train_test_indices

splits = load_splits(config)
print([len(fold) for fold in splits["operations"]["quantification"]["folds"]])
for test_fold in range(config.cv_folds):
    train, test = train_test_indices(pairs, splits, "quantification",
                                     test_fold)
    print(test_fold, len(train), len(test))
```

```text
[150, 149, 149, 149, 149]
0 596 150
1 597 149
2 597 149
3 597 149
4 597 149
```

`train_test_indices` gives row numbers for `pairs.iloc`. The table can be a part of the pairs, such as the first 100 rows; pairs that are in no fold are an error.

The fold files of the paper are in `data/splits`. Other seeds and numbers of folds are written to new files:

```bash
python -m symba.scripts.create_splits --split-seed 7 --cv-folds 10
```

Options of `create_splits`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--models` | all four | short model names |
| `--data-dir` | `data/pairs` | folder with the pairs |
| `--splits-dir` | `data/splits` | folder for the fold files |
| `--split-seed` | 42 | seed of the fold assignment |
| `--cv-folds` | 5 | number of folds |
| `--force` | off | overwrite existing fold files |

To use such a file, give the same values to the config: `BaseConfig(model="phi_3", split_seed=7, cv_folds=10)`.

## Checks

```bash
python -m symba.scripts.preprocessing
```

The command counts the pairs and labels of each model and operation, looks for repeated ids, equal prompts and wrong labels, and counts the pairs that the models share. It prints a summary:

```text
qwen_1_7b               9814 pairs
phi_3                   9814 pairs
qwen2_5_3b_instruct     9814 pairs
gemma_3_4b_it           9814 pairs
9814 of 9814 pairs are in all 4 models
0 errors, 0 warnings; details in results/preprocessing.json
```

Details are in `results/preprocessing.json`. The exit status is 1 when there is an error. The pairs are not changed.

Options of `preprocessing`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--models` | all four | short model names |
| `--operations` | all six | operations to check |
| `--data-dir` | `data/pairs` | folder with the pairs |
| `--min-pairs` | 300 | warn when an operation has fewer pairs |
| `--output` | `results/preprocessing.json` | file for the results |
