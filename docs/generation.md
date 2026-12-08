# Generation

This guide describes how the examples were made and how to make new ones. The examples in `data/examples.jsonl` are described in [data.md](data.md); none of the steps here is needed to use them.

## Steps

1. A language model writes **candidates** for an operation and a domain.
2. A rule-based **filter** removes candidates with a wrong form.
3. A second language model **judges** the remaining examples on chosen criteria.
4. The accepted examples are **joined** in one file and **exported** as prompt pairs.

The examples of the paper were made with two presets and judged with `gpt-5.6-luna`:

| Preset | Operations | Candidates | After the filter | In the data |
| --- | --- | --- | --- | --- |
| `main` | negation, antonymy, quantification, specification, co-hyponymy | 12,000 | 8,550 | 8,550 |
| `judged` | abstraction | 10,513 | 1,852 | 1,264 |

`judged` includes the judge, and the examples of `main` are judged in a separate step with `judge_examples`. Both presets work with any of the six operations. A new run gives new examples, because the replies of the API are not deterministic.

## Generate

The scripts need an OpenAI key in the environment variable `OPENAI_API_KEY`.

```bash
python -m symba.scripts.generate_examples --preset main
python -m symba.scripts.generate_examples --preset judged
```

Other operations, numbers and criteria are set with options:

```bash
python -m symba.scripts.generate_examples --preset judged \
    --operations negation antonymy --accepted-targets 200 \
    --judge-criteria C1 C3 C4
```

`main` generates a fixed number of candidates per operation and domain and filters them once. `judged` repeats generation, filter and judge until each operation and domain has the wanted number of examples, for at most `--rounds` rounds.

During generation, a candidate is refused when it repeats an earlier premise or clean hypothesis, or when its sentence pattern or content words are already used too often. Patterns that were refused are listed in the next request as patterns to avoid.

The output folder is `data/generation/<preset>/`:

| File | Content |
| --- | --- |
| `candidates.jsonl` | every candidate that was not refused |
| `accepted.jsonl` | examples that passed the filter and, with a judge, the judge |
| `rejected.jsonl` | ids of the other candidates with the checks or criteria they failed |
| `verdicts.jsonl` | one line per example and criterion, with a judge |
| `replies/` | replies of the generator |
| `config.json` | settings of the last run |

A run that stopped is continued by the same command. Stored replies and verdicts are not asked for again.

## Filter

| Check | An example passes when |
| --- | --- |
| Fields and labels | all fields are texts, and the labels fit the operation |
| Length | the premise has 10 to 600 characters and the hypotheses 5 to 300 |
| Difference | premise, clean and corrupted hypothesis are three different texts |
| Span | replacing `original_span` once in `clean` gives `corrupted` |
| Negation | the change adds a negation word for negation, and for no other operation |
| Quantifier | for abstraction, the replaced term follows *every*, *each*, *all*, *no* or *none of the* in the premise and in the clean hypothesis |
| Grammar | the sentences end with punctuation, repeat no word directly, and use *a* and *an* by simple rules |

The filter can be used on any example:

```python
from symba.core.files import read_jsonl
from symba.generation import GenerationConfig, failed_checks

example = read_jsonl("data/examples.jsonl")[0]
config = GenerationConfig()
print(failed_checks(example, config))
print(failed_checks({**example, "premise": example["clean"]}, config))
```

```text
[]
['duplicated_field_text']
```

## Judge

The judge reads up to 50 examples per request and answers *pass*, *fail* or *uncertain* for one criterion. An example is accepted when it passes every criterion that is used for its operation.

| Criterion | An example passes when |
| --- | --- |
| C1 | grammatical and natural |
| C2 | plausible in the real world |
| C3 | premise entails the clean hypothesis |
| C4 | corrupted hypothesis has the target label |
| C5 | corrupted hypothesis is not entailed |
| C6 | exactly one semantic change |
| C7 | entailment is clear |
| C8 | target label is clear |
| C9 | edit is only the stated operation |
| C10 | taxonomic relation holds |
| C11 | valid antonym |
| C12 | valid quantifier change |
| C13 | label cannot be guessed from the hypothesis |
| C14 | no specialist knowledge needed |
| C15 | no ambiguity that changes the label |
| C16 | abstraction widens a universal or negative claim |

C10 is used for abstraction, specification and co-hyponymy, C11 for antonymy, C12 for quantification and C16 for abstraction; they are skipped for other operations. Without a choice, these criteria are used:

```python
from symba.core import OPERATIONS

config = GenerationConfig.judged(operations=OPERATIONS)
for operation in OPERATIONS:
    print(f"{operation:15s}{' '.join(config.criteria(operation))}")
```

```text
negation       C1 C2 C3 C4 C5 C6 C7 C8 C9 C14 C15
antonymy       C1 C2 C3 C4 C5 C6 C7 C8 C9 C11 C14 C15
quantification C1 C2 C3 C4 C5 C6 C7 C8 C9 C12 C14 C15
abstraction    C1 C3 C4 C5 C6 C8 C9 C10 C15 C16
specification  C1 C2 C3 C4 C5 C6 C7 C8 C9 C10 C14 C15
co_hyponyms    C1 C2 C3 C4 C5 C6 C7 C8 C9 C10 C14 C15
```

The examples of an existing file are judged with:

```bash
python -m symba.scripts.judge_examples --operations negation --criteria C1 C3 C4
```

The results are in `data/judged/`, in files named as above. Judging again with more criteria asks only for the new ones.

Options of `judge_examples`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--examples` | `data/examples.jsonl` | file with the examples |
| `--output-dir` | `data/judged` | folder for the verdicts and the two lists |
| `--operations` | all six | operations to judge |
| `--criteria` | by operation | criteria an example must pass |
| `--judge-model` | `gpt-5.6-luna` | OpenAI model that judges |
| `--batch-size` | 50 | examples per request |
| `--max-api-calls` | 5000 | requests sent before the run stops |

The judge and the generator must be different models.

## Join and export

```bash
python -m symba.scripts.build_examples --output data/new_examples.jsonl
python -m symba.scripts.export_pairs --examples data/new_examples.jsonl --data-dir data/new_pairs
```

`build_examples` reads the accepted examples of both presets. An operation that has judged examples is taken from the judged set only, and judged examples get new numbers in their ids.

Options of `build_examples`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--main` | `data/generation/main/accepted.jsonl` | examples of the main preset |
| `--judged` | `data/generation/judged/accepted.jsonl` | examples of the judged preset |
| `--output` | `data/examples.jsonl` | file to write |
| `--seed` | 12345 | seed of the order of the judged ids |
| `--force` | off | overwrite an existing file |

The options of `export_pairs` are in [data.md](data.md#prompt-pairs). New examples need new folds; see [data.md](data.md#folds).

## Prompts

The prompts are text files in `symba/generation/prompts/`:

| Folder | Used for |
| --- | --- |
| `generator` | candidates of every operation except abstraction |
| `generator_abstraction` | candidates of abstraction |
| `judge` | criteria C1 to C15 |
| `judge_abstraction` | criteria with a version for abstraction, and C16 |

## Options of generate_examples

The settings are fields of `GenerationConfig`, and each has an option of the same name.

| Option | `main` | `judged` | Meaning |
| --- | --- | --- | --- |
| `--operations` | negation antonymy quantification specification co_hyponyms | abstraction | operations to generate |
| `--domains` | science medicine law finance education everyday | science medicine law finance education everyday | domains to generate |
| `--output-dir` | data/generation | data/generation | folder for candidates, examples and API replies |
| `--exclude` | none | none | JSON Lines file with premise and clean of examples that new ones must differ from |
| `--seed` | 12345 | 12345 | number written into the generation prompt |
| `--generator-model` | gpt-5.6-terra | gpt-5.6-terra | OpenAI model that writes |
| `--generator-effort` | none | none | reasoning effort of the generator |
| `--batch-size` | 20 | 20 | candidates per request |
| `--extra-requests` | 5 | 10 | requests per operation and domain beyond the smallest number |
| `--candidates-per-cell` | 400 | 400 | candidates per operation and domain; not used with a judge |
| `--judge-model` | none | gpt-5.6-luna | OpenAI model that judges; empty for none |
| `--judge-criteria` | none | none | criteria an example must pass, such as C1 C3 C4; empty for the default criteria of each operation |
| `--judge-batch-size` | 50 | 50 | examples per judge request |
| `--accepted-targets` | none | 332 294 265 274 302 217 | wanted examples per operation and domain with a judge: one number for all domains, or one per domain in the order of domains |
| `--candidates-per-missing` | 1.5 | 1.5 | candidates generated for each example that is missing |
| `--rounds` | 5 | 5 | rounds of generation and judging |
| `--max-api-calls` | 20000 | 2000 | requests sent before the run stops |
| `--api-retries` | 8 | 8 | repeats of a failed request |
| `--timeout` | 120.0 | 120.0 | seconds to wait for one reply |
| `--min-premise-chars` | 10 | 10 | shortest premise |
| `--max-premise-chars` | 600 | 600 | longest premise |
| `--min-hypothesis-chars` | 5 | 5 | shortest hypothesis |
| `--max-hypothesis-chars` | 300 | 300 | longest hypothesis |
| `--negation-markers` | not never no neither nor cannot | not never no neither nor cannot | words that count as a negation |
| `--near-duplicate` | 0.85 | 0.85 | character 3-gram overlap that counts as a duplicate |
| `--max-same-frame` | 3 | 3 | premises with the same function words per operation and domain |
| `--max-same-content` | 5 | 5 | examples with the same three content words per operation |
