# Models

This guide describes how a model is loaded, how prompts are tokenised, how the label of a prompt is predicted, and how activations are extracted and read. The prompt pairs are described in [data.md](data.md).

## Accuracy of a model

```bash
python -m symba.scripts.baseline_predictions --model qwen_1_7b
```

The command predicts the label of every clean and corrupted prompt and prints the accuracy per operation. A clean prompt is answered correctly with entailment, and a corrupted prompt with the label the operation leads to.

The results are in `results/partial/qwen_1_7b/baseline_predictions/`:

| File | Content |
| --- | --- |
| `baseline_predictions.json` | accuracy per operation, and one record per prompt |
| `run_manifest.json` | settings, package versions, commit and status of the run |
| `run.log` | messages of the run |

A record of `baseline_predictions.json`:

| Field | Content |
| --- | --- |
| `pair_id`, `variant` | the pair, and `clean` or `corrupted` |
| `candidate_token_ids` | tokens of the three labels, entailment first |
| `candidate_logits` | their logits at the last position of the prompt |
| `pred_token_id`, `gold_token_id` | predicted and correct token |
| `correct` | whether they are equal |
| `logit_diff_gold_minus_best_other` | logit of the correct label minus the highest logit of the other two |

## Use in Python

```python
from symba.core import BaseConfig
from symba.data import load_dataset
from symba.models import load_model, predict_labels, tokenise

config = BaseConfig(model="qwen_1_7b")
model = load_model(config)
pairs = load_dataset(config)["negation"].head(8)

result = predict_labels(model, pairs, "corrupted", batch_size=4)
print(result["accuracy"], result["records"][0]["candidate_logits"])

tokens, mask = tokenise(model, pairs["clean"].tolist())
logits, cache = model.run_with_cache(tokens, attention_mask=mask)
print(cache["resid_post", 0].shape)
```

`load_model` returns a `HookedTransformer` of TransformerLens. `tokenise` pads on the left, which puts the last token of every prompt at position -1. A start token is used only for models that TransformerLens uses with one; of the four models these are Phi-3 and Gemma, whose tokenizers add it.

The predictions are limited to the three label tokens of the prompt. Before a run, the label tokens are compared with the answer words of the prompts, and a tokenizer that does not fit is an error.

## Activations

```bash
python -m symba.scripts.extract_activations --model qwen_1_7b
```

The command runs the model on every clean and corrupted prompt, and saves three activations per layer at the last token, where the model gives its answer:

| Component | Activation |
| --- | --- |
| `resid_post` | residual stream after the layer |
| `attn_out` | output of the attention |
| `mlp_out` | output of the MLP |

The files are in `data/activation_cache/<model>/<component>/`, two per operation: `negation_clean.h5` and `negation_corrupted.h5`, for example. The folder takes about 16 GB for Qwen2.5-3B. The extracted layers and the number of pairs are in `results/partial/qwen_1_7b/extract_activations/extraction_summary.json`. The activations are the same for both presets and need to be extracted once per model.

A run that was stopped continues with the files that are missing when the command is given again. `--force` writes all files again, which is needed after a change of the prompts, because the files are recognised by the ids of the pairs.

The analyses use the difference between the two prompts of a pair:

```python
from symba.models import cached_layers, load_deltas

pairs = load_dataset(config)["negation"]
print(cached_layers(config, "resid_post", "negation"))
deltas = load_deltas(config, "resid_post", "negation", 2, pairs["pair_id"])
print(deltas.shape)
```

`load_deltas` returns the corrupted minus the clean activation at one layer, with one row per pair in the order of `pairs`. Files of another model, another revision or other pairs are refused. Each file holds one array, `activations`, with the shape (pairs, layers, model width) in 32-bit floats, and the layers, the ids of the pairs, the model and its revision as attributes.

`last_token_activations` works with any prompts and saves nothing. The result has one array per component, with the shape (prompts, layers, model width):

```python
from symba.models import last_token_activations

# Uses the model returned by load_model(config) above.
activations = last_token_activations(
    model, pairs["clean"].tolist()[:8], ["resid_post", "mlp_out"], [0, 2])
print(activations["mlp_out"].shape)
```

## Options

Every script that runs a model has these options. `--preset` chooses the number of evaluation pairs in analyses that have a limit; the baseline has none.

Options of `baseline_predictions`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--preset` | partial | settings to start from |
| `--model` | none | short model name: qwen_1_7b, phi_3, qwen2_5_3b_instruct, gemma_3_4b_it |
| `--model-id` | none | Hugging Face name of a model that is not in the list; TransformerLens must support it |
| `--model-revision` | main | Hugging Face revision |
| `--operations` | negation antonymy quantification abstraction specification co_hyponyms | operations to analyse |
| `--data-dir` | data/pairs | folder with the pairs |
| `--splits-dir` | data/splits | folder with the fold files |
| `--cache-dir` | data/activation_cache | folder with the cached activations |
| `--results-dir` | results | folder for the results |
| `--seed` | 42 | seed of every random draw in an analysis |
| `--split-seed` | 42 | seed of the fold assignment |
| `--cv-folds` | 5 | number of cross-validation folds |
| `--device` | auto | auto, cpu, cuda or mps |
| `--dtype` | float32 | float32, float16 or bfloat16 |
| `--batch-size` | 16 | prompts per forward pass |
| `--resume` | off | continue in a folder that already has files |
| `--force` | off | run again and overwrite existing results |

`extract_activations` has the same options, and two more:

| Option | Default | Meaning |
| --- | --- | --- |
| `--components` | resid_post attn_out mlp_out | activations to extract |
| `--layers` | all | layers to extract, such as `--layers 0 10 20` |

- `--model-revision` takes a branch, a tag or a commit of the Hugging Face repository. With `main`, the newest version is loaded, and a commit keeps the weights, the config and the tokenizer fixed.
- `--device auto` uses CUDA, then Apple MPS, then the CPU.
- Once the weights are in the Hugging Face cache, `HF_HUB_OFFLINE=1` keeps the scripts from contacting the server.
