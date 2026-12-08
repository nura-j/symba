"""Loading of a model and tokenising of its prompts."""

import logging
from typing import List, Tuple

import torch

from symba.core.config import BaseConfig
from symba.core.run import set_device

log = logging.getLogger("symba")


def load_model(config: BaseConfig):
    """Return the configured model as a ``HookedTransformer``.

    Prompts are padded on the left, which puts the last token of every prompt
    at the last position of a batch.
    """
    from transformer_lens import HookedTransformer
    from transformers import AutoTokenizer

    device = set_device(config.device)
    log.info("loading %s (revision %s) on %s in %s", config.hf_name,
             config.model_revision, device, config.dtype)
    # model = HookedTransformer.from_pretrained(spec.hf_id, device=device,
    #                                           dtype=dtype)
    # ignored the revision and loaded the newest one.
    model = HookedTransformer.from_pretrained(
        config.hf_name, device=device, dtype=config.dtype,
        revision=config.model_revision)
    if config.model_revision != "main":
        # TransformerLens takes the newest tokenizer.
        model.set_tokenizer(AutoTokenizer.from_pretrained(
            config.hf_name, revision=config.model_revision, add_bos_token=True,
            use_fast=model.tokenizer.is_fast))
    model.eval()
    model.tokenizer.padding_side = "left"
    return model


def tokenise(model, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Token ids and attention mask of a batch, padded on the left.

    A start token is added for models that TransformerLens uses with one, if
    the tokenizer has not added it.
    """
    tokenizer = model.tokenizer
    rows = tokenizer(list(prompts), add_special_tokens=True)["input_ids"]
    start = tokenizer.bos_token_id
    if model.cfg.default_prepend_bos and start is not None:
        # tokens = torch.cat([bos, tokens], dim=1)
        # put the start token before the padding of short prompts, and the
        # padding was then attended to.
        rows = [row if row[:1] == [start] else [start, *row] for row in rows]
    batch = tokenizer.pad({"input_ids": rows}, padding_side="left",
                          return_tensors="pt")
    device = model.cfg.device
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)
