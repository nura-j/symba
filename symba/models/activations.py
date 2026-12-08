"""Activations at the last token of a prompt, and the files they are kept in."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import torch

from symba.core.config import BaseConfig, option
from symba.core.constants import COMPONENTS
from symba.core.run import require_file
from symba.data.pairs import load_dataset
from symba.models.model import tokenise

VARIANTS = ("clean", "corrupted")
log = logging.getLogger("symba")


class CacheError(Exception):
    """A cache file belongs to another model, other pairs or other layers."""


@dataclass
class ActivationConfig(BaseConfig):
    """Shared settings, and the activations to extract."""

    components: List[str] = option(
        COMPONENTS, "activations to extract: " + ", ".join(COMPONENTS))
    layers: List[int] = option([], "layers to extract (default: all)")

    def __post_init__(self):
        super().__post_init__()
        unknown = [name for name in self.components if name not in COMPONENTS]
        if unknown:
            raise ValueError(f"unknown components {unknown}; "
                             f"choose from {COMPONENTS}")


def last_token_activations(model, prompts: List[str], components: List[str],
                           layers: List[int], batch_size: int = 16
                           ) -> Dict[str, np.ndarray]:
    """Activations at the last token, per component.

    Each array has the shape (prompts, layers, model width).
    """
    names = {component: [f"blocks.{layer}.hook_{component}"
                         for layer in layers] for component in components}
    batches = {component: [] for component in components}
    for start in range(0, len(prompts), batch_size):
        tokens, mask = tokenise(model, prompts[start:start + batch_size])
        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens, attention_mask=mask, stop_at_layer=max(layers) + 1,
                names_filter=sum(names.values(), []))
        for component in components:
            batches[component].append(np.stack(
                [cache[name][:, -1].float().cpu().numpy()
                 for name in names[component]], axis=1))
    return {component: np.concatenate(arrays)
            for component, arrays in batches.items()}


def cache_path(config: BaseConfig, component: str, operation: str,
               variant: str) -> Path:
    """File with the activations of the clean or the corrupted prompts."""
    return (Path(config.cache_dir) / config.model / component
            / f"{operation}_{variant}.h5")


def _write(path: Path, activations: np.ndarray, config: BaseConfig,
           layers: List[int], pair_ids: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A run that stops while writing leaves no half-written cache file.
    unfinished = path.with_suffix(".tmp")
    with h5py.File(unfinished, "w") as file:
        file.create_dataset("activations", data=activations, compression="gzip",
                            compression_opts=4)
        file.attrs["layers"] = json.dumps(layers)
        file.attrs["pair_ids"] = json.dumps(pair_ids)
        file.attrs["model_key"] = config.model
        file.attrs["model_id"] = config.hf_name
        file.attrs["model_revision"] = config.model_revision
        file.attrs["dtype"] = config.dtype
    unfinished.replace(path)


def _check(file: h5py.File, config: BaseConfig, pair_ids: List[str]
           ) -> List[int]:
    """Layers of an open cache file that fits the model and the pairs."""
    for name, expected in (("model_id", config.hf_name),
                           ("model_revision", config.model_revision)):
        if file.attrs[name] != expected:
            raise CacheError(f"{file.filename} was made with {name} "
                             f"{file.attrs[name]}, not {expected}")
    if json.loads(file.attrs["pair_ids"]) != list(pair_ids):
        raise CacheError(f"{file.filename} was made from other pairs")
    return json.loads(file.attrs["layers"])


def extract_activations(config: ActivationConfig, model, force: bool = False
                        ) -> Dict[str, Any]:
    """Write the activations of every pair to the cache.

    Files that are complete are kept, unless ``force`` is set. Returns the
    layers, the components and the number of pairs per operation.
    """
    layers = sorted(set(config.layers)) or list(range(model.cfg.n_layers))
    if layers[0] < 0 or layers[-1] >= model.cfg.n_layers:
        raise ValueError(f"{config.model} has the layers 0 to "
                         f"{model.cfg.n_layers - 1}")
    data = load_dataset(config)
    for operation, pairs in data.items():
        pair_ids = pairs["pair_id"].tolist()
        for variant in VARIANTS:
            missing = []
            for component in config.components:
                path = cache_path(config, component, operation, variant)
                if force or not path.exists():
                    missing.append(component)
                    continue
                with h5py.File(path, "r") as file:
                    found = _check(file, config, pair_ids)
                    dtype = file.attrs.get("dtype", config.dtype)
                if not set(layers) <= set(found) or dtype != config.dtype:
                    raise CacheError(
                        f"{path} has the layers {found} in {dtype}; "
                        f"use --force to replace it")
            if not missing:
                continue
            activations = last_token_activations(
                model, pairs[variant].tolist(), missing, layers,
                config.batch_size)
            for component in missing:
                _write(cache_path(config, component, operation, variant),
                       activations[component], config, layers, pair_ids)
        log.info("%s: %d pairs, %d layers", operation, len(pairs), len(layers))
    return {"layers": layers, "components": config.components,
            "pairs": {name: len(pairs) for name, pairs in data.items()}}


def _open(config: BaseConfig, component: str, operation: str, variant: str
          ) -> h5py.File:
    return h5py.File(require_file(
        cache_path(config, component, operation, variant),
        f"python -m symba.scripts.extract_activations --model {config.model}"))


def cached_layers(config: BaseConfig, component: str, operation: str
                  ) -> List[int]:
    """Layers in the cache."""
    with _open(config, component, operation, "clean") as file:
        return json.loads(file.attrs["layers"])


def load_deltas(config: BaseConfig, component: str, operation: str,
                layer: int, pair_ids: List[str]) -> np.ndarray:
    """Corrupted minus clean activation of each pair at one layer.

    The rows are in the order of ``pair_ids``, which must be the ids of all
    pairs of the operation.
    """
    values = {}
    for variant in VARIANTS:
        with _open(config, component, operation, variant) as file:
            # layers = json.loads(file.attrs.get("layers", "[]"))
            # accepted a cache of another model or of other pairs.
            layers = _check(file, config, pair_ids)
            if layer not in layers:
                raise CacheError(f"{file.filename} has no layer {layer}, "
                                 f"only {layers}")
            values[variant] = file["activations"][:, layers.index(layer)]
    return values["corrupted"].astype(np.float64) - values["clean"]
