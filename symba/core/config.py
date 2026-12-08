"""Settings shared by every module.

Each module extends :class:`BaseConfig` with its settings. ``partial()``, the
default, evaluates on a fixed number of pairs per operation, and ``full()`` on
all held-out pairs.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from symba.core.constants import MODELS, OPERATIONS

PRESETS = ("partial", "full")
DEVICES = ("auto", "cpu", "cuda", "mps")
DTYPES = ("float32", "float16", "bfloat16")


def option(default: Any, help: str):
    """A setting with a default value and the help text of its option."""
    if isinstance(default, list):
        return field(default_factory=lambda: list(default),
                     metadata={"help": help})
    return field(default=default, metadata={"help": help})


@dataclass
class BaseConfig:
    """Model, data, folder and execution settings."""

    PRESETS = PRESETS

    preset: str = option("partial", "name of the preset")

    model: str = option("", "short model name: " + ", ".join(MODELS))
    model_id: str = option(
        "", "Hugging Face name or local folder; needed for a model that is "
            "not in the list")
    model_revision: str = option("main", "Hugging Face revision")

    operations: List[str] = option(OPERATIONS, "operations to analyse")

    data_dir: str = option("data/pairs", "folder with the pairs")
    splits_dir: str = option("data/splits", "folder with the fold files")
    cache_dir: str = option("data/activation_cache",
                            "folder with the cached activations")
    results_dir: str = option("results", "folder for the results")

    seed: int = option(42, "seed of every random draw in an analysis")
    split_seed: int = option(42, "seed of the fold assignment")
    cv_folds: int = option(5, "number of cross-validation folds")

    device: str = option("auto", "auto, cpu, cuda or mps")
    dtype: str = option("float32", "float32, float16 or bfloat16")
    batch_size: int = option(16, "prompts per forward pass")

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; "
                             f"choose from {PRESETS}")
        if self.model and self.model not in MODELS and not self.model_id:
            raise ValueError(f"unknown model {self.model!r}; choose from "
                             f"{sorted(MODELS)} or give model_id")
        unknown = [op for op in self.operations if op not in OPERATIONS]
        if unknown:
            raise ValueError(f"unknown operations {unknown}; "
                             f"choose from {OPERATIONS}")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")
        if self.device not in DEVICES:
            raise ValueError(f"unknown device {self.device!r}; "
                             f"choose from {DEVICES}")
        if self.dtype not in DTYPES:
            raise ValueError(f"unknown dtype {self.dtype!r}; "
                             f"choose from {DTYPES}")

    @classmethod
    def partial(cls, **settings) -> "BaseConfig":
        """Evaluate on a fixed number of pairs per operation."""
        return cls(preset="partial", **settings)

    @classmethod
    def full(cls, **settings) -> "BaseConfig":
        """Evaluate on all held-out pairs."""
        return cls(preset="full", **settings)

    @property
    def hf_name(self) -> str:
        """Name or folder the model is loaded from."""
        if self.model_id:
            return self.model_id
        if not self.model:
            raise ValueError("no model given")
        return MODELS[self.model]

    def stage_dir(self, stage: str) -> Path:
        """Result folder of one stage: ``results/<preset>/<model>/<stage>``."""
        folder = Path(self.results_dir) / self.preset
        return folder / self.model / stage if self.model else folder / stage

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
