"""Settings, activation differences and folds, and subspaces of an operation."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from symba.core.config import BaseConfig, option
from symba.core.constants import COMPONENTS
from symba.core.run import MissingInputError
from symba.data.splits import load_splits, train_test_indices
from symba.models.activations import cached_layers, load_deltas

Folds = List[Tuple[np.ndarray, np.ndarray]]


@dataclass
class RepresentationConfig(BaseConfig):
    """Shared settings, and the settings of the analyses of the activations."""

    components: List[str] = option(
        COMPONENTS, "activations to analyse: " + ", ".join(COMPONENTS))
    layers: List[int] = option([], "layers to analyse (default: all in the "
                                   "cache)")
    rank: int = option(4, "dimensions of the subspace of an operation")
    ranks: List[int] = option([1, 2, 4, 8, 16], "ranks of the rank sweep "
                                                 "and the captured energy")
    null_subspaces: int = option(
        1000, "random subspaces of the null distribution of the selectivity")
    random_controls: int = option(
        10, "random subspaces the classification is compared with")
    stats_component: str = option(
        "resid_post", "activation of the classification tests")
    stats_layer: int = option(
        -1, "layer of the classification tests (default: the layer with the "
            "best balanced accuracy)")
    projection_dims: List[int] = option(
        [3, 6, 12, 24, 48, 96], "dimensions of the single random projections "
                                "of the classification tests")
    extra_random_draws: int = option(
        25, "random subspaces at the analysis rank that the classification "
            "tests compare the fitted subspaces with")
    bootstrap_samples: int = option(10000, "samples of the bootstrap")
    permutations: int = option(
        1000, "label permutations of the classification test")

    def __post_init__(self):
        super().__post_init__()
        unknown = [name for name in [*self.components, self.stats_component]
                   if name not in COMPONENTS]
        if unknown:
            raise ValueError(f"unknown components {unknown}; "
                             f"choose from {COMPONENTS}")
        if self.rank < 1 or min(self.ranks, default=0) < 1:
            raise ValueError("ranks must be at least 1")
        if self.random_controls < 2:
            raise ValueError("random_controls must be at least 2")
        if self.extra_random_draws < 2 or min(self.projection_dims,
                                              default=1) < 1:
            raise ValueError("extra_random_draws must be at least 2 and "
                             "projection_dims at least 1")

    def analysed_layers(self, component: str) -> List[int]:
        """Layers in the cache, or the configured ones."""
        found = cached_layers(self, component, self.operations[0])
        missing = [layer for layer in self.layers if layer not in found]
        if missing:
            raise MissingInputError(
                f"layers {missing} of {component} are not in the cache, which "
                f"has {found}; extract them with: python -m "
                f"symba.scripts.extract_activations --model {self.model} "
                f"--layers ...")
        return [layer for layer in found if layer in self.layers] \
            if self.layers else found


@dataclass
class Subspace:
    """Basis of a subspace, with the spectrum of the fit."""

    basis: np.ndarray            # (rank, width), orthonormal rows
    singular_values: np.ndarray
    total_energy: float = 0.0

    def coordinates(self, rows: np.ndarray) -> np.ndarray:
        """Coordinates of the rows in the basis."""
        return rows @ self.basis.T

    def first(self, rank: int) -> "Subspace":
        """Subspace of the first ``rank`` basis vectors of this fit."""
        rank = max(1, min(int(rank), self.basis.shape[0]))
        return Subspace(self.basis[:rank].copy(), self.singular_values,
                        self.total_energy)

    def captured_energy(self) -> float:
        """Share of the energy of the fitted deltas inside the subspace."""
        if self.total_energy <= 0:
            return 0.0
        rank = self.basis.shape[0]
        return float((self.singular_values ** 2)[:rank].sum()
                     / self.total_energy)


def fit_subspace(deltas: np.ndarray, rank: int) -> Subspace:
    """Subspace of the first ``rank`` right singular vectors of the deltas.

    The deltas are not centred, which keeps their mean change inside the
    subspace.
    """
    rows = np.asarray(deltas, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError(f"expected (pairs, width) deltas, got {rows.shape}")
    smallest = min(rows.shape)
    rank = max(1, min(rank, smallest))
    if rank < smallest:
        # A fixed start vector makes the fit deterministic.
        start = np.ones(smallest) / np.sqrt(smallest)
        _, values, vectors = svds(rows, k=rank, which="LM", v0=start,
                                  return_singular_vectors=True,
                                  solver="arpack")
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[order]
    else:
        _, values, vectors = np.linalg.svd(rows, full_matrices=False)
    return Subspace(basis=vectors[:rank].copy(), singular_values=values,
                    total_energy=float(np.square(rows).sum()))


def random_orthonormal_basis(width: int, rank: int,
                             rng: np.random.Generator) -> np.ndarray:
    """Basis of a random subspace, from the QR decomposition of noise."""
    q, _ = np.linalg.qr(rng.standard_normal((width, rank)))
    return q.T.copy()


def operation_folds(config: BaseConfig, data: Dict[str, pd.DataFrame]
                    ) -> Dict[str, Folds]:
    """Training and test rows of every fold, per operation."""
    splits = load_splits(config)
    return {operation: [train_test_indices(pairs, splits, operation, fold)
                        for fold in range(config.cv_folds)]
            for operation, pairs in data.items()}


def operation_deltas(config: BaseConfig, data: Dict[str, pd.DataFrame],
                     component: str, layer: int) -> Dict[str, np.ndarray]:
    """Corrupted minus clean activations, per operation, in the pairs' order."""
    return {operation: load_deltas(config, component, operation, layer,
                                   pairs["pair_id"].tolist())
            for operation, pairs in data.items()}
