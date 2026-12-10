"""Analyses of the activation differences between the two prompts of a pair."""

from symba.representation.classification import (classification,
                                                  classification_stats,
                                                  classify_operations,
                                                  random_subspace_controls)
from symba.representation.controls import label_controls, surface_controls
from symba.representation.ranks import (classify_ranks, explained_variance,
                                        rank_sensitivity)
from symba.representation.selectivity import (energy_proportion,
                                              selectivity,
                                              selectivity_ratio,
                                              selectivity_with_null)
from symba.representation.subspaces import (RepresentationConfig, Subspace,
                                            fit_subspace, operation_deltas,
                                            operation_folds,
                                            random_orthonormal_basis)

__all__ = [
    "RepresentationConfig",
    "Subspace",
    "classification",
    "classification_stats",
    "classify_operations",
    "classify_ranks",
    "energy_proportion",
    "explained_variance",
    "fit_subspace",
    "label_controls",
    "operation_deltas",
    "operation_folds",
    "random_orthonormal_basis",
    "random_subspace_controls",
    "rank_sensitivity",
    "selectivity",
    "selectivity_ratio",
    "selectivity_with_null",
    "surface_controls",
]
