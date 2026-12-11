"""The paper's figures, as PDF files, from the results of all models."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.ticker import (FuncFormatter, LogLocator,  # noqa: E402
                               NullFormatter)

from symba.core.constants import COMPONENTS, OPERATIONS  # noqa: E402
from symba.visualisation.tables import (  # noqa: E402
    MODEL_NAMES, OPERATION_NAMES, PaperConfig, Results)

log = logging.getLogger("symba")

COLOURS = dict(zip(OPERATIONS, plt.get_cmap("tab10").colors))
COMPONENT_NAMES = {"resid_post": "residual stream",
                   "attn_out": "attention output", "mlp_out": "MLP output"}
SHORT_OPERATIONS = {"negation": "Neg", "antonymy": "Ant",
                    "quantification": "Quant", "abstraction": "Abst",
                    "specification": "Spec", "co_hyponyms": "Co-h"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def _available(results: Results, stage: str, name: str) -> Dict[str, Any]:
    found = {}
    for model in results.config.models:
        data = results.json(model, stage, name)
        if data is not None:
            found[model] = data
    return found


def _legend(fig, axes, columns: int = 0) -> None:
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=columns or len(labels), frameon=False,
               bbox_to_anchor=(0.5, 0.0))


def _width(panels: int) -> float:
    """Figure width for a row of panels, wide enough for the legend."""
    return max(1.8 * panels + 0.6, 6.3)


def _row_legend(fig, axes, panels: int) -> None:
    """Legend below a row of panels: one line from four panels on."""
    columns = len(OPERATIONS) if panels >= 4 else 3
    fig.tight_layout(rect=(0, 0.1 if panels >= 4 else 0.2, 1, 1))
    _legend(fig, axes, columns)


def _selectivity_axis(ax, values: Dict[str, Dict], title: str) -> None:
    layers = sorted(values, key=int)
    for operation in OPERATIONS:
        ax.plot([int(layer) for layer in layers],
                [values[layer][operation]["rho"] for layer in layers],
                color=COLOURS[operation], lw=1.2,
                label=OPERATION_NAMES[operation])
    ax.axhline(1.0, color="black", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title)


def selectivity_profiles(results: Results):
    """Selectivity per operation across the layers of the residual stream."""
    found = _available(results, "selectivity", "selectivity_results.json")
    if not found:
        return None
    fig, axes = plt.subplots(1, len(found), figsize=(_width(len(found)), 2.3),
                             squeeze=False)
    for ax, (model, selectivity) in zip(axes[0], found.items()):
        _selectivity_axis(ax, selectivity["resid_post"], MODEL_NAMES[model])
        ax.set_xlabel("layer")
    axes[0, 0].set_ylabel(r"selectivity $\rho$")
    _row_legend(fig, axes, len(found))
    return fig


def selectivity_components(results: Results):
    """Selectivity per operation across the layers of each component."""
    found = _available(results, "selectivity", "selectivity_results.json")
    if not found:
        return None
    fig, axes = plt.subplots(len(found), len(COMPONENTS),
                             figsize=(6.3, 1.6 * len(found) + 0.5),
                             squeeze=False)
    for row, (model, selectivity) in zip(axes, found.items()):
        for ax, component in zip(row, COMPONENTS):
            _selectivity_axis(ax, selectivity[component],
                              f"{MODEL_NAMES[model]}, "
                              f"{COMPONENT_NAMES[component]}")
        row[0].set_ylabel(r"$\rho$")
    for ax in axes[-1]:
        ax.set_xlabel("layer")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _legend(fig, axes, columns=3)
    return fig


def transfer_heatmaps(results: Results):
    """Margin change over the random baseline, source by target operation."""
    found = _available(results, "transfer_stats", "transfer_stats.json")
    if not found:
        return None
    columns = 2 if len(found) > 1 else 1
    rows = (len(found) + 1) // 2
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns,
                                                     2.7 * rows),
                             squeeze=False)
    for ax in axes.flat[len(found):]:
        ax.set_visible(False)
    labels = [SHORT_OPERATIONS[operation] for operation in OPERATIONS]
    for ax, (model, transfer) in zip(axes.flat, found.items()):
        matrix = np.full((len(OPERATIONS), len(OPERATIONS)), np.nan)
        for cell in transfer["cells"]:
            if not cell["is_diagonal"]:
                matrix[OPERATIONS.index(cell["source_op"]),
                       OPERATIONS.index(cell["target_op"])] = \
                    cell["margin_excess_over_random"]
        low, high = np.nanmin(matrix), np.nanmax(matrix)
        image = ax.imshow(np.ma.masked_invalid(matrix), cmap="coolwarm",
                          vmin=low, vmax=high)
        number = "{:.1f}" if high > 5 else "{:.2f}"
        for i in range(len(OPERATIONS)):
            for j in range(len(OPERATIONS)):
                ax.text(j, i, "--" if i == j else number.format(matrix[i, j]),
                        ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(length=0)
        p_value = transfer["same_vs_cross_label"]["p_value_one_sided"]
        ax.set_title(f"{MODEL_NAMES[model]} "
                     f"($p={p_value:.4f}$)" if p_value < 0.01 else
                     f"{MODEL_NAMES[model]} ($p={p_value:.3f}$)")
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("margin excess over random")
    for ax in axes[-1]:
        ax.set_xlabel("target operation")
    for ax in axes[:, 0]:
        ax.set_ylabel("source operation")
    fig.tight_layout()
    return fig


def lens_trajectories(results: Results):
    """Logit-lens margin per operation across relative depth."""
    found = _available(results, "dla", "dla_results.json")
    if not found:
        return None
    fig, axes = plt.subplots(1, len(found), figsize=(_width(len(found)), 2.3),
                             squeeze=False)
    for ax, (model, attribution) in zip(axes[0], found.items()):
        for operation in OPERATIONS:
            curve = attribution[operation]["logit_lens_mean"]
            ax.plot(np.linspace(0, 1, len(curve)), curve, lw=1.2,
                    color=COLOURS[operation],
                    label=OPERATION_NAMES[operation])
        ax.axhline(0.0, color="black", ls=":", lw=0.8)
        ax.set_title(MODEL_NAMES[model])
        ax.set_xlabel("relative depth")
    axes[0, 0].set_ylabel("label margin")
    _row_legend(fig, axes, len(found))
    return fig


def dla_component_balance(results: Results):
    """Summed positive direct attribution of attention and MLP outputs."""
    found = _available(results, "dla", "dla_results.json")
    if not found:
        return None
    columns = 2 if len(found) > 1 else 1
    rows = (len(found) + 1) // 2
    fig, axes = plt.subplots(rows, columns, figsize=(3.0 * columns,
                                                     1.9 * rows + 0.3),
                             squeeze=False)
    for ax in axes.flat[len(found):]:
        ax.set_visible(False)
    positions = np.arange(len(OPERATIONS))
    for ax, (model, attribution) in zip(axes.flat, found.items()):
        for shift, key, name, colour in (
                (-0.18, "dla_attn_mean", "attention", "tab:blue"),
                (0.18, "dla_mlp_mean", "MLP", "tab:orange")):
            ax.bar(positions + shift,
                   [np.clip(attribution[operation][key], 0, None).sum()
                    for operation in OPERATIONS], 0.36, color=colour,
                   label=name)
        ax.set_xticks(positions, [SHORT_OPERATIONS[operation]
                                  for operation in OPERATIONS])
        ax.set_title(MODEL_NAMES[model])
    for ax in axes[:, 0]:
        ax.set_ylabel("summed positive DLA")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _legend(fig, axes)
    return fig


def head_counts(pruning: Dict, layers: int, heads: int) -> np.ndarray:
    """Number of operations whose subnetwork keeps each head."""
    counts = np.zeros((heads, layers), dtype=int)
    for result in pruning["operations"].values():
        for layer, head in result["heads"]:
            counts[head, layer] += 1
    return counts


def _gate_shape(results: Results, model: str) -> Optional[tuple]:
    folder = (Path(results.config.results_dir) / results.config.preset
              / model / "subnetwork_pruning")
    for path in sorted(folder.glob("gates_*.pt")):
        return tuple(torch.load(path)["log_alpha"].shape)
    results.missing.append(str(folder / "gates_<operation>.pt"))
    return None


def pruning_head_overlap(results: Results):
    """Heads kept by each number of operation subnetworks."""
    found = {}
    for model, pruning in _available(results, "subnetwork_pruning",
                                     "subnetwork_pruning.json").items():
        shape = _gate_shape(results, model)
        if shape is not None:
            found[model] = head_counts(pruning, *shape)
    if not found:
        return None
    operations = len(OPERATIONS)
    norm = BoundaryNorm(np.arange(-0.5, operations + 1.5), 256)
    fig, axes = plt.subplots(
        len(found), 1, figsize=(6.6, 1.8 * len(found)),
        constrained_layout=True, squeeze=False,
        gridspec_kw={"height_ratios": [counts.shape[0]
                                       for counts in found.values()]})
    for ax, (model, counts) in zip(axes[:, 0], found.items()):
        image = ax.imshow(counts, aspect="auto", origin="lower",
                          cmap="Blues", norm=norm, interpolation="nearest")
        heads, layers = counts.shape
        ax.set_title(MODEL_NAMES[model])
        ax.set_ylabel("head")
        ax.set_xticks(range(0, layers, 4))
        ax.set_yticks(sorted({0, heads // 2, heads - 1}))
    axes[-1, 0].set_xlabel("layer")
    bar = fig.colorbar(image, ax=axes[:, 0], shrink=0.6,
                       ticks=range(operations + 1), pad=0.015)
    bar.set_label(f"operations retaining head (of {operations})")
    return fig, {model: {
        "heads": int(counts.size),
        "union": int((counts > 0).sum()),
        "shared_core": int((counts == operations).sum()),
        "shared_core_fraction": float((counts == operations).mean())}
        for model, counts in found.items()}


PAPER_FIGURES = [selectivity_profiles, transfer_heatmaps,
                 selectivity_components, lens_trajectories,
                 pruning_head_overlap]
THESIS_FIGURES = [dla_component_balance]


def paper_figures(config: PaperConfig, run) -> Dict[str, Any]:
    """Draw every figure that the available results allow."""
    results = Results(config)
    summary: Dict[str, Any] = {"figures": []}
    for draw in PAPER_FIGURES + THESIS_FIGURES:
        figure = draw(results)
        if isinstance(figure, tuple):
            figure, summary[draw.__name__] = figure
        if figure is None:
            continue
        name = f"fig_{draw.__name__}.pdf"
        figure.savefig(run.path(name))
        plt.close(figure)
        summary["figures"].append(name)
    missing: List[str] = sorted(set(results.missing))
    for path in missing:
        log.warning("missing: %s", path)
    summary["missing_results"] = missing
    run.save_json("figures.json", summary)
    return summary
