"""The figures of the paper and the thesis, as PDF files, from the results of
all models."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import (FuncFormatter, LogLocator,  # noqa: E402
                               NullFormatter)

from symba.core.constants import (COMPONENTS, OPERATION_TO_LABEL,  # noqa
                                  OPERATIONS)
from symba.visualisation.tables import (  # noqa: E402
    MODEL_NAMES, OPERATION_NAMES, PaperConfig, Results)

log = logging.getLogger("symba")

COLOURS = {"negation": "#6D4594", "antonymy": "#416D9B",
           "quantification": "#3D8271", "abstraction": "#AD6E32",
           "specification": "#9C4967", "co_hyponyms": "#76743C"}
# Contradiction operations solid, neutral ones dashed.
STYLES = {operation: "-" if label == "CONTRADICTION" else "--"
          for operation, label in OPERATION_TO_LABEL.items()}
COMPONENT_NAMES = {"resid_post": "residual stream",
                   "attn_out": "attention output", "mlp_out": "MLP output"}
SHORT_OPERATIONS = {"negation": "Neg", "antonymy": "Ant",
                    "quantification": "Quant", "abstraction": "Abst",
                    "specification": "Spec", "co_hyponyms": "Co-h"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "axes.edgecolor": "#666666",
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
                color=COLOURS[operation], ls=STYLES[operation], lw=1.2,
                label=OPERATION_NAMES[operation])
    ax.axhline(1.0, color="black", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title)


def _grid(panels: int, height: float):
    """Two columns of panels; unused panels are hidden."""
    columns = 2 if panels > 1 else 1
    rows = (panels + 1) // 2
    fig, axes = plt.subplots(rows, columns,
                             figsize=(6.3, height * rows + 0.9),
                             squeeze=False)
    for ax in axes.flat[panels:]:
        ax.set_visible(False)
    return fig, axes


def _limit(largest: float) -> float:
    """Symmetric colour limit: the largest value rounded up, to one
    decimal below 1 and to an integer above."""
    return np.ceil(largest * 10) / 10 if largest < 1 else np.ceil(largest)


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
    """Margin change over the random baseline, source by target operation,
    on a symmetric colour scale per model."""
    found = _available(results, "transfer_stats", "transfer_stats.json")
    if not found:
        return None
    fig, axes = _grid(len(found), 2.6)
    labels = [SHORT_OPERATIONS[operation] for operation in OPERATIONS]
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#eeeeee")
    for ax, (model, transfer) in zip(axes.flat, found.items()):
        matrix = np.full((len(OPERATIONS), len(OPERATIONS)), np.nan)
        for cell in transfer["cells"]:
            if not cell["is_diagonal"]:
                matrix[OPERATIONS.index(cell["source_op"]),
                       OPERATIONS.index(cell["target_op"])] = \
                    cell["margin_excess_over_random"]
        limit = _limit(np.nanmax(np.abs(matrix)))
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap,
                          norm=norm, interpolation="none")
        digits = 1 if limit > 5 else 2
        for i in range(len(OPERATIONS)):
            for j in range(len(OPERATIONS)):
                if i == j:
                    ax.text(j, i, "--", ha="center", va="center",
                            fontsize=6.5, color="#727272")
                    continue
                red, green, blue, _ = cmap(norm(matrix[i, j]))
                dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
                ax.text(j, i, f"{matrix[i, j]:.{digits}f}".replace("-0.00",
                                                                  "0.00"),
                        ha="center", va="center", fontsize=6.5,
                        color="white" if dark else "#202020")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        meta = results.json(model, "cross_operation",
                            "cross_operation_meta.json")
        ax.set_title(MODEL_NAMES[model] + (f" (layer {meta['layer']})"
                                           if meta else ""))
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                           ticks=[-limit, 0, limit])
        bar.outline.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("target operation")
    for ax in axes[:, 0]:
        ax.set_ylabel("source operation")
    fig.suptitle("Margin excess over random", fontsize=9)
    fig.tight_layout()
    return fig


def bootstrap_band(curves: np.ndarray, samples: int, seed: int,
                   level: float = 0.95) -> tuple:
    """Pointwise percentile interval of the mean curve, resampling whole
    curves."""
    generator = np.random.default_rng(seed)
    rows = generator.integers(0, len(curves), size=(samples, len(curves)))
    means = curves[rows].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return (np.percentile(means, tail, axis=0),
            np.percentile(means, 100 - tail, axis=0))


def lens_trajectories(results: Results):
    """Logit-lens margin per operation across relative depth, with pointwise
    95% bootstrap intervals."""
    found = _available(results, "dla", "dla_results.json")
    if not found:
        return None
    columns = 2 if len(found) > 1 else 1
    rows = (len(found) + 1) // 2
    fig, axes = plt.subplots(rows, columns, figsize=(6.3, 2.4 * rows + 1.2),
                             sharex=True, squeeze=False)
    for ax in axes.flat[len(found):]:
        ax.set_visible(False)
    pairs = set()
    for ax, (model, attribution) in zip(axes.flat, found.items()):
        for operation in OPERATIONS:
            curves = np.asarray(
                attribution[operation]["logit_lens_per_example"], float)
            pairs.add(len(curves))
            mean = np.asarray(attribution[operation]["logit_lens_mean"])
            depth = np.linspace(0, 1, len(mean))
            low, high = bootstrap_band(curves, results.config.lens_bootstrap,
                                       results.config.seed)
            ax.fill_between(depth, low, high, color=COLOURS[operation],
                            alpha=0.11, linewidth=0)
            ax.plot(depth, mean, color=COLOURS[operation],
                    ls=STYLES[operation], lw=1.15,
                    label=OPERATION_NAMES[operation])
        ax.axhline(0.0, color="#626262", lw=0.65, zorder=0)
        ax.grid(axis="y", color="#DEDEDE", lw=0.45, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75",
                                                 "1"])
        ax.set_title(MODEL_NAMES[model])
    fig.supylabel("Target-relation minus entailment logit margin",
                  fontsize=8.5)
    fig.supxlabel(r"Relative depth, $l/(L-1)$", fontsize=8.5, y=0.145)
    count = ", ".join(str(number) for number in sorted(pairs))
    fig.text(0.5, 0.008, f"Shading: pointwise 95% intervals; {count} "
                        "examples per operation", ha="center", fontsize=7.5,
             color="#555555")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    _legend(fig, axes, columns=3)
    fig.legends[0].set_bbox_to_anchor((0.5, 0.03))
    return fig


def dla_component_balance(results: Results):
    """Sum over layers of the positive mean direct attribution of the
    attention and MLP outputs."""
    found = _available(results, "dla", "dla_results.json")
    if not found:
        return None
    fig, axes = _grid(len(found), 2.2)
    positions = np.arange(len(OPERATIONS))
    for ax, (model, attribution) in zip(axes.flat, found.items()):
        for shift, key, name, colour in (
                (-0.17, "dla_attn_mean", "Attention", "#416D9B"),
                (0.17, "dla_mlp_mean", "MLP", "#785096")):
            ax.barh(positions + shift,
                    [np.clip(attribution[operation][key], 0, None).sum()
                     for operation in OPERATIONS], 0.30, color=colour,
                    label=name)
        ax.set_yticks(positions, [OPERATION_NAMES[operation]
                                  for operation in OPERATIONS])
        ax.invert_yaxis()
        ax.set_title(MODEL_NAMES[model])
        ax.grid(axis="x", color="#DEDEDE", lw=0.45)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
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
