"""The paper's tables, as LaTeX and CSV, from the results of all models.

Each table is written as ``<name>.tex`` (the layout of the paper) and
``<name>.csv`` (the same numbers). Models whose results are missing are left
out of a table, with a message.
"""

import json
import logging
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from symba.core.config import BaseConfig, option
from symba.core.constants import DOMAINS, MODELS, OPERATIONS
from symba.core.files import read_jsonl

log = logging.getLogger("symba")

MODEL_NAMES = {"qwen_1_7b": "Qwen-1.7B", "phi_3": "Phi-3",
               "qwen2_5_3b_instruct": "Qwen-3B", "gemma_3_4b_it": "Gemma-4B"}
SHORT_NAMES = {"qwen_1_7b": "Q-1.7B", "phi_3": "Phi-3",
               "qwen2_5_3b_instruct": "Q-3B", "gemma_3_4b_it": "Gemma"}
OPERATION_NAMES = {"negation": "Negation", "antonymy": "Antonymy",
                   "quantification": "Quantification",
                   "abstraction": "Abstraction",
                   "specification": "Specification",
                   "co_hyponyms": "Co-hyponymy"}


@dataclass
class PaperConfig(BaseConfig):
    """Shared settings, and the choices of the paper's tables and figures."""

    models: List[str] = option(list(MODELS), "models of the tables and "
                                             "figures")
    rq1_components: List[str] = option(
        ["gemma_3_4b_it:mlp_out"],
        "model:component pairs whose RQ1 accuracies come from another "
        "component than the residual stream")
    steering_strength: float = option(2.0, "relative strength of the "
                                           "steering tables")
    unstable_effect: float = option(
        0.01, "full-model margin change below which pruning ratios are "
              "left out")
    examples: str = option("data/examples.jsonl", "file of the examples")


class Results:
    """Reads the result files of the models of one preset."""

    def __init__(self, config: PaperConfig):
        self.config = config
        self.missing: List[str] = []

    def json(self, model: str, stage: str, name: str) -> Optional[Any]:
        path = (Path(self.config.results_dir) / self.config.preset / model
                / stage / name)
        if not path.exists():
            self.missing.append(str(path))
            return None
        with open(path, encoding="utf-8") as file:
            return json.load(file)


def fixed(value: float, digits: int) -> str:
    """The value with ``digits`` decimals."""
    return f"{value:.{digits}f}"


def _dot(value: float, digits: int = 2, short_one: bool = True) -> str:
    """A number below 1 without its leading zero; 1 as ``1.0`` when
    ``short_one`` is set; ``--`` for a missing value."""
    if value != value:
        return "--"
    text = fixed(value, digits)
    if short_one and text.startswith("1.") and set(text[2:]) == {"0"}:
        return "1.0"
    return text[1:] if text.startswith("0.") else text


def _signed(value: float) -> str:
    text = fixed(value, 2)
    return f"${text if text.startswith('-') else '+' + text}$"


def best_classification_layer(classification: Dict, component: str) -> str:
    """Layer with the best subspace balanced accuracy."""
    layers = classification[component]
    return max(layers, key=lambda layer:
               layers[layer]["subspace"]["mean_balanced_accuracy"])


def _components(config: PaperConfig) -> Dict[str, str]:
    pairs = (item.split(":") for item in config.rq1_components)
    return {model: component for model, component in pairs}


def _latex(columns: str, header: List[str], rows: List[List[str]],
           caption: str, label: str, star: bool = False,
           extra_header: str = "", resize: bool = False,
           footer: Optional[List[str]] = None) -> str:
    env = "table*" if star else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", "\\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if resize:
        lines.append("\\resizebox{\\columnwidth}{!}{")
    lines += [f"\\begin{{tabular}}{{{columns}}}", "\\toprule"]
    if extra_header:
        lines.append(extra_header)
    lines += [" & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    if footer:
        lines += ["\\midrule", " & ".join(footer) + " \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if resize:
        lines.append("}")
    lines.append(f"\\end{{{env}}}")
    return "\n".join(lines) + "\n"


Table = Dict[str, Any]


def rq1_table(results: Results) -> Optional[Table]:
    """Classification, selectivity and captured energy per model."""
    config = results.config
    overrides = _components(config)
    rows, records = [], []
    for model in config.models:
        classification = results.json(model, "classification",
                                      "classification_results.json")
        summary = results.json(model, "selectivity",
                               "statistics_summary.json")
        selectivity = results.json(model, "selectivity",
                                   "selectivity_results.json")
        if not (classification and summary and selectivity):
            continue
        component = overrides.get(model, "resid_post")
        layer = best_classification_layer(classification, component)
        cell = classification[component][layer]
        best = summary["families"]["selectivity_best_layer"]["best"][
            "resid_post"]
        per_operation = selectivity["resid_post"][str(best["layer"])]
        top = max(per_operation, key=lambda name: per_operation[name]["rho"])
        layers = len(classification["resid_post"])
        energy = results.json(model, "explained_variance",
                              "explained_variance.json")
        resid_layer = best_classification_layer(classification,
                                                "resid_post")
        captured = float(np.mean([
            report["per_rank"]["4"]["held_out_ev"] for report
            in energy["resid_post"][resid_layer].values()])) \
            if energy else float("nan")
        record = {
            "model": model, "component": component, "layer": int(layer),
            "subspace": cell["subspace"]["mean_balanced_accuracy"],
            "raw": cell["raw_delta_baseline"]["mean_balanced_accuracy"],
            "random": cell["random_subspace_control"]["mean_balanced"],
            "mean_rho": best["mean_rho"], "rho_layer": best["layer"],
            "layers": layers, "top_operation": top,
            "top_rho": per_operation[top]["rho"], "captured_energy": captured}
        records.append(record)
        name = OPERATION_NAMES[top]
        name = "Quantif.\\" if top == "quantification" else \
            "Co-hyp.\\" if top == "co_hyponyms" else name
        rows.append([
            MODEL_NAMES[model], fixed(record["subspace"], 3),
            fixed(record["raw"], 3), fixed(record["random"], 3),
            f"{fixed(record['mean_rho'], 1)} ({best['layer']}/{layers})",
            f"{name} ({fixed(record['top_rho'], 1)})",
            fixed(captured, 2) if energy else "--"])
    if not rows:
        return None
    return {"name": "rq1", "records": records, "latex": _latex(
        "lcccccc",
        ["\\textbf{Model}", "subsp.", "raw", "random", "$\\bar{\\rho}$ "
         "(layer)", "top operation", "EV$_{k=4}$"], rows,
        "\\textbf{RQ1 summary at the best layer per model}: balanced "
        "accuracy (subspace, raw, random mean of ten draws); mean "
        "selectivity $\\bar{\\rho}$ (layer); top operation ($\\rho$); "
        "held-out captured energy at $k{=}4$.", "tab:rq1", resize=True,
        extra_header="& \\multicolumn{3}{c}{Balanced accuracy} & & & \\\\\n"
                     "\\cmidrule(lr){2-4}")}


def _steering_records(results: Results, model: str) -> Optional[List[Dict]]:
    steering = results.json(model, "relative_steering",
                            "steering_results.json")
    if steering is None:
        return None
    return [record for record in steering["records"]
            if record["regime"] == "forward" and record["alpha_spec"]
            == results.config.steering_strength]


def rq2_table(results: Results) -> Optional[Table]:
    """Best forward margin change per direction type and model."""
    methods = ["caa", "svd", "relation_caa", "caa_label_residualised"]
    rows, records, bands = [], [], []
    for model in results.config.models:
        steering = _steering_records(results, model)
        if not steering:
            continue
        best = {method: max(record["delta_margin_mean"]
                            for record in steering
                            if record["method"] == method)
                for method in methods}
        random = [control["delta_margin_mean"] for record in steering
                  for control in record["random_controls"]]
        records.append({"model": model, **best,
                        "random_mean": float(np.mean(random)),
                        "random_min": float(np.min(random)),
                        "random_max": float(np.max(random))})
        rows.append([MODEL_NAMES[model]] + [_signed(best[method])
                                            for method in methods])
        low, high = _signed(np.min(random)), _signed(np.max(random))
        extremes = (f"$\\pm {high[2:]}" if low == f"$-{high[2:]}"
                    else f"{low}, {high}")
        bands.append(f"{MODEL_NAMES[model]} {_signed(np.mean(random))} "
                     f"({extremes})")
    if not rows:
        return None
    strength = results.config.steering_strength
    return {"name": "rq2", "records": records, "latex": _latex(
        "lcccc", ["\\textbf{Model}", "CAA", "SVD", "relation", "residual."],
        rows,
        f"\\textbf{{Forward steering at relative strength $s{{=}}"
        f"{strength}$}}: best margin change over layers and operations per "
        f"direction type. Per-model random-direction bands (mean; "
        f"extremes): {'; '.join(bands)}.", "tab:rq2",
        extra_header="& \\multicolumn{2}{c}{Operation dirs.} & "
                     "\\multicolumn{2}{c}{Controls} \\\\\n"
                     "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}")}


def _per_operation(results: Results, name: str, label: str, caption: str,
                   cell: Callable[[str], Optional[Callable[[str], str]]],
                   header_row: Optional[Callable[[str], str]] = None,
                   star: bool = False) -> Optional[Table]:
    """A table with one row per operation and one column per model."""
    models, cells = [], {}
    for model in results.config.models:
        reader = cell(model)
        if reader is not None:
            models.append(model)
            cells[model] = reader
    if not models:
        return None
    rows = [[OPERATION_NAMES[operation]] + [cells[model](operation)
                                            for model in models]
            for operation in OPERATIONS]
    names = [f"\\textbf{{{SHORT_NAMES[model]}}}" for model in models]
    if header_row:
        # The models above, the layers on the line of the row names.
        extra = " & ".join([""] + names) + " \\\\"
        header = ["\\textbf{Operation}"] + [header_row(model)
                                            for model in models]
    else:
        extra = ""
        header = ["\\textbf{Operation}"] + names
    return {"name": name, "models": models,
            "records": [dict(operation=operation, **{
                model: cells[model](operation) for model in models})
                for operation in OPERATIONS],
            "latex": _latex("l" + "c" * len(models), header, rows, caption,
                            label, star=star, extra_header=extra)}


def selectivity_table(results: Results) -> Optional[Table]:
    """Selectivity per operation at the best layer of the residual stream;
    a dagger marks tests that are not significant after Holm."""
    layers = {}

    def cell(model):
        summary = results.json(model, "selectivity",
                               "statistics_summary.json")
        selectivity = results.json(model, "selectivity",
                                   "selectivity_results.json")
        classification = results.json(model, "classification",
                                      "classification_results.json")
        if not (summary and selectivity):
            return None
        family = summary["families"]["selectivity_best_layer"]
        layer = family["best"]["resid_post"]["layer"]
        total = len(classification["resid_post"]) if classification else 0
        layers[model] = f"L{layer}/{total}" if total else f"L{layer}"
        values = selectivity["resid_post"][str(layer)]
        return lambda operation: fixed(values[operation]['rho'], 2) + (
            "" if family["holm"][f"resid_post/{operation}"]["significant"]
            else "$^{\\dagger}$")

    return _per_operation(
        results, "selectivity_full", "tab:selectivity_full",
        "Per-operation selectivity $\\rho$ at the best mean-selectivity "
        "layer of the residual stream. $^{\\dagger}$: not significant after "
        "Holm correction against 1,000 rank-matched random subspaces.",
        cell, header_row=lambda model: layers[model])


def _classification_cell(results: Results, model: str, stage: str,
                         name: str):
    classification = results.json(model, "classification",
                                  "classification_results.json")
    other = results.json(model, stage, name)
    if not (classification and other):
        return None, None
    return best_classification_layer(classification, "resid_post"), other


def recall_table(results: Results) -> Optional[Table]:
    """Recall per operation at the best classification layer, of the
    component of the RQ1 table."""
    overrides = _components(results.config)

    def cell(model):
        classification = results.json(model, "classification",
                                      "classification_results.json")
        if classification is None:
            return None
        component = overrides.get(model, "resid_post")
        layer = best_classification_layer(classification, component)
        both = classification[component][layer]
        return lambda operation: (
            _dot(both["subspace"]["per_operation_recall"][operation]) + "/"
            + _dot(both["raw_delta_baseline"]["per_operation_recall"]
                   [operation]))

    return _per_operation(
        results, "recall_full", "tab:recall_full",
        "Per-operation recall at the best classification layer: subspace "
        "features / raw differences.", cell)


def rank_table(results: Results) -> Optional[Table]:
    """Balanced accuracy and mean selectivity per rank."""
    ranks = ["1", "2", "4", "8", "16"]
    accuracy, selectivity, records = [], [], []
    for model in results.config.models:
        layer, sweep = _classification_cell(
            results, model, "rank_sensitivity", "rank_sensitivity.json")
        if layer is None:
            continue
        cells = sweep["resid_post"][layer]
        accuracies = [cells[rank]["classification"]["mean_balanced_accuracy"]
                      for rank in ranks]
        means = [float(np.mean(list(cells[rank]["selectivity_rho"]
                                    .values()))) for rank in ranks]
        records.append({"model": model, "layer": int(layer),
                        **{f"accuracy_k{rank}": value
                           for rank, value in zip(ranks, accuracies)},
                        **{f"mean_rho_k{rank}": value
                           for rank, value in zip(ranks, means)}})
        accuracy.append([MODEL_NAMES[model]]
                        + [_dot(value, 3) for value in accuracies])
        selectivity.append([MODEL_NAMES[model]]
                           + [fixed(value, 2) for value in means])
    if not records:
        return None
    return {"name": "rank_full", "records": records, "latex": _latex(
        "lccccc", ["\\textbf{Model}"] + [f"$k{{=}}{rank}$" for rank in ranks],
        accuracy + [["\\midrule"]] + selectivity,
        "Rank sweep at the best classification layer: balanced accuracy "
        "(top) and mean selectivity $\\bar{\\rho}$ (bottom) per rank $k$.",
        "tab:rank_full").replace("\\midrule \\\\", "\\midrule")}


def relation_controls_table(results: Results) -> Optional[Table]:
    """Relation controls at the best classification layer."""
    rows, records = [], []
    for model in results.config.models:
        layer, controls = _classification_cell(
            results, model, "label_controls", "label_controls.json")
        if layer is None:
            continue
        cell = controls["resid_post"][layer]
        within = cell["within_label"]
        probe = cell["label_probe"]["mean_accuracy"]
        negation = cell["residualised_selectivity"]["negation"]
        record = {"model": model, "layer": int(layer),
                  "within_contradiction":
                      within["CONTRADICTION"]["mean_accuracy"],
                  "within_neutral": within["NEUTRAL"]["mean_accuracy"],
                  "probe": probe,
                  "relation_dimensions":
                      cell["label_direction_features"]["mean_accuracy"],
                  "negation_rho": negation["rho_raw"],
                  "negation_rho_residualised": negation["rho_residualised"]}
        records.append(record)
        rows.append([
            MODEL_NAMES[model], _dot(record["within_contradiction"], 3),
            _dot(record["within_neutral"], 3),
            fixed(probe, 2) if round(probe, 3) == 1 else _dot(probe, 3),
            _dot(record["relation_dimensions"], 3),
            f"{fixed(negation['rho_raw'], 1)} $\\to$ "
            f"{fixed(negation['rho_residualised'], 1)}"])
    if not rows:
        return None
    return {"name": "label_controls_full", "records": records,
            "latex": _latex(
                "lccccc", ["\\textbf{Model}", "W-C", "W-N", "probe",
                           "rel-dim", "neg.\\ $\\rho$"], rows,
                "Relation-label controls at the best classification layer. "
                "W-C/W-N: three-way within-relation accuracy for the "
                "contradiction and neutral groups; probe: relation "
                "decodability from raw differences; rel-dim: six-way "
                "operation classification from relation-subspace "
                "coordinates alone; neg.\\ $\\rho$: negation selectivity "
                "before and after relation residualisation.",
                "tab:label_controls_full")}


def baselines_table(results: Results) -> Optional[Table]:
    """Accuracy without intervention: clean / corrupted prompts."""
    def cell(model):
        baseline = results.json(model, "baseline_predictions",
                                "baseline_predictions.json")
        if baseline is None:
            return None
        operations = baseline["operations"]
        return lambda operation: (
            _dot(operations[operation]["clean_accuracy"]) + "/"
            + _dot(operations[operation]["corrupted_accuracy"]))

    return _per_operation(
        results, "baselines", "tab:baselines",
        "Baseline accuracy per operation: clean pairs / modified pairs.",
        cell)


def steering_table(results: Results) -> Optional[Table]:
    """Best forward margin change of the mean direction per operation."""
    def cell(model):
        steering = _steering_records(results, model)
        if not steering:
            return None
        caa = [record for record in steering if record["method"] == "caa"]

        def best(operation):
            record = max((record for record in caa
                          if record["operation"] == operation),
                         key=lambda record: record["delta_margin_mean"])
            return (f"{fixed(record['delta_margin_mean'], 2)} "
                    f"({_dot(record['flip_to_target'])})")
        return best

    strength = results.config.steering_strength
    return _per_operation(
        results, "steering_full", "tab:steering_full",
        f"Best forward margin change per operation at $s{{=}}{strength}$ "
        "(CAA direction), with the flip rate at that cell in parentheses.",
        cell, star=True)


def pruning_table(results: Results) -> Optional[Table]:
    """Retained head fraction / faithfulness / completeness."""
    limit = results.config.unstable_effect

    def cell(model):
        pruning = results.json(model, "subnetwork_pruning",
                               "subnetwork_pruning.json")
        if pruning is None:
            return None

        def values(operation):
            result = pruning["operations"][operation]
            share = _dot(result["retained_fraction"], short_one=False)
            if abs(pruning["full_test_margin_change"][operation]) < limit:
                return f"{share}/--$^{{\\dagger}}$/--$^{{\\dagger}}$"
            retention = result["faithfulness"]["retention"]
            complete = result["completeness"]["completeness"]
            return (f"{share}/{_dot(retention, short_one=False)}/"
                    f"{_dot(complete, short_one=False)}")
        return values

    return _per_operation(
        results, "pruning_full", "tab:pruning_full",
        "Structured pruning per model and operation: retained head fraction "
        "/ faithfulness / completeness. $^{\\dagger}$: full-model margin "
        f"change below {limit} on the held-out pairs; ratios left out.",
        cell, star=True)


def retained_counts_table(config: PaperConfig) -> Table:
    """Examples per operation and domain."""
    counts = Counter((row["operation"], row["domain"])
                     for row in read_jsonl(config.examples))
    number = "{:,}".format
    rows, records = [], []
    for operation in OPERATIONS:
        values = [counts[operation, domain] for domain in DOMAINS]
        records.append({"operation": operation,
                        **dict(zip(DOMAINS, values)),
                        "total": sum(values)})
        rows.append([OPERATION_NAMES[operation]]
                    + [number(value) for value in values]
                    + [number(sum(values))])
    totals = [sum(counts[operation, domain] for operation in OPERATIONS)
              for domain in DOMAINS]
    footer = ["\\textbf{Total}"] + [f"\\textbf{{{number(value)}}}"
                                    for value in totals + [sum(totals)]]
    return {"name": "retained_counts", "records": records, "latex": _latex(
        "lrrrrrrr", ["\\textbf{Operation}"]
        + [f"\\textbf{{{domain.capitalize()}}}" for domain in DOMAINS]
        + ["\\textbf{Total}"], rows,
        f"Retained examples by operation and domain. The final dataset "
        f"contains {number(sum(totals))} contrastive pairs.",
        "tab:retained_counts", star=True, footer=footer)}


def dataset_stats_table(config: PaperConfig) -> Table:
    """Words per premise and hypothesis: median (minimum--maximum)."""
    rows_by: Dict[str, List[Dict]] = defaultdict(list)
    examples = list(read_jsonl(config.examples))
    for row in examples:
        rows_by[row["operation"]].append(row)

    def describe(rows: List[Dict], field: str) -> str:
        lengths = [len(row[field].split()) for row in rows]
        return (f"{statistics.median(lengths):g} "
                f"({min(lengths)}--{max(lengths)})")

    fields = ["premise", "clean", "corrupted"]
    rows, records = [], []
    for operation in sorted(rows_by):
        rows.append([f"\\op{{{OPERATION_NAMES[operation]}}}"]
                    + [describe(rows_by[operation], field)
                       for field in fields])
        records.append({"operation": operation,
                        **{field: describe(rows_by[operation], field)
                           for field in fields}})
    footer = ["\\textit{All operations}"] + [describe(examples, field)
                                             for field in fields]
    return {"name": "dataset_stats", "records": records, "latex": _latex(
        "lccc", ["\\textbf{Operation}", "\\textbf{Premise}",
                 "\\textbf{$H_{\\text{clean}}$}", "\\textbf{$H_o$}"], rows,
        "Descriptive statistics of the generated sentence universe. Values "
        "reported as median (min--max) words per field and operation.",
        "tab:dataset_stats", footer=footer)}


RESULT_TABLES = [rq1_table, rq2_table, selectivity_table, recall_table,
                 rank_table, relation_controls_table, baselines_table,
                 steering_table, pruning_table]
DATA_TABLES = [retained_counts_table, dataset_stats_table]


def paper_tables(config: PaperConfig, run) -> Dict[str, Any]:
    """Write every table that the available results allow."""
    results = Results(config)
    tables = [table(results) for table in RESULT_TABLES]
    tables += [table(config) for table in DATA_TABLES]
    written = []
    for table in tables:
        if table is None:
            continue
        with open(run.path(f"{table['name']}.tex"), "w",
                  encoding="utf-8") as file:
            file.write(table["latex"])
        pd.DataFrame(table["records"]).to_csv(
            run.path(f"{table['name']}.csv"), index=False)
        written.append(table["name"])
    for path in sorted(set(results.missing)):
        log.warning("missing: %s", path)
    summary = {"tables": written, "missing_results": sorted(
        set(results.missing))}
    run.save_json("tables.json", summary)
    return summary
