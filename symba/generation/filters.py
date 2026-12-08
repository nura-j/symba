"""Rule-based checks of a generated example.

Every check returns the code of the problem it found, or None.
"""

import re
from typing import Any, Dict, List, Optional

from symba.core.constants import DOMAINS, OPERATION_TO_LABEL
from symba.generation.config import GenerationConfig
from symba.generation.text import normalise, tokens, words

EXAMPLE_FIELDS = ["id", "premise", "clean", "corrupted", "baseline_label",
                  "modified_label", "operation", "original_span",
                  "modified_span", "domain"]

LETTERS = re.compile(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b")
ARTICLE = re.compile(r"\b(a|an)\s+([A-Za-z][A-Za-z'-]*)", re.IGNORECASE)
STARTS_WITH_AN = ("honest", "honour", "hour", "heir")
STARTS_WITH_A = ("euro", "one", "uni", "use", "user", "usual")
LETTERS_WITH_AN = set("AEFHILMNORSX")

# A universal or negative quantifier followed by at most four words.
QUANTIFIER_BEFORE = re.compile(
    r"(?:\b(?:every|each|no)\s+"
    r"|\ball(?:\s+of)?(?:\s+the)?\s+"
    r"|\bnone\s+of(?:\s+the)?\s+)"
    r"(?:[A-Za-z][A-Za-z'-]*\s+){0,4}$",
    re.IGNORECASE)


def check_schema(row: Dict[str, Any]) -> Optional[str]:
    """Fields, names and labels."""
    if any(field not in row for field in EXAMPLE_FIELDS):
        return "schema_missing_fields"
    if any(not isinstance(row[field], str) for field in EXAMPLE_FIELDS):
        return "schema_non_string_fields"
    if row["operation"] not in OPERATION_TO_LABEL:
        return "schema_invalid_operation"
    if row["domain"] not in DOMAINS:
        return "schema_invalid_domain"
    if row["baseline_label"] != "entailment":
        return "label_invalid_baseline"
    if row["modified_label"] != OPERATION_TO_LABEL[row["operation"]].lower():
        return "label_invalid_modified"
    return None


def check_length(row: Dict[str, str],
                 config: GenerationConfig) -> Optional[str]:
    """Text lengths, and three different sentences."""
    if not (config.min_premise_chars <= len(row["premise"])
            <= config.max_premise_chars):
        return "length_premise_out_of_bounds"
    for field in ("clean", "corrupted"):
        if not (config.min_hypothesis_chars <= len(row[field])
                <= config.max_hypothesis_chars):
            return f"length_{field}_out_of_bounds"
    if len({row["premise"], row["clean"], row["corrupted"]}) < 3:
        return "duplicated_field_text"
    return None


def check_span(row: Dict[str, str]) -> Optional[str]:
    """One replacement of the span turns clean into corrupted."""
    clean, original = row["clean"], row["original_span"]
    if original not in clean:
        return "span_original_missing"
    if row["modified_span"] not in row["corrupted"]:
        return "span_modified_missing"
    if clean.count(original) != 1:
        return "span_original_not_unique"
    if normalise(_edited(row)) != row["corrupted"]:
        return "span_reconstruction_failed"
    return None


def check_tokens(row: Dict[str, str]) -> Optional[str]:
    """The replacement explains every changed token."""
    if tokens(_edited(row)) != tokens(row["corrupted"]):
        return "token_drift_outside_span"
    if tokens(row["clean"]) == tokens(row["corrupted"]):
        return "token_no_effective_edit"
    return None


def check_negation(row: Dict[str, str],
                   config: GenerationConfig) -> Optional[str]:
    """The edit adds a negation word for negation and for nothing else."""
    markers = {marker.lower() for marker in config.negation_markers}
    before = not markers.isdisjoint(words(row["original_span"]))
    after = not markers.isdisjoint(words(row["modified_span"]))
    if row["operation"] == "negation":
        if not after:
            return "negation_missing_in_modified_span"
        if before:
            return "negation_present_in_original_span"
    elif after and not before:
        return "negation_introduced_by_non_negation_operation"
    return None


def check_quantifier(row: Dict[str, str]) -> Optional[str]:
    """For abstraction, the edited term is the class that is quantified over.

    Only there does a broader term make the claim stronger than the premise.
    """
    if row["operation"] != "abstraction":
        return None
    if not _is_quantified(row["clean"], row["original_span"]):
        return "abstraction_missing_downward_quantifier_restrictor"
    if not _is_quantified(row["premise"], row["original_span"]):
        return "abstraction_premise_missing_specific_quantified_class"
    return None


def check_grammar(row: Dict[str, str]) -> Optional[str]:
    """Final punctuation, repeated words, and a or an."""
    for field in ("premise", "clean", "corrupted"):
        text = row[field]
        if not text.endswith((".", "?", "!")):
            return "grammar_missing_final_punctuation"
        found = [word.lower() for word in LETTERS.findall(text)]
        if any(left == right for left, right in zip(found, found[1:])):
            return "grammar_repeated_adjacent_token"
        for article, following in ARTICLE.findall(text):
            if (article.lower() == "an") != _takes_an(following):
                return "grammar_article_agreement"
    return None


def failed_checks(row: Dict[str, Any],
                  config: GenerationConfig) -> List[str]:
    """Codes of all checks the example fails; empty when it is kept."""
    problem = check_schema(row)
    if problem:
        return [problem]
    row = {field: normalise(row[field]) for field in EXAMPLE_FIELDS}
    problems = [check_length(row, config), check_span(row), check_tokens(row),
                check_negation(row, config), check_quantifier(row),
                check_grammar(row)]
    return [problem for problem in problems if problem]


def _edited(row: Dict[str, str]) -> str:
    return row["clean"].replace(row["original_span"], row["modified_span"], 1)


def _is_quantified(text: str, span: str) -> bool:
    start = text.find(span)
    if start < 0:
        return False
    clause = max(text.rfind(mark, 0, start) for mark in ".?!;:,") + 1
    return QUANTIFIER_BEFORE.search(text[clause:start]) is not None


def _takes_an(word: str) -> bool:
    lower = word.lower()
    if lower.startswith(STARTS_WITH_AN):
        return True
    if lower.startswith(STARTS_WITH_A):
        return False
    if word.isupper() and word[0] in LETTERS_WITH_AN:
        return True
    return lower[0] in "aeiou"
