"""Settings of the example generation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from symba.core.config import option
from symba.core.constants import DOMAINS, OPERATIONS

PROMPT_DIR = Path(__file__).parent / "prompts"
PRESETS = ("main", "judged")
Cell = Tuple[str, str]  # operation, domain

# Criteria the judge knows; their prompts are in prompts/judge. The versions
# for abstraction are in prompts/judge_abstraction.
CRITERIA = {
    "C1": "grammatical and natural",
    "C2": "plausible in the real world",
    "C3": "premise entails the clean hypothesis",
    "C4": "corrupted hypothesis has the target label",
    "C5": "corrupted hypothesis is not entailed",
    "C6": "exactly one semantic change",
    "C7": "entailment is clear",
    "C8": "target label is clear",
    "C9": "edit is only the stated operation",
    "C10": "taxonomic relation holds",
    "C11": "valid antonym",
    "C12": "valid quantifier change",
    "C13": "label cannot be guessed from the hypothesis",
    "C14": "no specialist knowledge needed",
    "C15": "no ambiguity that changes the label",
    "C16": "abstraction widens a universal or negative claim",
}
# Criteria that are skipped for all other operations.
ONLY_FOR = {
    "C10": ["abstraction", "specification", "co_hyponyms"],
    "C11": ["antonymy"],
    "C12": ["quantification"],
    "C16": ["abstraction"],
}
DEFAULT_CRITERIA = [name for name in CRITERIA if name not in ("C13", "C16")]
ABSTRACTION_CRITERIA = ["C1", "C3", "C4", "C5", "C6", "C8", "C9", "C10", "C15",
                        "C16"]


@dataclass
class GenerationConfig:
    """Models, numbers of examples and filter limits.

    ``main()`` generates a fixed number of candidates and keeps those that pass
    the filter. ``judged()`` adds a judge and repeats generation and judging
    until each operation and domain has the wanted number of examples or the
    rounds are used up. Both work with any of the operations; the defaults are
    the operations each preset was used for.
    """

    PRESETS = PRESETS

    preset: str = option("main", "name of the preset")
    operations: List[str] = option(
        [op for op in OPERATIONS if op != "abstraction"],
        "operations to generate")
    domains: List[str] = option(DOMAINS, "domains to generate")
    output_dir: str = option("data/generation",
                             "folder for candidates, examples and API replies")
    exclude: str = option(
        "", "JSON Lines file with premise and clean of examples that new ones "
            "must differ from")
    seed: int = option(12345, "number written into the generation prompt")

    generator_model: str = option("gpt-5.6-terra", "OpenAI model that writes")
    generator_effort: str = option("none", "reasoning effort of the generator")
    batch_size: int = option(20, "candidates per request")
    extra_requests: int = option(
        5, "requests per operation and domain beyond the smallest number")

    candidates_per_cell: int = option(
        400, "candidates per operation and domain; not used with a judge")

    judge_model: str = option("", "OpenAI model that judges; empty for none")
    judge_criteria: List[str] = option(
        [], "criteria an example must pass, such as C1 C3 C4; empty for the "
            "default criteria of each operation")
    judge_batch_size: int = option(50, "examples per judge request")
    accepted_targets: List[int] = option(
        [], "wanted examples per operation and domain with a judge: one number "
            "for all domains, or one per domain in the order of domains")
    candidates_per_missing: float = option(
        1.5, "candidates generated for each example that is missing")
    rounds: int = option(5, "rounds of generation and judging")

    max_api_calls: int = option(20000, "requests sent before the run stops")
    api_retries: int = option(8, "repeats of a failed request")
    timeout: float = option(120.0, "seconds to wait for one reply")

    min_premise_chars: int = option(10, "shortest premise")
    max_premise_chars: int = option(600, "longest premise")
    min_hypothesis_chars: int = option(5, "shortest hypothesis")
    max_hypothesis_chars: int = option(300, "longest hypothesis")
    negation_markers: List[str] = option(
        ["not", "never", "no", "neither", "nor", "cannot"],
        "words that count as a negation")
    near_duplicate: float = option(
        0.85, "character 3-gram overlap that counts as a duplicate")
    max_same_frame: int = option(
        3, "premises with the same function words per operation and domain")
    max_same_content: int = option(
        5, "examples with the same three content words per operation")

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; "
                             f"choose from {PRESETS}")
        for name, values, known in (
                ("operations", self.operations, OPERATIONS),
                ("domains", self.domains, DOMAINS),
                ("judge_criteria", self.judge_criteria, list(CRITERIA))):
            unknown = [value for value in values if value not in known]
            if unknown:
                raise ValueError(f"unknown {name} {unknown}; "
                                 f"choose from {known}")
        if min(self.batch_size, self.judge_batch_size) < 1:
            raise ValueError("batch sizes must be at least 1")
        if not self.judge_model:
            return
        if self.judge_model == self.generator_model:
            raise ValueError("the judge and the generator must be different "
                             "models")
        for operation in self.operations:
            if not self.criteria(operation):
                raise ValueError(f"none of the criteria {self.judge_criteria} "
                                 f"applies to {operation}")
        if len(self.accepted_targets) not in (1, len(self.domains)):
            raise ValueError("accepted_targets needs one number, or one per "
                             "domain")

    @classmethod
    def main(cls, **settings) -> "GenerationConfig":
        """Filter only; by default every operation except abstraction."""
        return cls(**{"preset": "main", **settings})

    @classmethod
    def judged(cls, **settings) -> "GenerationConfig":
        """Filter and judge, for any operation; by default abstraction."""
        return cls(**{
            "preset": "judged",
            "operations": ["abstraction"],
            "extra_requests": 10,
            "judge_model": "gpt-5.6-luna",
            "accepted_targets": [332, 294, 265, 274, 302, 217],
            "max_api_calls": 2000,
            **settings})

    def criteria(self, operation: str) -> List[str]:
        """Criteria an example of this operation has to pass."""
        chosen = self.judge_criteria or (
            ABSTRACTION_CRITERIA if operation == "abstraction"
            else DEFAULT_CRITERIA)
        return [name for name in CRITERIA if name in chosen
                and operation in ONLY_FOR.get(name, OPERATIONS)]

    @property
    def folder(self) -> Path:
        """Output folder of the preset."""
        return Path(self.output_dir) / self.preset

    @property
    def cells(self) -> List[Cell]:
        """Every pair of operation and domain, in generation order."""
        return [(operation, domain) for operation in self.operations
                for domain in self.domains]

    @property
    def targets(self) -> Dict[Cell, int]:
        """Wanted number of accepted examples per cell, with a judge."""
        numbers = self.accepted_targets
        if len(numbers) == 1:
            numbers = numbers * len(self.domains)
        return dict(zip(self.cells, numbers * len(self.operations)))
