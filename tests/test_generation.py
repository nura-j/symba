"""Tests of symba.generation."""

import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from symba.core import DOMAINS, MODELS, OPERATION_TO_LABEL, OPERATIONS
from symba.core.files import append_jsonl, read_jsonl, write_jsonl
from symba.generation import (GenerationConfig, build_examples, failed_checks,
                              load_prompt_spec, make_pair)
from symba.generation.client import CallLimitError, Client
from symba.generation.config import CRITERIA
from symba.generation.judge import judge, load_criterion
from symba.generation.text import NoveltyCheck, content_signature, frame
from symba.scripts import build_examples as build_script
from symba.scripts import export_pairs, generate_examples, judge_examples

EXAMPLES = Path(__file__).parents[1] / "data" / "examples.jsonl"

NOUNS = ["beetle", "comet", "lawyer", "violin", "tractor", "nurse", "lemon",
         "castle", "pilot", "glacier", "printer", "walnut", "sailor", "magnet"]


def example(number=0, operation="abstraction", domain="science", **changes):
    noun = NOUNS[number % len(NOUNS)] + "s"
    place = NOUNS[(number // len(NOUNS) + number + 1) % len(NOUNS)]
    row = {
        "id": f"x{number}",
        "premise": f"Yesterday all {noun} near the {place} were inspected.",
        "clean": f"All {noun} near the {place} were inspected.",
        "corrupted": f"All things near the {place} were inspected.",
        "original_span": noun, "modified_span": "things",
        "baseline_label": "entailment",
        "modified_label": OPERATION_TO_LABEL[operation].lower(),
        "operation": operation, "domain": domain}
    return {**row, **changes}


class FakeAPI:
    """Writes new examples on request and judges them with ``rule``."""

    def __init__(self, rule=lambda item, criterion: "pass", errors=()):
        self.responses = self
        self.rule = rule
        self.errors = list(errors)
        self.requests = []
        self.written = Counter()

    def create(self, **request):
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        user = request["input"][1]["content"]
        if request["text"]["format"]["name"] == "symba_judge_criterion_batch":
            start = user.index('{"criterion_id"')
            content = self.judge(json.loads(user[start:]))
        else:
            content = self.write(user, request)
        return SimpleNamespace(output_text=json.dumps(content),
                               model=request["model"], created_at=0)

    def write(self, user, request):
        fields = dict(line.split(": ", 1) for line in user.splitlines()
                      if line.startswith(("Operation: ", "Domain: ")))
        schema = request["text"]["format"]["schema"]
        items = []
        for _ in range(schema["properties"]["items"]["maxItems"]):
            items.append(example(self.written["all"], fields["Operation"],
                                 fields["Domain"]))
            self.written["all"] += 1
        return {"items": items}

    def judge(self, question):
        criterion = question["criterion_id"]
        return {"verdicts": [
            {"item_id": item["id"], "operation": item["operation"],
             "criterion_id": criterion, "confidence": 5, "rationale": "r",
             "verdict": self.rule(item, criterion)}
            for item in question["items"]]}


def judge_config(tmp_path, **settings):
    return GenerationConfig.judged(**{
        "output_dir": str(tmp_path), "domains": ["science", "law"],
        "accepted_targets": [4, 2],
        "batch_size": 3, "max_same_frame": 99, "near_duplicate": 1.0,
        **settings})


# settings

def test_presets():
    main, judged = GenerationConfig.main(), GenerationConfig.judged()
    assert len(main.cells) == 30 and main.candidates_per_cell == 400
    assert "abstraction" not in main.operations and not main.judge_model
    assert sum(judged.targets.values()) == 1684
    assert judged.targets["abstraction", "everyday"] == 217
    others = GenerationConfig.judged(operations=["negation", "antonymy"],
                                     accepted_targets=[200])
    assert set(others.targets.values()) == {200}
    assert list(others.targets) == others.cells and len(others.cells) == 12


def test_criteria():
    judged = GenerationConfig.judged()
    assert len(judged.criteria("abstraction")) == 10
    assert judged.criteria("antonymy") == [
        "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C11", "C14",
        "C15"]
    chosen = GenerationConfig.judged(
        operations=["abstraction", "antonymy"],
        judge_criteria=["C13", "C16", "C1"])
    assert chosen.criteria("abstraction") == ["C1", "C13", "C16"]
    assert chosen.criteria("antonymy") == ["C1", "C13"]
    for operation in OPERATIONS:
        for criterion in CRITERIA:
            if criterion != "C16" or operation == "abstraction":
                assert load_criterion(operation, criterion).startswith(
                    f"Criterion {criterion}:")
    assert (load_criterion("abstraction", "C9")
            != load_criterion("negation", "C9"))


@pytest.mark.parametrize("settings", [
    {"operations": ["unknown"]}, {"domains": ["unknown"]},
    {"judge_model": "gpt-5.6-terra"}, {"accepted_targets": [1, 2]},
    {"accepted_targets": []}, {"batch_size": 0},
    {"judge_criteria": ["C99"]}, {"judge_criteria": ["C11"]}])
def test_wrong_settings_are_refused(settings):
    with pytest.raises(ValueError):
        GenerationConfig.judged(**settings)


# files and texts

def test_rows_with_line_separators_are_read_whole(tmp_path):
    rows = [{"a": "one two"}, {"a": "é"}]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    append_jsonl(tmp_path / "rows.jsonl", [{"a": 1}])
    assert read_jsonl(tmp_path / "rows.jsonl") == rows + [{"a": 1}]
    assert read_jsonl(tmp_path / "missing.jsonl") == []


def test_patterns():
    assert frame("The cat sat on a mat.") == (
        "the <content> <content> on a <content>")
    assert content_signature("cat dog dog bird the 12", 2) == ("dog", "bird")


def test_novelty():
    check = NoveltyCheck(0.85, max_same_frame=2, max_same_content=5)
    check.add(example(0))
    assert check.problem(example(0)) == "duplicate_exact_text"
    near = example(1, premise=example(0)["premise"].replace("were", "wera"))
    assert check.problem(near) == "duplicate_near_text"
    assert check.problem(example(5)) is None
    check.add(example(5))
    assert check.problem(example(9)) == "diversity_premise_frame_cap"
    assert check.problem(example(9, domain="law")) is None


# filter

@pytest.mark.parametrize("changes, code", [
    ({"domain": "unknown"}, "schema_invalid_domain"),
    ({"premise": None}, "schema_non_string_fields"),
    ({"modified_label": "contradiction"}, "label_invalid_modified"),
    ({"premise": "All end."}, "length_premise_out_of_bounds"),
    ({"premise": example()["clean"]}, "duplicated_field_text"),
    ({"original_span": "absent"}, "span_original_missing"),
    ({"corrupted": "All things near a comet were inspected."},
     "span_reconstruction_failed"),
    ({"modified_span": "no things",
      "corrupted": "All no things near the comet were inspected."},
     "negation_introduced_by_non_negation_operation"),
    ({"premise": "Yesterday a guard inspected beetles near the comet."},
     "abstraction_premise_missing_specific_quantified_class"),
    ({"premise": example()["premise"][:-1]},
     "grammar_missing_final_punctuation"),
    ({"premise": "Yesterday all all beetles were inspected."},
     "grammar_repeated_adjacent_token"),
    ({"premise": "Yesterday all beetles near an comet were inspected."},
     "grammar_article_agreement"),
])
def test_filter(changes, code):
    config = GenerationConfig()
    assert failed_checks(example(), config) == []
    assert code in failed_checks(example(**changes), config)


# requests

def test_client_repeats_and_stores(tmp_path):
    config = judge_config(tmp_path, api_retries=2)
    api = FakeAPI(errors=[ValueError("cut off")])
    client = Client(config, api, first_wait=0)
    request = {"model": "m", "input": [{}, {"content": "Operation: negation\n"
                                                       "Domain: law"}],
               "text": {"format": {"name": "n", "schema": {
                   "properties": {"items": {"maxItems": 1}}}}}}
    first = client.ask(request, "one")
    assert len(api.requests) == 2
    assert client.ask(request, "one") == first and len(api.requests) == 2
    assert client.ask(request, "two") != first
    api.errors = [ValueError("cut off")] * 3
    with pytest.raises(ValueError):
        client.ask(request)
    client.max_calls = client.calls
    with pytest.raises(CallLimitError):
        client.ask(request)


# judge

def test_judge_asks_again_after_a_malformed_reply(tmp_path):
    config = judge_config(tmp_path)
    path = tmp_path / "verdicts.jsonl"
    first = iter(["bad", "bad"])
    api = FakeAPI(rule=lambda item, criterion: next(
        first, "fail" if (item["id"], criterion) == ("x1", "C16") else "pass"))
    rows = [example(0), example(1)]
    accepted, rejected = judge(config, Client(config, api), rows, path)
    assert len(api.requests) == 11  # ten criteria, the first one twice
    assert [row["id"] for row in accepted] == ["x0"]
    assert rejected == [{"id": "x1", "operation": "abstraction",
                         "failed": ["C16"]}]
    # Known verdicts are reused, and a changed text is judged again.
    api.rule = lambda item, criterion: "pass"
    assert judge(config, Client(config, api), rows, path)[1] == rejected
    assert len(api.requests) == 11
    rows[1] = example(1, premise="A new premise about all comets.")
    assert judge(config, Client(config, api), rows, path)[1] == []
    assert len(api.requests) == 21


def test_judge_refuses_texts_it_wrote(tmp_path):
    config = judge_config(tmp_path)
    rows = [example(generator_model=config.judge_model)]
    with pytest.raises(ValueError):
        judge(config, Client(config, FakeAPI()), rows, tmp_path / "verdicts")


def test_judge_script_with_chosen_criteria(tmp_path, capsys):
    rows = [example(number, operation)
            for number, operation in enumerate(OPERATIONS)]
    write_jsonl(tmp_path / "examples.jsonl", rows)
    asked = []
    api = FakeAPI(rule=lambda item, criterion: asked.append(
        (item["operation"], criterion)) or (
            "fail" if item["operation"] == "negation" else "pass"))
    command = ["--examples", str(tmp_path / "examples.jsonl"),
               "--output-dir", str(tmp_path)]

    def accepted():
        return {row["operation"]
                for row in read_jsonl(tmp_path / "accepted.jsonl")}

    judge_examples.main(command + ["--criteria", "C1", "C10"], api)
    assert sorted(asked) == sorted(
        [(operation, "C1") for operation in OPERATIONS]
        + [(operation, "C10") for operation in
           ("abstraction", "specification", "co_hyponyms")])
    assert accepted() == set(OPERATIONS) - {"negation"}
    # Only the new criterion is asked for, and the other operations stay.
    asked.clear()
    judge_examples.main(command + ["--criteria", "C1", "C3", "--operations",
                                   "negation", "antonymy"], api)
    assert asked == [("negation", "C3"), ("antonymy", "C3")]
    assert accepted() == set(OPERATIONS) - {"negation"}
    # Without a choice, every operation gets its default criteria.
    judge_examples.main(command, api)
    config = GenerationConfig.judged()
    assert set(asked) <= {(operation, criterion) for operation in OPERATIONS
                          for criterion in config.criteria(operation)}
    assert "1 of     1 accepted on" in capsys.readouterr().out


# whole runs

def test_main_preset_and_restart(tmp_path, capsys):
    options = ["--operations", "specification", "--domains", "law", "everyday",
               "--candidates-per-cell", "5", "--batch-size", "2",
               "--max-same-frame", "99", "--near-duplicate", "1.0",
               "--output-dir", str(tmp_path)]
    api = FakeAPI()
    with pytest.raises(CallLimitError):
        generate_examples.main(options + ["--max-api-calls", "4"], api)
    assert generate_examples.main(options, api) == 0
    assert len(api.requests) == 6
    assert "10 examples" in capsys.readouterr().out
    rows = read_jsonl(tmp_path / "main" / "accepted.jsonl")
    assert rows[0]["id"] == "specification_law_0001"
    assert rows[0]["generator_model"] == "gpt-5.6-terra"


@pytest.mark.parametrize("operations", [
    ["abstraction"], ["specification", "co_hyponyms"],
    ["abstraction", "specification"]])
def test_judged_rounds(tmp_path, operations):
    config = judge_config(tmp_path, operations=operations)
    api = FakeAPI(rule=lambda item, criterion: (
        "fail" if criterion == "C8" and item["id"].endswith("2") else "pass"))
    accepted = generate_examples.generate_examples(config, Client(config, api))
    counts = Counter((row["operation"], row["domain"]) for row in accepted)
    for operation in operations:
        assert counts[operation, "science"] >= 4
        assert counts[operation, "law"] >= 2
    assert not any(row["id"].endswith("2") for row in accepted)
    sent = len(api.requests)
    assert generate_examples.generate_examples(
        config, Client(config, api)) == accepted
    assert len(api.requests) == sent


def test_build_and_export(tmp_path, capsys):
    made = {"generator_model": "g", "created": ""}
    main = [example(0, "negation", id="negation_law_0001", **made)]
    judged = [example(number, judge_model="j", **made) for number in (1, 2)]
    for name, rows in (("main", main), ("judged", judged)):
        write_jsonl(tmp_path / name, rows)
    command = ["--main", str(tmp_path / "main"), "--judged",
               str(tmp_path / "judged"), "--output",
               str(tmp_path / "examples.jsonl")]
    assert build_script.main(command) == 0
    with pytest.raises(SystemExit):
        build_script.main(command)
    rows = read_jsonl(tmp_path / "examples.jsonl")
    assert [row["id"] for row in rows] == [
        "abstraction_repair_science_0001", "abstraction_repair_science_0002",
        "negation_law_0001"]
    assert {row["source_id"] for row in rows[:2]} == {"x1", "x2"}
    with pytest.raises(ValueError):
        build_examples(main, [{**judged[0], "judge_model": ""}], 0)
    replaced = build_examples(main, [{**main[0], "judge_model": "j"}], 0)
    assert [row["id"] for row in replaced] == ["negation_repair_science_0001"]

    export_pairs.main(["--examples", str(tmp_path / "examples.jsonl"),
                       "--data-dir", str(tmp_path), "--models", "phi_3",
                       "--operations", "abstraction"])
    path = tmp_path / "phi_3" / "abstraction" / "pairs.csv"
    with open(path, encoding="utf-8", newline="") as file:
        pairs = list(csv.DictReader(file))
    assert len(pairs) == 2
    assert pairs[0]["modified_label"] == "NEUTRAL"
    assert pairs[0]["base_id"] == "abstraction_repair_science_0001_clean"


# the examples in the repository

def test_prompts_of_every_model():
    for model in MODELS:
        for operation in OPERATIONS:
            spec = load_prompt_spec(model, operation)
            assert len(set(spec["label_token_ids"].values())) == 3
            pair = make_pair(example(0, operation), spec)
            assert example()["premise"] in pair["clean"]
            assert pair["correct_idx"] != pair["incorrect_idx"]


def test_shipped_examples():
    rows = read_jsonl(EXAMPLES)
    assert Counter(row["operation"] for row in rows) == {
        "negation": 2159, "antonymy": 1940, "quantification": 746,
        "abstraction": 1264, "specification": 1838, "co_hyponyms": 1867}
    assert {row["domain"] for row in rows} == set(DOMAINS)
    assert len({row["id"] for row in rows}) == len(rows)
    config = GenerationConfig()
    assert not any(failed_checks(row, config) for row in rows)
    assert all(bool(row["judge_model"]) == (row["operation"] == "abstraction")
               for row in rows)
