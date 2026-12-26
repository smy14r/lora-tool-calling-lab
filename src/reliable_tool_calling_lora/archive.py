from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .evaluation import (
    EvaluationCase,
    Metric,
    case_to_record,
    evaluate_case,
    load_cases,
    load_predictions,
    summarize,
)
from .inference import (
    MODEL_ID,
    MODEL_REVISION,
    build_messages,
    check_token_budget,
    select_cases,
    select_demonstrations,
    validate_adapter,
)
from .tools import JsonObject, require_object, require_string

RETAIL_STUDIES = ("uci-retail-v1", "targeted-retail-v1", "balanced-retail-v1")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    target = (root / path).resolve()
    if path.is_absolute() or ".." in path.parts or not target.is_relative_to(root.resolve()):
        raise ValueError(f"archive path must stay inside root: {relative}")
    return target


def read_object(path: Path) -> JsonObject:
    return require_object(json.loads(path.read_text(encoding="utf-8")))


def read_objects(path: Path) -> list[JsonObject]:
    # Prompt diagnostics can exceed the evaluator's single-output JSON size limit.
    return [
        require_object(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def positive_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("expected a positive integer in archive metadata")
    return value


def verify_run(
    root: Path,
    entry: JsonObject,
    demonstrations: Sequence[EvaluationCase],
    chat_template: str,
) -> tuple[list[JsonObject], int]:
    path = archive_path(root, require_string(entry["path"]))
    cases = load_cases(path / "cases.jsonl")
    predictions = load_predictions(path / "predictions.jsonl", cases)
    records = [evaluate_case(case, predictions[case.id]) for case in cases]
    if records != read_objects(path / "results.jsonl"):
        raise ValueError(f"saved result mismatch: {path}")
    metrics = summarize(records)
    saved_metrics = read_object(path / "metrics.json")
    if saved_metrics != entry["metrics"]:
        raise ValueError(f"saved metric mismatch: {path}")
    metric_body = (
        require_object(saved_metrics["metrics"])
        if saved_metrics.keys() == {"metrics"}
        else saved_metrics
    )
    if metrics != metric_body:
        raise ValueError(f"saved metric mismatch: {path}")
    metadata = read_object(path / "run.json")
    if (
        metadata["status"] != "completed"
        or metadata["model_id"] != MODEL_ID
        or metadata["model_revision"] != MODEL_REVISION
        or metadata["chat_template"] != chat_template
        or metadata["completed_predictions"] != len(cases)
        or entry["predictions"] != len(cases)
        or metadata["cases_sha256"] != sha256(path / "cases.jsonl")
        or metadata["selected_case_ids"] != [case.id for case in cases]
        or metadata["do_sample"] is not False
        or metadata["num_beams"] != 1
    ):
        raise ValueError(f"incomplete or incompatible run metadata: {path}")
    adapter = entry["adapter"]
    if adapter is not None:
        adapter_path = archive_path(root, require_string(adapter))
        if metadata["mode"] != "lora" or metadata["adapter_weights_sha256"] != sha256(
            adapter_path / "adapter_model.safetensors"
        ):
            raise ValueError(f"adapter binding mismatch: {path}")
    elif metadata["mode"] not in ("zero-shot", "few-shot"):
        raise ValueError(f"unexpected baseline mode: {path}")
    demos = demonstrations if metadata["mode"] == "few-shot" else ()
    if metadata["demonstration_ids"] != [case.id for case in demos]:
        raise ValueError(f"demonstration selection mismatch: {path}")
    details = read_objects(path / "generations.jsonl")
    if len(details) != len(cases):
        raise ValueError(f"generation count mismatch: {path}")
    capped = 0
    output_budget = positive_int(metadata["max_new_tokens"])
    context_budget = positive_int(metadata["context_limit"])
    for case, detail in zip(cases, details, strict=True):
        expected_messages = [
            {"role": message["role"], "content": message["content"]}
            for message in build_messages(case, demos)
        ]
        tokens = detail["generated_token_ids"]
        if (
            detail["id"] != case.id
            or detail["messages"] != expected_messages
            or not isinstance(tokens, list)
            or any(isinstance(token, bool) or not isinstance(token, int) for token in tokens)
            or detail["output_tokens"] != len(tokens)
            or len(tokens) > output_budget
            or not isinstance(detail["stopped_on_eos"], bool)
        ):
            raise ValueError(f"generation diagnostics mismatch: {path}/{case.id}")
        check_token_budget(positive_int(detail["prompt_tokens"]), output_budget, context_budget)
        limit_reached = len(tokens) == output_budget and not detail["stopped_on_eos"]
        if detail["output_limit_reached"] is not limit_reached:
            raise ValueError(f"generation cap flag mismatch: {path}/{case.id}")
        capped += limit_reached
    return records, capped


def csv_metrics(
    root: Path, entry: JsonObject, records: list[JsonObject]
) -> dict[str, dict[str, Metric]]:
    if entry["phase"] == "test":
        return {require_string(entry["group"]): summarize(records)}
    if entry["study"] != "balanced-retail-v1":
        return {}
    retail = load_cases(root / "data/balanced-retail-v1/validation_retail.jsonl")
    groups = ("complete_totals", "missing_prices", "missing_quantities")
    ids = {group: {case.id for case in retail if case.id.endswith(group)} for group in groups}
    retail_ids = {case.id for case in retail}
    result = {
        group: summarize([row for row in records if row["id"] in identifiers])
        for group, identifiers in ids.items()
    }
    result["replay"] = summarize([row for row in records if row["id"] not in retail_ids])
    result["overall"] = summarize(records)
    return result


@dataclass(frozen=True)
class ArchiveSummary:
    files_verified: int
    runs_verified: int
    predictions_reexecuted: int
    capped_outputs_retained: int
    csv_cells_verified: int
    predictions_by_study: dict[str, int]


def verify_archive(root: Path) -> ArchiveSummary:
    index = read_object(root / "evidence/index.json")
    if index["model_id"] != MODEL_ID or index["model_revision"] != MODEL_REVISION:
        raise ValueError("archive base model mismatch")
    hashes = require_object(index["files_sha256"])
    for relative, expected in hashes.items():
        if sha256(archive_path(root, relative)) != expected:
            raise ValueError(f"archive checksum mismatch: {relative}")
    adapters = require_object(index["adapters"])
    chat_template = require_string(
        read_object(root / "adapters/original/seed-0/training_metadata.json")["chat_template"]
    )
    for value in adapters.values():
        adapter = require_object(value)
        adapter_path = archive_path(root, require_string(adapter["path"]))
        metadata = validate_adapter(adapter_path, chat_template)
        if sha256(adapter_path / "adapter_model.safetensors") != adapter["weights_sha256"]:
            raise ValueError(f"adapter weights mismatch: {adapter_path}")
        for name, hash_key, count_key in (
            ("train", "training_sha256", "training_cases"),
            ("validation", "validation_sha256", "validation_cases"),
        ):
            if sha256(adapter_path / f"{name}.jsonl") != metadata[hash_key]:
                raise ValueError(f"adapter training selection mismatch: {adapter_path}/{name}")
            if len(load_cases(adapter_path / f"{name}.jsonl")) != metadata[count_key]:
                raise ValueError(f"adapter case count mismatch: {adapter_path}/{name}")
    entries = index["runs"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("archive needs a nonempty run list")
    demos = select_demonstrations(load_cases(root / "data/pilot/train.jsonl"))
    predictions = capped = 0
    by_study: dict[str, int] = {}
    cells: dict[tuple[str, str, str, str, str], Metric] = {}
    paths: set[str] = set()
    for value in entries:
        entry = require_object(value)
        run_relative = require_string(entry["path"])
        if run_relative in paths:
            raise ValueError(f"duplicate archived run: {run_relative}")
        paths.add(run_relative)
        for name in (
            "cases.jsonl",
            "predictions.jsonl",
            "results.jsonl",
            "metrics.json",
            "generations.jsonl",
            "run.json",
        ):
            if f"{run_relative}/{name}" not in hashes:
                raise ValueError(f"run file missing from checksum index: {run_relative}/{name}")
        records, run_caps = verify_run(root, entry, demos, chat_template)
        study = require_string(entry["study"])
        phase = require_string(entry["phase"])
        group_name = require_string(entry["group"])
        if study not in RETAIL_STUDIES or phase not in ("test", "validation"):
            raise ValueError(f"unknown study or phase: {study}/{phase}")
        data_relative = f"data/{study}"
        if study == "uci-retail-v1":
            data_relative += "/selected"
        source_file = group_name if phase == "test" else "validation"
        selected = select_cases(
            load_cases(archive_path(root, f"{data_relative}/{source_file}.jsonl")),
            None,
            demos if entry["setting"] == "few-shot" else (),
        )
        if read_objects(archive_path(root, f"{run_relative}/cases.jsonl")) != [
            case_to_record(case) for case in selected
        ]:
            raise ValueError(f"run cases do not match the published split: {run_relative}")
        predictions += len(records)
        capped += run_caps
        by_study[study] = by_study.get(study, 0) + len(records)
        for group, metrics in csv_metrics(root, entry, records).items():
            for field, metric in metrics.items():
                cell_key = (
                    study,
                    require_string(entry["phase"]),
                    require_string(entry["setting"]),
                    group,
                    field,
                )
                if cell_key in cells:
                    raise ValueError(f"duplicate metric cell: {cell_key}")
                cells[cell_key] = metric
    if predictions != index["archived_predictions"]:
        raise ValueError("archive prediction total mismatch")
    checked_cells: set[tuple[str, str, str, str, str]] = set()
    for study in RETAIL_STUDIES:
        with (root / "evidence" / study / "historical/metrics.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            for row in csv.DictReader(stream):
                cell_key = (
                    study,
                    row.get("phase", "test"),
                    row["setting"],
                    row["group"],
                    row["metric"],
                )
                if cell_key not in cells or cell_key in checked_cells:
                    raise ValueError(f"unknown or duplicate CSV cell: {cell_key}")
                metric = cells[cell_key]
                rate = float(row["rate"]) if row["rate"] else None
                if (
                    int(row["numerator"]) != metric["numerator"]
                    or int(row["denominator"]) != metric["denominator"]
                    or rate != metric["rate"]
                ):
                    raise ValueError(f"CSV metric mismatch: {cell_key}")
                checked_cells.add(cell_key)
    if checked_cells != cells.keys():
        raise ValueError("missing CSV metric cells")
    return ArchiveSummary(len(hashes), len(entries), predictions, capped, len(cells), by_study)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reexecute archived predictions; no model inference."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(asdict(verify_archive(args.root)), indent=2))
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Archive verification failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
