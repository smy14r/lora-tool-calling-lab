from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .evaluation import evaluate_case, load_cases, load_predictions, summarize
from .inference import SamplingConfig, run_inference, select_demonstrations
from .pilot import verify_pilot, write_pilot


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and evaluate local tool-calling cases.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-pilot", help="Generate grouped synthetic pilot data.")
    prepare.add_argument("--output", type=Path, required=True, help="A new data directory.")
    holdout = commands.add_parser(
        "prepare-holdout", help="Create prospective synthetic cases with prior-data overlap checks."
    )
    holdout.add_argument("--prior-data", type=Path, required=True)
    holdout.add_argument("--output", type=Path, required=True, help="A new data directory.")
    external = commands.add_parser(
        "prepare-external", help="Audit the pinned Glaive source for reviewed compatible cases."
    )
    external.add_argument("--source", type=Path, required=True)
    external.add_argument("--prior-data", type=Path, required=True)
    external.add_argument("--output", type=Path, required=True)
    retail = commands.add_parser(
        "prepare-uci", help="Prepare real-transaction-backed totals and missing-price diagnostics."
    )
    retail.add_argument("--source", type=Path, required=True)
    retail.add_argument("--prior-data", type=Path, required=True)
    retail.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser(
        "verify-pilot", help="Verify pilot splits, references, and manifest."
    )
    audit.add_argument("--data", type=Path, required=True)
    verify = commands.add_parser(
        "verify-data", help="Check schemas and reference execution results."
    )
    verify.add_argument("--cases", type=Path, required=True)
    infer = commands.add_parser(
        "infer", help="Generate raw predictions with the pinned base model."
    )
    infer.add_argument("--cases", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True, help="A new run directory.")
    infer.add_argument(
        "--demonstrations", type=Path, help="Training cases for five fixed examples."
    )
    infer.add_argument("--limit", type=int, help="Number of cases, balanced by reference label.")
    infer.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    infer.add_argument("--max-new-tokens", type=int, default=256)
    infer.add_argument("--context-limit", type=int, default=8192)
    infer.add_argument("--seed", type=int, default=0)
    infer.add_argument("--adapter", type=Path, help="A compatible saved LoRA adapter.")
    infer.add_argument("--sample", action="store_true", help="Opt into stochastic decoding.")
    infer.add_argument("--temperature", type=float, help="Sampling temperature; default 0.7.")
    infer.add_argument("--top-p", type=float, help="Sampling nucleus probability; default 0.9.")
    infer.add_argument(
        "--final-evaluation",
        action="store_true",
        help="Explicitly permit test/held-out inference after prompt settings are frozen.",
    )
    evaluate = commands.add_parser(
        "evaluate", help="Evaluate provided raw predictions, not a model."
    )
    evaluate.add_argument("--cases", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True, help="A new output directory.")
    consistency = commands.add_parser(
        "evaluate-consistency", help="Evaluate ten compatible saved sampled runs, not a model."
    )
    consistency.add_argument("--cases", type=Path, required=True)
    consistency.add_argument("--runs", type=Path, nargs="+", required=True)
    consistency.add_argument("--output", type=Path, required=True, help="A new output directory.")
    uncertainty = commands.add_parser(
        "evaluate-uncertainty", help="Estimate exploratory family uncertainty from saved outcomes."
    )
    uncertainty.add_argument("--cases", type=Path, required=True)
    sources = uncertainty.add_mutually_exclusive_group(required=True)
    sources.add_argument("--predictions", type=Path, help="Provided raw predictions.")
    sources.add_argument("--runs", type=Path, nargs="+", help="Ten compatible sampled runs.")
    uncertainty.add_argument("--output", type=Path, required=True, help="A new output directory.")
    train = commands.add_parser("train-lora", help="Train LoRA on grouped train/validation data.")
    train.add_argument(
        "--data", type=Path, required=True, help="Directory with train/validation JSONL."
    )
    train.add_argument("--output", type=Path, required=True, help="A new training directory.")
    train.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--rank", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--gradient-accumulation", type=int, default=8)
    train.add_argument("--max-sequence-length", type=int, default=2048)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument(
        "--train-limit", type=int, help="Training-only subset for a gradient smoke check."
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-pilot":
            write_pilot(args.output)
            print(f"Prepared 200 pilot examples plus 12 held-out cases in {args.output}.")
            return 0
        if args.command == "prepare-holdout":
            from .holdout import write_holdout

            write_holdout(args.prior_data, args.output)
            print(f"Prepared and verified 256 prospective holdout cases in {args.output}.")
            return 0
        if args.command == "verify-pilot":
            splits = verify_pilot(args.data)
            print(f"Verified {sum(map(len, splits.values()))} cases, grouped splits, and manifest.")
            return 0
        if args.command == "prepare-external":
            from .external import write_external

            write_external(args.source, args.prior_data, args.output)
            print(f"Verified compatible external cases and provenance in {args.output}.")
            return 0
        if args.command == "prepare-uci":
            from .real_data import write_uci

            write_uci(args.source, args.prior_data, args.output)
            print(f"Verified 200 UCI-backed requests and source provenance in {args.output}.")
            return 0
        if args.command == "train-lora":
            from .training import TrainingConfig, run_training

            run_training(
                args.data,
                args.output,
                device=args.device,
                train_limit=args.train_limit,
                config=TrainingConfig(
                    epochs=args.epochs,
                    rank=args.rank,
                    learning_rate=args.learning_rate,
                    gradient_accumulation=args.gradient_accumulation,
                    max_sequence_length=args.max_sequence_length,
                    seed=args.seed,
                ),
            )
            print(f"LoRA training and saved-adapter validation completed in {args.output}.")
            return 0
        cases = load_cases(args.cases)
        if args.command == "verify-data":
            print(f"Verified {len(cases)} reference cases against local tools.")
            return 0
        if args.command == "evaluate-uncertainty":
            from .uncertainty import evaluate_uncertainty

            evaluate_uncertainty(
                cases, args.output, predictions=args.predictions, runs=args.runs or ()
            )
            print(f"Analyzed saved outcomes; no model inference performed. Results: {args.output}")
            return 0
        if args.command == "evaluate-consistency":
            from .consistency import evaluate_consistency

            evaluate_consistency(cases, args.runs, args.output)
            print(
                f"Evaluated ten saved sampled runs; no inference performed. Results: {args.output}"
            )
            return 0
        if args.command == "infer":
            if not args.sample and (args.temperature is not None or args.top_p is not None):
                raise ValueError("--temperature and --top-p require --sample")
            sampling = (
                SamplingConfig(
                    args.temperature if args.temperature is not None else 0.7,
                    args.top_p if args.top_p is not None else 0.9,
                )
                if args.sample
                else None
            )
            if (
                any(case.split in ("test", "held_out") for case in cases)
                and not args.final_evaluation
            ):
                raise ValueError(
                    "test/held-out inference requires --final-evaluation; do not tune on it"
                )
            demonstrations = (
                select_demonstrations(load_cases(args.demonstrations))
                if args.demonstrations
                else []
            )
            run_inference(
                cases,
                args.output,
                demonstrations=demonstrations,
                limit=args.limit,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                context_limit=args.context_limit,
                seed=args.seed,
                adapter=args.adapter,
                sampling=sampling,
            )
            print(f"Model predictions and run metadata saved to {args.output}.")
            return 0
        predictions = load_predictions(args.predictions, cases)
        records = [evaluate_case(case, predictions[case.id]) for case in cases]
        metrics = summarize(records)
        output: Path = args.output
        output.mkdir(parents=True, exist_ok=False)
        with (output / "results.jsonl").open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        with (output / "metrics.json").open("x", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(
            f"Evaluated {len(records)} provided predictions; no model inference performed. "
            f"Results saved to {output}."
        )
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
