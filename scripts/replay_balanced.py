import argparse
import json
import sys
from pathlib import Path

from reliable_tool_calling_lora.archive import verify_archive
from reliable_tool_calling_lora.evaluation import (
    evaluate_case,
    load_cases,
    load_predictions,
    summarize,
)
from reliable_tool_calling_lora.inference import run_inference, select_demonstrations


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay an observed benchmark, not a new holdout.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        parser.error("Run from the clone root so the pinned model cache resolves correctly.")
    if args.output.exists():
        parser.error("Choose a new output directory; existing runs are never overwritten.")
    try:
        verify_archive(root)
        demos = select_demonstrations(load_cases(root / "data/pilot/train.jsonl"))
        settings = [("zero-shot", None), ("few-shot", None)] + [
            (f"{kind}-lora-{seed}", root / f"adapters/{kind}/seed-{seed}")
            for kind in ("original", "balanced")
            for seed in range(3)
        ]
        rows = []
        for setting, adapter in settings:
            for group in ("complete_totals", "missing_prices", "missing_quantities"):
                output = args.output / setting / group
                run_inference(
                    load_cases(root / f"data/balanced-retail-v1/{group}.jsonl"),
                    output,
                    device=args.device,
                    adapter=adapter,
                    demonstrations=demos if setting == "few-shot" else (),
                    max_new_tokens=256,
                    context_limit=8192,
                    seed=0,
                )
                cases = load_cases(output / "cases.jsonl")
                predictions = load_predictions(output / "predictions.jsonl", cases)
                records = [evaluate_case(case, predictions[case.id]) for case in cases]
                metrics = summarize(records)
                (output / "results.jsonl").write_text(
                    "".join(json.dumps(record, allow_nan=False) + "\n" for record in records)
                )
                (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
                rows.append({"setting": setting, "group": group, "metrics": metrics})
        (args.output / "summary.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "interpretation": "Observed benchmark replay; not independent confirmation.",
                    "runs": rows,
                },
                indent=2,
            )
            + "\n"
        )
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Replay failed: {error}", file=sys.stderr)
        return 2
    print(f"Saved 1,600 new predictions from the observed benchmark to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
