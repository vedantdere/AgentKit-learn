"""Continue agent weight editing from a trusted saved bundle, without sklearn training."""

import argparse
import json
from pathlib import Path

from aklearn import ClaudeToolAgent, refine_checkpoint
from aklearn.tracking import add_tracking_arguments, tracker_from_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Run directory or its model.joblib/sklearn-reference.joblib file",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Acknowledge that you trust this pickle-based bundle",
    )
    parser.add_argument(
        "--weights", type=Path, help="Optional NPZ starting weights, using checkpoint preprocessing"
    )
    parser.add_argument("--model", required=True, help="LiteLLM / SDK model alias")
    parser.add_argument("--enable-python", action="store_true")
    parser.add_argument("--allow-training-data-tools", action="store_true")
    parser.add_argument("--max-trials", type=int, default=3)
    parser.add_argument("--share-training-examples", action="store_true")
    parser.add_argument("--max-training-examples", type=int, default=16)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--quiet", action="store_true")
    add_tracking_arguments(parser)
    args = parser.parse_args()
    if not args.trust_checkpoint:
        parser.error("Supply --trust-checkpoint only for a bundle you trust")
    agent = ClaudeToolAgent(
        model=args.model,
        enable_python=args.enable_python,
        verbose=not args.quiet,
        allow_training_data_tools=args.allow_training_data_tools,
    )
    with tracker_from_args(args) as tracker:
        report = refine_checkpoint(
            args.checkpoint,
            agent=agent,
            trusted=True,
            weights=args.weights,
            max_trials=args.max_trials,
            share_training_examples=args.share_training_examples,
            max_training_examples=args.max_training_examples,
            artifact_dir=args.artifact_dir,
            source_file=__file__,
        )
        tracker.log_report(report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
