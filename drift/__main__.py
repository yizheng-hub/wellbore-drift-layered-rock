import argparse, json
from pathlib import Path
from .synthetic import example
from .validation import evaluate, screen


def main():
    p = argparse.ArgumentParser(
        description="Evaluate curvature models using nested well holdouts"
    )
    p.add_argument(
        "--input", type=Path, help="Prepared JSON. Default: artificial example."
    )
    p.add_argument("--estimated-load", action="store_true")
    p.add_argument(
        "--rankings",
        type=Path,
        help="JSON mapping methods to lists of ranked permutations",
    )
    p.add_argument("--budget", type=int, default=3)
    p.add_argument(
        "--example", action="store_true", help="Print the synthetic input schema only"
    )
    args = p.parse_args()
    if args.example:
        result = example()
    else:
        data = (
            json.loads(args.input.read_text(encoding="utf8"))
            if args.input
            else example()
        )
        if args.rankings:
            if args.estimated_load:
                p.error("Use measured profiles in the screening protocol")
            result = screen(
                data["sections"],
                data["edges"],
                json.loads(args.rankings.read_text(encoding="utf8")),
                args.budget,
            )
        else:
            result = evaluate(
                data["sections"], data["edges"], estimate_load=args.estimated_load
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
