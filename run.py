"""Run a configured analysis from a source checkout."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from drift.synthetic import example
from drift.validation import evaluate, screen


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/example.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    synthetic = cfg["input"] == "synthetic"
    if synthetic:
        data = example()
        raw = json.dumps(data, sort_keys=True).encode()
    else:
        raw = (ROOT / cfg["input"]).read_bytes()
        data = json.loads(raw)
    sections, edges = data["sections"], data["edges"]
    wells = sorted({s["well"] for s in sections})
    settings = dict(
        synthetic=synthetic,
        sha256=hashlib.sha256(raw).hexdigest(),
        sections=len(sections),
        edges=len(edges),
        estimated_load=cfg["estimated_load"],
        shortlist_budget=cfg["shortlist_budget"],
        rankings=cfg.get("rankings", {}),
    )
    folds = [{"test": h, "train": [w for w in wells if w != h]} for h in wells]
    run_id = ("synthetic-" if synthetic else "local-") + datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")
    work = ROOT / "intermediate" / run_id
    out = ROOT / "output" / run_id
    work.mkdir(parents=True)
    write(work / "settings.json", settings)
    write(work / "folds.json", folds)
    if synthetic:
        write(work / "sections.json", data)
    results = evaluate(sections, edges, estimate_load=cfg["estimated_load"])
    out.mkdir(parents=True)
    write(out / "predictions.json", results)
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
        rows = csv.writer(f)
        rows.writerow(["method", "rmse_m", "mae_deg", "synthetic"])
        for name, r in results.items():
            rows.writerow([name, r["rmse_m"], r["mae_deg"], synthetic])
    if settings["rankings"]:
        # Match the paper's screening protocol, which uses supplied load profiles.
        write(
            out / "screening.json",
            screen(sections, edges, settings["rankings"], settings["shortlist_budget"]),
        )
    print(work.relative_to(ROOT))
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
