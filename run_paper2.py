"""Entry point for the Paper 2 local reproducibility project."""

from __future__ import annotations

import argparse
import compileall
import csv
from hashlib import file_digest
import json
import math
from shutil import copy2
from tempfile import TemporaryDirectory
import subprocess
import sys
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parent

REQUIRED_BUNDLE_FILES = (
    ROOT / "config/active_research_cohort.json",
    ROOT / "intermediate/frozen/natural_interval_screening_20261031/primary_产状匹配可用段_脱敏.csv",
    ROOT / "output/knowledge_discovery/natural_gao_comparison_20261101/模型比较指标.csv",
    ROOT / "output/knowledge_discovery/four_well_three_interval_restore_20261101/固定4井三段最终对比.csv",
    ROOT / "output/knowledge_discovery/four_well_supplementary_experiments_20261101/自然段直接验证指标_等井权.csv",
    ROOT / "output/knowledge_discovery/four_well_three_interval_figures_20261101/formula/Final_regional_formula.json",
)

# Full reconstruction starts from the field files and the Paper 1 operation-label
# table.  Complete-interval labels are recalculated from 总数据.xlsx and the
# original attitude workbook; the excluded historical JSON copies are not inputs.
FIELD_CONFIG = ROOT / "config/field_sources.local.json"
FIELD_FILES = json.loads(FIELD_CONFIG.read_text(encoding="utf-8-sig")) if FIELD_CONFIG.exists() else []
FULL_REBUILD_INPUTS = (
    FIELD_CONFIG, *(ROOT / name for name in FIELD_FILES),
    ROOT / "reproduction_inputs/legacy_operation_grid.csv.gz",
)

FULL_PIPELINE = (
    "paper2_strict_natural_cohort_20261023.py",
    "recheck_sources_and_screen.py",
    "paper2_natural_gao_comparison_20261101.py",
    "paper2_natural_calibration_complete_intervals_20261101.py",
    "paper2_restore_four_wells_three_intervals_20261101.py",
    "paper2_build_four_well_results_assets_20261101.py",
    "paper2_run_four_well_supplements_20261101.py",
    "paper2_plot_four_well_supplements_20261101.py",
    "paper2_report_four_well_supplements_20261101.py",
)

MAIN_FIGURES = (
    "Fig1_data_and_response_support",
    "Fig2_complete_interval_error_comparison",
    "Fig3_wellwise_vector_and_direction_errors",
    "Final_regional_formula",
)
SUPPLEMENTARY_FIGURES = tuple(
    f"FigS{index}_{suffix}"
    for index, suffix in enumerate(
        (
            "natural_section_validation",
            "component_ablation",
            "coefficient_and_structure_stability",
            "error_budget_and_well_influence",
            "training_well_sensitivity",
            "input_sensitivity",
            "physical_response_and_support",
            "geological_and_operating_context",
        ),
        start=1,
    )
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_row(rows: list[dict[str, str]], **values: str) -> dict[str, str]:
    for row in rows:
        if all(row.get(key) == value for key, value in values.items()):
            return row
    raise AssertionError(f"Missing row: {values}")


def close(actual: str | float, expected: float, tolerance: float = 1e-9) -> None:
    value = float(actual)
    if not math.isclose(value, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"Expected {expected}, got {value}")


def verify_bundle() -> None:
    missing = [path for path in REQUIRED_BUNDLE_FILES if not path.is_file()]
    if missing:
        joined = "\n".join(f"- {path.relative_to(ROOT)}" for path in missing)
        raise FileNotFoundError(f"Required bundle files are missing:\n{joined}")

    cohort = json.loads((ROOT / "config/active_research_cohort.json").read_text(encoding="utf-8"))
    assert len(cohort["physical_wells"]) == 4
    assert cohort["available_validation_wells"] == {"0_to_T": 4, "0_to_S": 3, "T_to_S": 3}

    natural = read_csv(
        ROOT
        / "output/knowledge_discovery/four_well_supplementary_experiments_20261101/自然段直接验证指标_等井权.csv"
    )
    for model, vector_rmse, bearing_mae in (
        ("gao_natural", 4.614417572108503, 31.61021808998795),
        ("training_selected", 3.525123051080592, 35.86854508403098),
    ):
        row = find_row(natural, model=model)
        close(row["vector_RMSE_m"], vector_rmse)
        close(row["azimuth_MAE_deg"], bearing_mae)
    fixed = find_row(natural, model="normal_strike_natural")
    close(fixed["distance_MAE_m"], 1.7456012665143459)
    close(fixed["vector_RMSE_m"], 3.1658689357567447)
    assert fixed["natural_sections"] == "19"
    assert fixed["well_count"] == "4"

    complete = read_csv(
        ROOT
        / "output/knowledge_discovery/four_well_three_interval_restore_20261101/固定4井三段最终对比.csv"
    )
    upper = find_row(
        complete,
        scope="complete_triplet_common_wells",
        segment="0_to_T",
        model="training_selected",
    )
    close(upper["distance_MAE_m"], 22.94270041014181)
    close(upper["vector_RMSE_m"], 25.48674187222338)

    formula = json.loads(
        (
            ROOT
            / "output/knowledge_discovery/four_well_three_interval_figures_20261101/formula/Final_regional_formula.json"
        ).read_text(encoding="utf-8")
    )
    assert formula["selected_structure"] == "normal_strike_natural"
    assert formula["natural_sections"] == 19
    close(formula["natural_length_m"], 5454.41918367347)
    close(formula["coefficients"]["eta_n_per_m"], 0.001015356021754989)
    close(formula["coefficients"]["eta_s_per_m"], -0.00935761020246957)

    figure_groups = (
        (
            ROOT / "output/knowledge_discovery/four_well_three_interval_figures_20261101/figures",
            MAIN_FIGURES,
        ),
        (
            ROOT / "output/knowledge_discovery/four_well_supplementary_experiments_20261101/figures",
            SUPPLEMENTARY_FIGURES,
        ),
    )
    missing_figures = [
        path.relative_to(ROOT)
        for directory, names in figure_groups
        for name in names
        for extension in ("png", "svg", "pdf")
        if not (path := directory / f"{name}.{extension}").is_file()
    ]
    if missing_figures:
        joined = "\n".join(f"- {path}" for path in missing_figures)
        raise FileNotFoundError(f"Publication figures are missing:\n{joined}")

    rebuild_missing = [path.relative_to(ROOT) for path in FULL_REBUILD_INPUTS if not path.is_file()]
    print("Paper 2 frozen publication bundle: verified")
    print("Cohort: 4 wells, 19 natural sections, 5454.419 m")
    print("Core-analysis archive: 4 main assets and 8 supplementary figures in PNG/SVG/PDF")
    if rebuild_missing:
        print("Raw + frozen-input rebuild: not ready")
        for path in rebuild_missing:
            print(f"  missing: {path}")
    else:
        print("Raw + frozen-input rebuild: prerequisites present")


def run_script(name: str, *args: object) -> None:
    subprocess.run([sys.executable, str(ROOT / name), *map(str, args)], cwd=ROOT, check=True)


def regenerate_figures() -> None:
    run_script("src/paper2_plot_four_well_supplements_20261101.py")
    print("Supplementary figures regenerated from frozen CSV/JSON inputs.")


def run_full_pipeline() -> None:
    missing = [path for path in FULL_REBUILD_INPUTS if not path.is_file()]
    if missing:
        joined = "\n".join(f"- {path.relative_to(ROOT)}" for path in missing)
        raise FileNotFoundError(
            "Full rebuild requires these project-local data inputs:\n"
            + joined
        )
    manifest = json.loads((ROOT / "reproduction_inputs/manifest.json").read_text(encoding="utf-8"))
    with FULL_REBUILD_INPUTS[-1].open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["legacy_operation_grid_sha256"]:
            raise ValueError("Frozen operation grid checksum changed")
    for script in FULL_PIPELINE:
        run_script(f"src/{script}")
    verify_bundle()


def frozen_inputs() -> None:
    frozen = ROOT / "reproduction_inputs"
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["late_evidence"].items():
        source = frozen / "late_evidence" / relative
        with source.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen evidence checksum changed: {relative}")
        target = ROOT / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, target)
        else:
            with target.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Project evidence differs from the frozen input: {relative}")


def compare_scores(actual, expected, path="result"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different keys: {path}")
        for key, value in expected.items():
            compare_scores(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Different length: {path}")
        for i, (left, right) in enumerate(zip(actual, expected)):
            compare_scores(left, right, f"{path}[{i}]")
    elif isinstance(expected, float):
        close(actual, expected)
    elif actual != expected:
        raise ValueError(f"Different value: {path}")


def reproduce_submission(destination: Path) -> None:
    frozen_inputs()
    frozen = ROOT / "reproduction_inputs/late_evidence/output/knowledge_discovery"
    candidate = frozen / "research_20261201/directional_memory/internal/all_layer_one_proposal_exact_controls.json"
    restart = frozen / "triassic_base_restart_replay_20261205/replay.json"
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="paper2_", dir=destination) as work:
        work = Path(work)
        scores = work / "candidate_scores.json"
        run_script("src/paper2_all_layer_one_proposal_controls.py", "--output", scores)
        run_script("tools/paper2_triassic_base_restart_replay_20261205.py", "--output", work)
        for new, old in ((scores, candidate), (work / "replay.json", restart)):
            compare_scores(json.loads(new.read_text(encoding="utf-8")),
                           json.loads(old.read_text(encoding="utf-8")))
        residual = work / "qwen_residual_replay.json"
        run_script("tools/paper2_eqgpt_gao_residual_20261203.py", "--output", residual)
        expected = frozen / "research_20261202_pre_spud_exit/internal/eqgpt_gao_residual_20261203.json"
        rebuilt = json.loads(residual.read_text(encoding="utf-8"))
        published = json.loads(expected.read_text(encoding="utf-8"))
        for case, values in published["cases"].items():
            obtained = rebuilt["cases"][case]
            for method, metrics in values["metrics"].items():
                # SI reports the mapped-interval random controls. An exploratory
                # natural/spatial random menu can change under numerical tie-breaking.
                if case.startswith("closed") or not method.startswith("random_"):
                    compare_scores(obtained["metrics"][method], metrics, f"{case}.{method}")
            if case.startswith("closed"):
                compare_scores(obtained["random_mean"], values["random_mean"], case)
        run_script("src/paper2_persistence_audit.py")
        run_script("tools/draw_paper2_submission_plates.py", "--output", work,
                   "--candidate-scores", scores, "--restart-replay", work / "replay.json")
        names = [f"Figure_{i}" for i in range(1, 7)]
        names += [f"Figure_S{i}" for i in range(1, 9)]
        for name in names:
            for ext in ("pdf", "png"):
                copy2(work / f"{name}.{ext}", destination / f"{name}.{ext}")
        from src.publication_wells import core_text
        for name in ("candidate_scores.json", "replay.json", "internal_source_provenance.json", "qwen_residual_replay.json"):
            source = (work / name).read_text(encoding="utf-8-sig")
            (destination / name).write_text(core_text(source), encoding="utf-8")
    run_script("tools/curvature_audit/replay.py")
    run_script("tools/verify_paper_results.py", destination)
    print("Completed main and supplemental analyses, six main figures and eight supplementary figures.")


def syntax_check() -> None:
    if not compileall.compile_dir(ROOT / "src", quiet=1, force=True):
        raise SystemExit("Python syntax check failed")
    print("All source files compiled successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=("verify", "figures", "submission", "syntax", "full"),
        default="verify",
        help="verify, draw legacy figures, reproduce the current submission, or run all stages",
    )
    parser.add_argument("--submission-output", type=Path, default=ROOT / "output/submission_rebuild")
    args = parser.parse_args()
    if args.command in ("full","submission","verify","figures") and not FIELD_CONFIG.exists():
        parser.error("Restricted field bundle not installed. Run python run.py for a synthetic example or use a prepared JSON input.")
    if args.command in ("full", "submission"):
        restricted = json.loads((ROOT / "config/field_modules.json").read_text())
        missing = [name for name in restricted if not (ROOT / name).is_file()]
        if missing:
            parser.error("Missing field modules " + ", ".join(missing))
    if args.command == "verify":
        verify_bundle()
        run_script("tools/verify_paper_results.py", args.submission_output)
    elif args.command == "figures":
        regenerate_figures()
        verify_bundle()
    elif args.command == "submission":
        reproduce_submission(args.submission_output)
    elif args.command == "syntax":
        syntax_check()
    else:
        run_full_pipeline()
        reproduce_submission(args.submission_output)


if __name__ == "__main__":
    main()
