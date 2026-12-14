import pytest
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


pytestmark = pytest.mark.skipif(
    not (ROOT / "config/field_sources.local.json").exists(),
    reason="Requires authorized field bundle",
)


def rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_current_cohort():
    cohort = json.loads((ROOT / "config/active_research_cohort.json").read_text(encoding="utf-8"))
    assert len(cohort["physical_wells"]) == 4
    assert "19sections" in cohort["calibration"]


def test_natural_section_result():
    table = rows(
        ROOT
        / "output/knowledge_discovery/four_well_supplementary_experiments_20261101/自然段直接验证指标_等井权.csv"
    )
    result = next(row for row in table if row["model"] == "normal_strike_natural")
    assert result["natural_sections"] == "19"
    assert math.isclose(float(result["vector_RMSE_m"]), 3.1658689357567447)


def test_final_formula():
    formula = json.loads(
        (
            ROOT
            / "output/knowledge_discovery/four_well_three_interval_figures_20261101/formula/Final_regional_formula.json"
        ).read_text(encoding="utf-8")
    )
    assert formula["selected_structure"] == "normal_strike_natural"
    assert math.isclose(formula["coefficients"]["eta_n_per_m"], 0.001015356021754989)
    assert math.isclose(formula["coefficients"]["eta_s_per_m"], -0.00935761020246957)


def test_publication_figures():
    main = ROOT / "output/knowledge_discovery/four_well_three_interval_figures_20261101/figures"
    supplement = ROOT / "output/knowledge_discovery/four_well_supplementary_experiments_20261101/figures"
    main_names = (
        "Fig1_data_and_response_support",
        "Fig2_complete_interval_error_comparison",
        "Fig3_wellwise_vector_and_direction_errors",
        "Final_regional_formula",
    )
    supplement_names = tuple(path.stem for path in sorted(supplement.glob("FigS*.png")))
    assert len(supplement_names) == 8
    for directory, names in ((main, main_names), (supplement, supplement_names)):
        for name in names:
            for extension in ("png", "svg", "pdf"):
                assert (directory / f"{name}.{extension}").is_file()
