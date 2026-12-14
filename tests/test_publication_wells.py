from pathlib import Path
import csv
import json

import pytest
from publication_wells import CORE, LOGS, CORE_MAP, LOG_MAP, core_text, field_codes

ROOT = Path(__file__).resolve().parents[1]


def test_paper_codes():
    assert CORE + LOGS == tuple(f"W{i:02d}" for i in range(1, 10))
    assert not CORE_MAP.keys() & LOG_MAP.keys()
    assert tuple(core_text(w) for w in CORE_MAP) == CORE
    assert tuple(LOG_MAP.values()) == LOGS
    assert core_text("W06/W51") == "W03/W04"


@pytest.mark.skipif(not (ROOT / "config/field_sources.local.json").exists(),
                    reason="Requires field data")
def test_published_cohorts():
    ledger = ROOT / "output/knowledge_discovery/research_20261202_pre_spud_exit/internal/cretaceous_time_fraction_20261204.json"
    logs = json.loads(ledger.read_text(encoding="utf-8-sig"))["curves"]
    codes = field_codes(logs)
    assert len(codes) == 9
    assert tuple(codes[w] for w in sorted(logs, key=lambda w: logs[w]["exact_contacts_m"][0])) == LOGS
    out = ROOT / "output/submission_rebuild"
    with (out / "natural_by_well.csv").open(encoding="utf-8") as stream:
        counts = {r["well_code"]:int(r["segment_count"]) for r in csv.DictReader(stream)
                  if r["model"] == "training_selected"}
    assert counts == {"W01":1, "W02":3, "W03":7, "W04":8}
    replay = json.loads((out / "replay.json").read_text(encoding="utf-8"))
    assert set(replay["wells"]) == set(CORE[:3])
