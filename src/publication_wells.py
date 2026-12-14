"""Translate archival codes at the publication boundary. Never mutate field keys."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ("W01", "W02", "W03", "W04")
LOGS = ("W05", "W06", "W07", "W08", "W09")
CORE_MAP = dict(zip(("W01", "W02", "W06", "W51"), CORE))
LOG_MAP = dict(zip(("W03", "W05", "W07", "W20", "W24"), LOGS))


def core_text(text):
    """Use only for four-well records, never for log or full-archive data."""
    return re.sub(r"(?<![A-Za-z0-9])W(?:06|51)(?![0-9])",
                  lambda m: CORE_MAP[m.group()], text)


def field_codes(log_wells):
    lookup = ROOT / "intermediate/frozen/natural_interval_screening_20261031/internal/井号脱敏映射.json"
    archive = json.loads(lookup.read_text(encoding="utf-8-sig"))
    config = json.loads((ROOT / "config/active_research_cohort.json").read_text(encoding="utf-8-sig"))
    core = config["physical_wells"]
    if set(core).intersection(log_wells) or {archive[w] for w in core} != set(CORE_MAP):
        raise ValueError("Check validation and log well identities")
    if {archive[w] for w in log_wells} != set(LOG_MAP) or len(log_wells) != 5:
        raise ValueError("Check the five stratigraphic wells")
    return {w: CORE_MAP[archive[w]] for w in core} | {w: LOG_MAP[archive[w]] for w in log_wells}
