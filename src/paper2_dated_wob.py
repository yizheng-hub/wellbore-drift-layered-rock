"""Audit time-available WOB from the dated drilling diary that covers the forecast origin."""

from collections import defaultdict
from datetime import date
import json
import warnings

import paper2_classical_adaptation_20261023 as legacy
from paper2_blind_validation import write_new
from paper2_development_rolling_holdout import preceding_wob
from paper2_diary_layer_support import FROZEN
from paper2_directional_memory import OUT
from paper2_natural_cohort_benchmarks import support
from paper2_stratified_drift_discovery import INPUT
from paper2_triassic_cross_axis import ARCHIVE


def dated_wob(sections, logs):
    by_id = {r["record_id"]:r for r in logs}
    diaries = defaultdict(list)
    for r in logs:
        if (r["identity_ok"] and r["date_ok"] and r["span_valid"] and not r["duplicate_of"]
                and (r["footage_m"] or 0.) > 0. and (r["wob_mid_kN"] or 0.) > 0.):
            diaries[r["well"],r["source_file"],r["sheet"]].append(r)

    audit = {}
    for s in sections:
        start = s["start_MD_m"]
        if "profiles" in s:
            ids = [p.get("record_id",p.get("log_id")) for p in s["profiles"]
                   if p["lo"] <= start+1e-6 and p["hi"] > start+1e-6]
        else:
            ids = s["record_ids"] if isinstance(s["record_ids"], list) else json.loads(s["record_ids"])
        source = [by_id[i] for i in set(ids)]
        anchors = [r for r in source if r["identity_ok"] and r["date_ok"] and r["span_valid"]
                   and r["start_MD_m"] <= start+1e-6 and r["end_MD_m"] > start+1e-6]
        anchor = {(r["source_file"],r["sheet"],r["date"][:10]) for r in anchors}
        item = {"well_code":s["well_code"],"origin_MD_m":start,"anchor_record_ids":sorted(r["record_id"] for r in anchors)}
        audit[s["interval_id"]] = item
        if len(anchor) != 1:
            item["status"] = "ambiguous_origin" if anchor else "unlocated_origin"
            continue
        file, sheet, day = anchor.pop()
        item.update(source_file=file,sheet=sheet,origin_drilling_date=day)
        records = [r for r in diaries[s["well"],file,sheet] if r["date"][:10] < day and r["end_MD_m"] <= start+1e-6]
        if not records:
            item["status"] = "no_earlier_report"
            continue
        last = max(r["date"][:10] for r in records)
        latest = [r for r in records if r["date"][:10] == last]
        item.update(prior_drilling_date=last,prior_record_ids=sorted(r["record_id"] for r in latest),
                    age_days=(date.fromisoformat(day)-date.fromisoformat(last)).days)
        if len({r["wob_mid_kN"] for r in latest}) > 1:
            item["status"] = "ambiguous_prior_wob"
            continue
        item.update(status="available",wob_kN=latest[0]["wob_mid_kN"],prior_rows=sorted(r["row"] for r in latest),
                    prior_end_MD_m=max(r["end_MD_m"] for r in latest))
    return audit


def main():
    paths = (INPUT/"验证自然段与独立输入.json",ARCHIVE/"archive_admission.json",FROZEN/"primary_连续自然段.csv",
             FROZEN/"primary_逐条日志账本.json")
    dev, admission = map(legacy.load,paths[:2])
    archive = [s for s in admission["admitted_intervals"] if not s["in_development"]]
    runs = [r for r in legacy.csv(paths[2]) if r["length_m"]>=30.-legacy.EPS]
    logs = legacy.load(paths[3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        raw, files = legacy.raw_nodes(runs)
    plates = {"development":dev,"archive":archive,
              **{name:support(runs,raw,size)[0] for name,size in (("full_run",None),("100m",100))}}
    output = {}
    for n, plate in plates.items():
        found = dated_wob(plate,logs)
        old = preceding_wob(plate,logs)
        for i, item in found.items():
            item["previous_depth_only_rule"] = old.get(i)
        output[n] = found
    write_new(OUT/"dated_wob.json",{"scope":"Same diary and sheet, known date strictly before origin drilling day. Same-depth preceding end is allowed. A drilling date supplies calendar order but not verification of report issue time.","sets":output,
              "trajectory_hashes":files,"source_sha256":{legacy.strict.rel(p):legacy.strict.sha(p) for p in paths}})


if __name__ == "__main__":
    main()

