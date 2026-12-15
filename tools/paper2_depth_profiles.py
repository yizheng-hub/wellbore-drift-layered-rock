from paper2_triassic_base_restart_replay_20261205 import (
    FROZEN,
    ROOT,
    RESULT,
    SOURCES,
    load,
    published,
    last_survey_at_base,
    integrate,
    VERTICAL,
)
import numpy as np
from pathlib import Path
from publication_wells import CORE_MAP


def make_profiles(replay_file=None):
    strict = published.base.strict
    parser = strict.load_paper1_parser()
    internal = FROZEN / "internal"
    hashes = {d["path"]: d["sha256"] for d in load(internal / "轨迹原件复读核查.json")}
    folds = {
        d["test_well_code"]: d["coefficients"]
        for d in load(FROZEN / "训练内结构选择与系数_脱敏.json")
    }
    out = {}
    replay = load(replay_file or RESULT / "replay.json")["wells"]
    for code in SOURCES:
        ref = replay[code if code in replay else CORE_MAP[code]]
        a, b = ref["T_MD_m"], ref["S_MD_m"]
        prof = load(internal / f"{code}_完整区间独立输入.json")["profiles"]
        t, _ = last_survey_at_base(code, a, parser, hashes)
        _, old = integrate([p for p in prof if p["hi"] <= a], VERTICAL, folds[code])
        (source,) = [
            ROOT / path
            for path in hashes
            if Path(path).as_posix().endswith(Path(SOURCES[code]).as_posix())
        ]
        _, cols, rows, _ = strict.trajectory_tables(source, parser)[0]
        obs = [[0, 0, 0]]
        for _, r in rows:
            row = dict(zip(cols, r))
            md, e, n = [strict.num(row.get(k)) for k in ("MD", "XE", "YN")]
            if None not in (md, e, n) and a < md < b:
                obs.append([md - a, *(np.array([e, n]) - ref["observed_T_EN_m"])])
        obs.append([b - a, *ref["observed_lower_EN_m"]])
        out[code] = {"observed": np.array(sorted(obs))}
        for name, tan in [("continuous", old), ("restart", t)]:
            pts = [[0, 0, 0]]
            for p in prof:
                if p["lo"] < a:
                    continue
                edges = np.linspace(
                    p["lo"], p["hi"], 1 + int(np.ceil((p["hi"] - p["lo"]) / 8))
                )
                for lo, hi in zip(edges, edges[1:]):
                    step, tan = integrate([dict(p, lo=lo, hi=hi)], tan, folds[code])
                    pts.append([hi - a, *(step + pts[-1][1:])])
            np.testing.assert_allclose(
                pts[-1][1:], ref[name + "_lower_EN_m"], atol=0.00001
            )
            out[code][name] = np.asarray(pts)

    return {CORE_MAP[k]: v for k, v in out.items()}


if __name__ == "__main__":
    make_profiles()
