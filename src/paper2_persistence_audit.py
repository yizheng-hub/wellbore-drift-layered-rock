"""Run from project root: python src/paper2_persistence_audit.py. Needs restricted inputs."""

from pathlib import Path
import numpy as np
import pandas as pd
import paper2_restore_four_wells_three_intervals_20261101 as m
from publication_wells import CORE_MAP

out = m.ROOT / "output/knowledge_discovery/persistence_audit"
out.mkdir(exist_ok=True)
sections = m.base.load(m.OUT / "internal/验证自然段与独立输入.json")
edges = m.base.load(m.OUT / "internal/训练曲率观测.json")
legacy = m.base.legacy
nodes, _ = legacy.raw_nodes(sections)
assert len(edges) == 292 and len(sections) == 19
two = m.ref.two


def fields(s, t):
    n = np.array(s["normal"])
    a = two.strike(s["down_dip_azimuth_deg"])
    return [(t @ v) * (v - (t @ v) * t) for v in (n, a)]


def summary(d, cols):
    return np.sqrt(d.groupby("well")[cols].mean().mean())


def forecast(train, ss, ee):
    return m.fit("normal_strike_natural", ee, ss, train)


def remap(order, rotate=0, strike_only=False):
    ss = []
    lookup = {}
    for s, j in zip(sections, order):
        donor = sections[j]
        phi = (donor["down_dip_azimuth_deg"] + rotate) % 360
        d, p = np.deg2rad([donor["dip_deg"], phi])
        n = [-np.sin(d) * np.sin(p), -np.sin(d) * np.cos(p), np.cos(d)]
        ss.append(dict(s, normal=n, dip_deg=donor["dip_deg"], down_dip_azimuth_deg=phi))
        lookup[s["interval_id"]] = n
    ee = [dict(e, normal=lookup[e["interval_id"]]) for e in edges]
    rows = []
    for w in sorted(m.WELLS):
        model = forecast(m.WELLS - {w}, ss, ee)
        if strike_only:
            X, y, wt = two.design(ee, ss, m.WELLS - {w}, "length")
            v = X[:, :, 1]
            model["eta_n_per_m"] = 0.0
            model["eta_s_per_m"] = np.sum(wt[:, None] * v * y) / np.sum(
                wt[:, None] * v * v
            )
        for s in ss:
            if s["well"] != w:
                continue
            err = np.linalg.norm(two.predict(s, model) - s["true_EN_m"])
            rows.append(
                dict(
                    well=CORE_MAP[s["well_code"]],
                    section=s["interval_id"].split(":")[-1],
                    sq=err**2,
                )
            )
    return pd.DataFrame(rows)


def score(df):
    return summary(df, ["sq"]).sq


def history_sections():
    rows = []
    for s in sections:
        seq = nodes[s["source_file"], s["sheet"]]
        a, b = [v for v in seq if v["MD"] <= s["start_MD_m"]][-2:]
        assert a["valid"] and b["valid"] and 0 < b["MD"] - a["MD"] <= 30
        k = (
            legacy.interpolate_node(seq, b["MD"])["t"]
            - legacy.interpolate_node(seq, a["MD"])["t"]
        ) / (b["MD"] - a["MD"])
        t = np.array(s["initial_tangent"])
        L = s["length_m"]
        fn, fs = fields(s, t)
        load = s["profiles"][0]["wob"] / 100
        y = np.array(s["true_EN_m"]) - L * t[:2]
        X = np.stack(
            [t[:2], [-t[1], t[0]], k[:2], fn[:2], fs[:2], load * fn[:2], load * fs[:2]],
            axis=1,
        )
        p = np.deg2rad(s["down_dip_azimuth_deg"])
        rows.append(
            dict(
                well=CORE_MAP[s["well_code"]],
                section=s["interval_id"].split(":")[-1],
                md=s["start_MD_m"],
                L=L,
                y=y,
                X=X * L,
                dip=y @ [np.sin(p), np.cos(p)],
                strike=y @ [np.cos(p), -np.sin(p)],
                load=load,
            )
        )
    return pd.DataFrame(rows)


def windows():
    rows = []
    vert = {
        w: m.fit("normal_vertical_natural", edges, sections, m.WELLS - {w})
        for w in m.WELLS
    }
    single = {w: m.fit("eta_natural", edges, sections, m.WELLS - {w}) for w in m.WELLS}
    fitted = {w: forecast(m.WELLS - {w}, sections, edges) for w in m.WELLS}
    for s in sections:
        seq = nodes[s["source_file"], s["sheet"]]
        lo, hi = s["start_MD_m"], s["end_MD_m"]
        for a, b in zip(seq, seq[1:]):
            if not (
                a["valid"]
                and b["valid"]
                and lo <= a["MD"] < b["MD"] < hi
                and b["MD"] - a["MD"] <= 30
            ):
                continue
            md = b["MD"]
            t = legacy.interpolate_node(seq, md)["t"]
            k = (t - legacy.interpolate_node(seq, a["MD"])["t"]) / (md - a["MD"])
            fn, fs = fields(s, t)
            load = next(
                p["wob"] / 100 for p in s["profiles"] if p["lo"] <= md < p["hi"]
            )
            for L in (30, 60, 90, 150, 300, 500):
                if md + L > hi:
                    continue
                end = legacy.interpolate_node(seq, md + L)
                y = np.array([end["E"] - b["XE"], end["N"] - b["YN"]]) - L * t[:2]
                # Two vector columns encode translation and rotation of the entry tangent.
                feats = np.stack(
                    [
                        t[:2],
                        [-t[1], t[0]],
                        k[:2],
                        fn[:2],
                        fs[:2],
                        load * fn[:2],
                        load * fs[:2],
                    ],
                    axis=1,
                )
                case = dict(
                    s,
                    initial_tangent=t,
                    profiles=[dict(lo=md, hi=md + L, wob=load * 100)],
                )
                phi = np.deg2rad(s["down_dip_azimuth_deg"])
                axes = np.array(
                    [[np.sin(phi), np.cos(phi)], [np.cos(phi), -np.sin(phi)]]
                )
                parts = {}
                for key, z in [
                    ("tangent", L * t[:2]),
                    ("vertical", m.natural_predict(case, vert[s["well"]])),
                    ("single", m.natural_predict(case, single[s["well"]])),
                    ("fixed", two.predict(case, fitted[s["well"]])),
                ]:
                    diff = z - (y + L * t[:2])
                    parts[key] = diff @ diff
                    parts[key + "_dip"], parts[key + "_strike"] = (axes @ diff) ** 2
                parts["opposes"] = int((axes @ y)[1] * (axes @ t[:2])[1] < 0)
                rows.append(
                    dict(
                        well=CORE_MAP[s["well_code"]],
                        section=s["interval_id"].split(":")[-1],
                        md=md,
                        L=L,
                        y=y,
                        X=feats,
                        phi=phi,
                        **parts,
                    )
                )
    return pd.DataFrame(rows)


def compare(d):
    angle = d.phi.to_numpy() if "phi" in d else None
    X = np.stack(d.X)
    Y = np.stack(d.y)
    d = d[["well", "section", "md", "L"]].copy()
    d["tangent"] = (Y**2).sum(1)
    if d.L.nunique() == 1:
        d["last_curve"] = ((Y - 0.5 * d.L.iloc[0] ** 2 * X[:, :, 2]) ** 2).sum(1)
    for name, cols in dict(
        history=[0, 1, 2],
        normal=[0, 1, 2, 3],
        bedding=[0, 1, 2, 3, 4],
        load=[0, 1, 2, 5, 6],
    ).items():
        for w in d.well.unique():
            tr = (d.well != w).to_numpy()
            wt = 1 / np.sqrt(d.well[tr].map(d.well[tr].value_counts()).to_numpy())
            A = X[:, :, cols]
            coef = np.linalg.lstsq(
                (A[tr] * wt[:, None, None]).reshape(-1, len(cols)),
                (Y[tr] * wt[:, None]).ravel(),
                rcond=None,
            )[0]
            err = Y[~tr] - A[~tr] @ coef
            d.loc[~tr, name] = (err**2).sum(1)
            if angle is not None:
                d.loc[~tr, name + "_along"] = (
                    err[:, 0] * np.cos(angle[~tr]) - err[:, 1] * np.sin(angle[~tr])
                ) ** 2
    return d


if __name__ == "__main__":
    D = windows()
    C = []
    R = []
    for L, g in D.groupby("L"):
        print(L, len(g), g.well.value_counts().to_dict(), flush=True)
        if g.well.nunique() < 3:
            continue
        d = compare(g)
        d["fixed"] = g.fixed
        d["single"] = g.single
        C.append(d)
        R.append(
            dict(
                length=L,
                n=len(g),
                wells=g.well.nunique(),
                **summary(d, list(d.columns[4:])).to_dict(),
            )
        )
    matched = []
    A = D.merge(D[D.L == 150][["well", "section", "md"]], on=["well", "section", "md"])
    A = A[A.L <= 150]
    cols = [k for k in A.columns if k.endswith(("_dip", "_strike"))]
    assert len(A) == 416
    for k in ["fixed", "single", "tangent", "vertical"]:
        np.testing.assert_allclose(A[k], A[k + "_dip"] + A[k + "_strike"], atol=1e-12)
    origin = A[A.L == 150]
    keep = []
    for _, g in origin.groupby(["well", "section"]):
        nxt = -np.inf
        for i, r in g.sort_values("md").iterrows():
            if r.md >= nxt:
                keep.append(i)
                nxt = r.md + 150
    independent = A.merge(A.loc[keep, ["well", "section", "md"]])
    for key, g in [
        ("common", A),
        ("disjoint", independent),
        ("all", D),
        ("without_long", A[A.section != "G0007"]),
    ]:
        well = g.groupby(["L", "well"])[cols].mean()
        np.sqrt(well).join(g.groupby(["L", "well"]).size().rename("n")).to_csv(
            out / (key + "_axes.csv")
        )
        np.sqrt(well.groupby("L").mean()).to_csv(out / (key + "_equal.csv"))
        np.sqrt(g.groupby("L")[cols].mean()).to_csv(out / (key + "_origins.csv"))

    D.drop(columns=["y", "X"]).to_csv(out / "axis.csv", index=False)
    for maximum in [60, 150]:
        common = D[D.L == maximum][["well", "section", "md"]]
        for L, g in D[D.L <= maximum].groupby("L"):
            sub = g.merge(common, on=["well", "section", "md"], validate="1:1")
            d = compare(sub)
            d["fixed"] = sub.fixed
            d["single"] = sub.single
            if maximum == 150:
                d.to_csv(out / f"common_{L}.csv", index=False)
                print(
                    L,
                    np.sqrt(d.groupby("well")[["tangent", "fixed"]].mean())
                    .round(3)
                    .values.tolist(),
                    np.sqrt(
                        d[d.section != "G0007"]
                        .groupby("well")[["tangent", "fixed"]]
                        .mean()
                        .mean()
                    )
                    .round(3)
                    .tolist(),
                )
            matched.append(
                dict(
                    maximum=maximum,
                    L=L,
                    n=len(sub),
                    **summary(d, list(d.columns[4:])).to_dict(),
                )
            )
    pd.DataFrame(matched).to_csv(out / "matched.csv", index=False)
    pd.concat(C).to_csv(out / "window_squared_errors.csv", index=False)
    print(pd.DataFrame(R), flush=True)
    pd.DataFrame(R).to_csv(out / "scale.csv", index=False)
    h = history_sections()
    sec = compare(h)
    sec["dip_res"] = h.dip
    sec["strike_res"] = h.strike
    sec["entry_load"] = h.load
    ids = np.arange(19)
    for name, angle, only in [
        ("fixed", 0, False),
        ("reverse", 180, False),
        ("strike_only", 0, True),
    ]:
        full = remap(ids, angle, only)
        sec[name] = sec.section.map(full.set_index("section").sq)
    full = remap(ids)
    import io
    from publication_wells import core_text

    csv = (
        out.parent
        / "four_well_supplementary_experiments_20261101/自然段直接验证逐段预测_脱敏.csv"
    )
    original = pd.read_csv(io.StringIO(core_text(csv.read_text("utf-8-sig"))))
    for model, label in [
        ("training_selected", "selected"),
        ("geometry", "geo"),
        ("normal_strike_natural", "original"),
        ("gao_natural", "gao"),
    ]:
        sub = original[original.model == model].set_index("interval_id")
        sec[label] = ((sec.well + ":" + sec.section).map(sub.vector_error_m)) ** 2
    np.testing.assert_allclose(sec.original, sec.fixed, atol=1e-8)
    np.testing.assert_allclose(sec.geo, sec.tangent, atol=1e-8)
    cols = [
        "tangent",
        "history",
        "normal",
        "bedding",
        "load",
        "fixed",
        "selected",
        "gao",
    ]
    strata = []
    for name, v in [
        ("all", sec),
        ("low", sec[sec.entry_load <= 0.6]),
        ("high", sec[sec.entry_load > 0.6]),
        ("per_km", sec.assign(**{k: sec[k] * (1000 / sec.L) ** 2 for k in cols})),
    ] + [(r.section, sec.drop(i)) for i, r in sec.iterrows()]:
        strata.append(
            dict(
                group=name,
                n=len(v),
                wells=v.well.nunique(),
                **summary(v, cols).to_dict(),
            )
        )
    pd.DataFrame(strata).to_csv(out / "influence.csv", index=False)
    sec.to_csv(out / "section_audit.csv", index=False)
    print(
        np.sqrt(
            sec.groupby("well")[
                [
                    "tangent",
                    "history",
                    "normal",
                    "bedding",
                    "load",
                    "fixed",
                    "reverse",
                    "strike_only",
                ]
            ]
            .mean()
            .mean()
        )
    )
    print(sec.groupby("well").dip_res.agg(["mean", "median"]))
    rng = np.random.default_rng(20261215)
    results = [dict(angle=a, rmse=score(remap(ids, a))) for a in range(0, 360, 30)]
    assert abs(results[0]["rmse"] - 3.1659) < 0.0001
    pd.DataFrame(results).to_csv(out / "rotation.csv", index=False)
    groups = [
        np.array([i for i, s in enumerate(sections) if s["well"] == w])
        for w in sorted(m.WELLS)
    ]
    vals = []
    for rep in range(199):
        idx = ids.copy()
        for group in groups:
            idx[group] = rng.permutation(group)
        tmp = remap(idx)
        vals.append((score(tmp), score(tmp[tmp.section != "G0007"])))
    pd.DataFrame(vals, columns=["all", "without_long"]).to_csv(
        out / "shuffle.csv", index=False
    )
    for i, real in enumerate(
        [results[0]["rmse"], score(full[full.section != "G0007"])]
    ):
        v = np.array(vals)[:, i]
        print(real, np.quantile(v, [0.05, 0.5, 0.95]), sum(v <= real))
    # Refit every fold after each single deletion that preserves four wells.
    refits = []
    for drop in [None] + [
        s["interval_id"] for s in sections if s["well_code"] != "W01"
    ]:
        ss = [s for s in sections if s["interval_id"] != drop]
        ee = [e for e in edges if e["interval_id"] != drop]
        rr = []
        for held in sorted(m.WELLS):
            train = m.WELLS - {held}
            chosen, _ = m.select(ee, ss, train)
            fitted = m.fit(chosen, ee, ss, train)
            dual = forecast(train, ss, ee)
            trials = []
            for c in m.base.candidates():
                if c["shape"] != "identity":
                    continue
                losses = []
                for v in sorted(train):
                    model = m.base.fit(ee, train - {v}, c)
                    losses.append(
                        np.mean(
                            [
                                np.linalg.norm(
                                    m.base.predict(s, model) - s["true_EN_m"]
                                )
                                for s in ss
                                if s["well"] == v
                            ]
                        )
                    )
                trials.append((np.mean(losses), c))
            best = min(x[0] for x in trials)
            choice = min(
                [c for loss, c in trials if loss <= best + 1e-9],
                key=lambda c: (abs(c["h"]), c["h"], c["candidate_id"]),
            )
            gao = m.base.fit(ee, train, choice)
            for s in ss:
                if s["well"] != held:
                    continue
                y = np.array(s["true_EN_m"])
                preds = dict(
                    fixed=two.predict(s, dual),
                    selected=m.natural_predict(s, fitted),
                    gao=m.base.predict(s, gao),
                    tangent=np.array(s["initial_tangent"][:2]) * s["length_m"],
                )
                rr.append(
                    dict(
                        well=CORE_MAP[s["well_code"]],
                        **{k: np.linalg.norm(v - y) ** 2 for k, v in preds.items()},
                    )
                )
        result = summary(pd.DataFrame(rr), list(preds))
        if drop is None:
            np.testing.assert_allclose(result, summary(sec, list(preds)), atol=1e-8)
        refits.append(
            dict(drop=drop.split(":")[-1] if drop else "all", **result.to_dict())
        )
    pd.DataFrame(refits).to_csv(out / "refit.csv", index=False)
    # Remove the most influential section both from model training and from window evaluation.
    sections = [s for s in sections if not s["interval_id"].endswith(":G0007")]
    edges = [e for e in edges if not e["interval_id"].endswith(":G0007")]
    reduced = windows().merge(common, on=["well", "section", "md"])
    # 'common' from maximum=150, restrict to those four horizons.
    reduced = reduced[reduced.L <= 150]
    assert len(reduced) == 280
    red = np.sqrt(
        reduced.groupby(["L", "well"])[
            [k for k in reduced.columns if k.endswith(("_dip", "_strike"))]
        ].mean()
    )
    red.to_csv(out / "refit_without_long_axes.csv")
    print(
        "refit without long",
        np.sqrt(reduced.groupby("L")[["single_strike", "fixed_strike"]].mean()),
    )
