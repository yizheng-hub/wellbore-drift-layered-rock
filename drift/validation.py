import math
from functools import lru_cache
from itertools import combinations
import numpy as np
from . import eta, two, vertical, gao

POOL = ("eta_natural", "normal_strike_natural", "normal_vertical_natural")


def fit(kind, edges, sections, training):
    if kind == "eta_natural":
        m = eta.curvature_fit(edges, training)
        return {
            "kind": kind,
            "eta_n_per_m": m["eta_per_m"],
            "eta_s_per_m": 0.0,
            "eta_v_per_m": 0.0,
        }
    if kind == "normal_strike_natural":
        return {
            "kind": kind,
            **two.fit(edges, sections, training, "length_ls", 0.0),
            "eta_v_per_m": 0.0,
        }
    if kind == "normal_vertical_natural":
        return {"kind": kind, **vertical.fit(edges, sections, training, False, 0.0)}
    raise ValueError(kind)


def natural_predict(section, model):
    if model["kind"] == "eta_natural":
        return eta.predict(section, model["eta_n_per_m"])
    if model["kind"] == "normal_strike_natural":
        return two.predict(section, model)
    return vertical.predict(section, model)


def errors(target, pred):
    R = float(np.linalg.norm(target))
    Rh = float(np.linalg.norm(pred))
    theta = math.degrees(math.atan2(target[0], target[1])) % 360 if R >= 0.01 else None
    ph = math.degrees(math.atan2(pred[0], pred[1])) % 360 if Rh >= 0.01 else None
    err = (
        abs((ph - theta + 180) % 360 - 180)
        if theta is not None and ph is not None
        else None
    )
    return {
        "true_distance_m": R,
        "pred_distance_m": Rh,
        "distance_error_m": Rh - R,
        "vector_error_m": float(np.linalg.norm(target - pred)),
        "angular_abs_error_deg": err,
    }


CANDIDATES = {
    name + suffix: (kind, power)
    for suffix, power in [("1", 1.0), ("2", 0.5), ("0", 0.0)]
    for name, kind in zip(["N", "NS", "NV"], POOL)
}
LINEAR = ("N1", "NS1", "NV1")
GAO = tuple(sorted(gao.H_GRID, key=lambda x: (abs(x), x)))


def evaluate(sections, edges, *, estimate_load=False, shortlists=None):
    """Nested physical-well validation. Recompute load on each training split."""
    wells = frozenset(s["well"] for s in sections)
    if len(wells) < 3:
        raise ValueError("Need at least three wells")
    mapping = {s["interval_id"]: s["well"] for s in sections}
    if len(mapping) != len(sections) or any(
        mapping.get(e["interval_id"]) != e["well"] for e in edges
    ):
        raise ValueError("Check section identifiers and well assignments")
    menus = {
        "Gao": GAO,
        "entry": ("entry",),
        "regional": ("regional",),
        "selected": LINEAR,
        "Eq10": ("NS1",),
    }
    if shortlists:
        for name, menu in shortlists.items():
            if name in menus or not menu or not set(menu) <= CANDIDATES.keys():
                raise ValueError(name)
            menus[name] = tuple(c for c in CANDIDATES if c in menu)

    @lru_cache(None)
    def fold(train, h, c):
        assert h not in train
        ss = [s for s in sections if s["well"] in train]
        ee = [e for e in edges if e["well"] in train]
        loads = []
        rates = []
        for w in sorted(train):
            subset = [x for x in ss if x["well"] == w]
            pieces = [p for s in subset for p in s["profiles"]]
            loads.append(
                np.average(
                    [p["wob"] for p in pieces],
                    weights=[p["hi"] - p["lo"] for p in pieces],
                )
            )
            rates.append(
                np.sum([x["true_EN_m"] for x in subset], axis=0)
                / sum(x["length_m"] for x in subset)
            )
        if c in GAO:
            model = dict(
                gao.fit(ee, train, dict(h=c, shape="identity", beta=0.0)),
                kind="gao_natural",
            )
        elif c in CANDIDATES:
            kind, power = CANDIDATES[c]

            def scaled(x):
                return dict(x, wob=100 * (x["wob"] / 100) ** power)

            model = fit(kind, [scaled(e) for e in ee], ss, train)
        else:
            model = {}
        rows = []
        for s in sections:
            if s["well"] != h:
                continue
            x = {
                k: s[k]
                for k in (
                    "initial_tangent",
                    "length_m",
                    "normal",
                    "down_dip_azimuth_deg",
                )
            }
            x["profiles"] = (
                [dict(lo=0.0, hi=x["length_m"], wob=float(np.mean(loads)), rpm=0.0)]
                if estimate_load
                else s["profiles"]
            )
            if c in GAO:
                y = gao.predict(x, model)
            elif c == "entry":
                y = np.array(x["initial_tangent"][:2]) * x["length_m"]
            elif c == "regional":
                y = np.mean(rates, axis=0) * x["length_m"]
            else:
                x["profiles"] = [scaled(p) for p in x["profiles"]]
                y = natural_predict(x, model)
            rows.append(
                dict(
                    interval_id=s["interval_id"],
                    prediction=y.tolist(),
                    **errors(np.asarray(s["true_EN_m"]), y)
                )
            )
        return model, rows

    @lru_cache(None)
    def loss(train, c):
        return float(
            np.mean(
                [
                    np.mean([r["vector_error_m"] for r in fold(train - {v}, v, c)[1]])
                    for v in sorted(train)
                ]
            )
        )

    output = {}
    for name, options in menus.items():
        results = {}
        mse = []
        angles = []
        for h in sorted(wells):
            train = wells - {h}
            best = min(loss(train, c) for c in options) if len(options) > 1 else None
            c = next(
                c for c in options if best is None or loss(train, c) <= best + 1e-9
            )
            model, rows = fold(train, h, c)
            mse.append(np.mean([r["vector_error_m"] ** 2 for r in rows]))
            valid = [
                r["angular_abs_error_deg"]
                for r in rows
                if r["angular_abs_error_deg"] is not None
            ]
            if valid:
                angles.append(np.mean(valid))
            results[h] = dict(
                choice=c, model=model, sections=rows, valid_bearings=len(valid)
            )
        output[name] = dict(
            rmse_m=float(np.sqrt(np.mean(mse))),
            mae_deg=float(np.mean(angles)) if angles else None,
            folds=results,
        )
    return output


def screen(sections, edges, rankings, k=3):
    """Compare ranked lists with the exact uniform mean over subsets."""
    if not 1 <= k <= len(CANDIDATES):
        raise ValueError(k)
    menus = {",".join(m): m for m in combinations(CANDIDATES, k)}
    scores = evaluate(sections, edges, shortlists=menus)

    def mean(names):
        return {
            metric: float(np.mean([scores[n][metric] for n in names]))
            for metric in ["rmse_m", "mae_deg"]
        }

    output = {"uniform": mean(list(menus))}
    for name, orders in rankings.items():
        if (
            name == "uniform"
            or not orders
            or any(sorted(r) != sorted(CANDIDATES) for r in orders)
        ):
            raise ValueError(name)
        output[name] = mean(
            [",".join(c for c in CANDIDATES if c in r[:k]) for r in orders]
        )
    return output
