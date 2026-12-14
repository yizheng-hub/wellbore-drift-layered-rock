"""Physics-constrained symbolic graphs for near-vertical wellbore curvature."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.integrate import solve_ivp


# An additive graph has a fixed tangent-plane projection at its root.
# Each branch is one directional response multiplied by one scalar modulation.
TERMS = ('N', 'S', 'V', 'N_rel', 'S_rel', 'N_dip', 'S_dip', 'N_rpm', 'S_rpm')
GRAPHS = tuple(g for k in (1, 2, 3) for g in combinations(range(len(TERMS)), k))
FIXED_GRAPHS = ((0,), (0, 1), (0, 2))
SCALE = np.sin(np.deg2rad(10)) ** 2
STRIKE_SCALE = np.sin(np.deg2rad(1)) ** 2
VERTICAL = np.array([0., 0., 1.])


def matched_random_seeds(proposals, seed):
    count = len(set(proposals) - set(FIXED_GRAPHS))
    eligible = [g for g in GRAPHS if g not in FIXED_GRAPHS]
    indices = np.random.default_rng(seed + 10_000).choice(len(eligible), count, replace=False)
    return tuple(eligible[i] for i in indices)


def strike(down_dip):
    phi = np.deg2rad(down_dip)
    return np.array([np.cos(phi), -np.sin(phi), 0.])


def fields(t, normal, bed_strike, wob, rpm):
    """Rows are vector-valued terms, with dimensionless scalars and axes."""
    cn, cs = normal @ t, bed_strike @ t
    normal_field = cn * (normal - cn * t)
    dip2 = max(0., 1. - normal[2] ** 2)
    strike_field = (dip2 / (dip2 + STRIKE_SCALE)) * cs * (bed_strike - cs * t)
    vertical_field = t[2] * (VERTICAL - t[2] * t)
    relative2 = max(0., 1. - cn ** 2)
    rel = relative2 / (relative2 + SCALE)
    dip = dip2 / (dip2 + SCALE)
    spin = np.tanh((rpm - 90.) / 60.)
    return (wob / 100.) * np.array((
        normal_field, strike_field, vertical_field,
        normal_field * rel, strike_field * rel,
        normal_field * dip, strike_field * dip,
        normal_field * spin, strike_field * spin,
    ))


def path(section, graph, coefficients, at=None, max_step=25., normal_parity=None):
    n = np.asarray(section['normal'])
    s = strike(section['down_dip_azimuth_deg'])
    state = np.r_[section['initial_tangent'], np.zeros(3)]
    curve = []
    all_coefficients = np.zeros(len(TERMS))
    all_coefficients[list(graph)] = coefficients
    a, b, c, ar, br, ad, bd, aw, bw = all_coefficients
    mirror = n * [-1., -1., 1.]
    mirror_weight = 0.
    if normal_parity is not None:
        even, odd = normal_parity
        a += (even + odd)/2
        mirror_weight = (even - odd)/2
    dip2 = max(0., 1. - n[2] ** 2)
    dip = dip2 / (dip2 + SCALE)
    fade = dip2 / (dip2 + STRIKE_SCALE)
    for p in section['profiles']:
        lo, hi = p['lo'], p['hi']
        w = p['wob'] / 100.
        spin = np.tanh((p['rpm'] - 90.) / 60.)
        an, bs = a + ad*dip + aw*spin, b + bd*dip + bw*spin

        def rhs(_, state):
            t = state[:3] / np.linalg.norm(state[:3])
            cn, cs = n @ t, s @ t
            rel = max(0., 1. - cn ** 2)
            rel /= rel + SCALE
            f = (an + ar*rel)*cn*n + fade*(bs + br*rel)*cs*s + c*t[2]*VERTICAL
            if mirror_weight:
                f += mirror_weight*(mirror @ t)*mirror
            return np.r_[w * (f - (f @ t) * t), t]

        sol = solve_ivp(rhs, (lo, hi), state, method='DOP853',
                        rtol=1e-8, atol=1e-10, max_step=max_step, dense_output=at is not None)
        if not sol.success:
            raise RuntimeError(sol.message)
        state = sol.y[:, -1]
        state[:3] /= np.linalg.norm(state[:3])
        if at is not None:
            stations = [x for x in at if lo < x <= hi]
            if stations:
                curve.extend(sol.sol(stations).T)
    return state[3:5] if at is None else np.array(curve)


def fit_arrays(x, y, weights, graph):
    if len(graph) == 0:
        return np.empty(0)
    x = x[:, graph, :].transpose(0, 2, 1) * weights[:, None, None]
    x = x.reshape(-1, len(graph))
    y = (y * weights[:, None]).ravel()
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale < 1e-12) or np.linalg.cond(x/scale) > 1e4:
        return None
    return np.linalg.lstsq(x/scale, y, rcond=None)[0] / scale


class Discovery:
    """Shared regional coefficients, whole-well internal selection and scoring."""

    def __init__(self, sections, edges):
        self.sections = sections
        self.wells = tuple(sorted({s['well'] for s in sections}))
        by_interval = {s['interval_id']: s for s in sections}
        self.arrays = {}
        for well in self.wells:
            subset = [e for e in edges if e['well'] == well]
            lengths = np.array([e['ds'] for e in subset])
            features, targets = [], []
            for e in subset:
                phi = by_interval[e['interval_id']]['down_dip_azimuth_deg']
                features.append(fields(np.asarray(e['t']), np.asarray(e['normal']), strike(phi), e['wob'], e['rpm']))
                targets.append(e['ki'] * np.asarray(e['ei']) + e['ka'] * np.asarray(e['ea']))
            self.arrays[well] = (np.array(features), np.array(targets), np.sqrt(lengths/lengths.sum()))

    @lru_cache(maxsize=4096)
    def fit(self, wells, graph):
        x, y, weights = [np.concatenate(a) for a in zip(*(self.arrays[w] for w in wells))]
        return fit_arrays(x, y, weights, graph)

    @lru_cache(maxsize=4096)
    def loss(self, training, graph):
        errors = []
        for well in training:
            val = [s for s in self.sections if s['well'] == well]
            coef = self.fit(tuple(w for w in training if w != well), graph)
            if coef is None:
                return float('inf')
            errors.append(np.mean([np.sum((path(s, graph, coef) - s['true_EN_m'])**2) for s in val]))
        return float(np.sqrt(np.mean(errors)))

    def search(self, training, mode, budget, seed, proposals=(), tolerance_m=0.02):
        """Search graphs under a unique-evaluation budget, including identical seed graphs."""
        rng = np.random.default_rng(seed)
        scores = {}

        def consider(graph):
            if graph not in scores and len(scores) < budget:
                scores[graph] = self.loss(training, graph)

        for graph in FIXED_GRAPHS + tuple(proposals):
            consider(graph)
        order = iter(rng.permutation(len(GRAPHS)))
        while len(scores) < min(budget, len(GRAPHS)):
            if mode == 'evolution' and rng.random() < 0.8:
                elite = sorted(scores, key=lambda g: (scores[g], len(g), g))[:5]
                a, b = (set(elite[i]) for i in rng.integers(len(elite), size=2))
                union = sorted(a | b)
                choices = sorted(set(range(len(TERMS))) - a)
                mutation = int(rng.choice(choices))
                if len(a) > 1 and rng.random() < .4:
                    a.remove(int(rng.choice(sorted(a))))
                if len(a) < 3:
                    a.add(mutation)
                consider(tuple(sorted(a)))
                take = rng.integers(1, min(3, len(union)) + 1)
                consider(tuple(sorted(int(i) for i in rng.choice(union, take, replace=False))))
            else:
                consider(GRAPHS[next(order)])
        best = min(scores.values())
        winner = min((g for g, v in scores.items() if v <= best + tolerance_m),
                     key=lambda g: (len(g), scores[g], g))
        return winner, scores
