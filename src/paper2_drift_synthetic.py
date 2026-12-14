"""Independent simulated trajectories for checking structural recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from paper2_drift_graph import Discovery, TERMS, matched_random_seeds, path, strike


TRUTHS = {'normal': (0,), 'normal_strike': (0, 1), 'nonlinear': (0, 1, 3)}


def generate(case, seed, noise_deg, well_count):
    rng = np.random.default_rng(seed)
    sections, edges = [], []
    for i in range(well_count):
        well = f'S{i:02d}'
        for j in range(3):
            interval = f'{well}-{j}'
            phi = rng.uniform(0., 360.)
            p, d = np.deg2rad([phi, rng.uniform(2., 14.)])
            n = np.array([-np.sin(d)*np.sin(p), -np.sin(d)*np.cos(p), np.cos(d)])
            s = strike(phi)
            azi, inc = np.deg2rad([rng.uniform(0., 360.), rng.uniform(.25, 1.2)])
            t0 = np.array([np.sin(inc)*np.sin(azi), np.sin(inc)*np.cos(azi), np.cos(inc)])
            length = rng.uniform(120., 260.)
            wob, rpm = rng.uniform(65., 135.), rng.uniform(40., 150.)
            stations = np.linspace(0., length, int(np.ceil(length/24.)) + 1)

            def rhs(_, state):
                t = state[:3]
                a = 0.00025
                if case == 'nonlinear':
                    q = 1. - (n@t)**2
                    a += 0.00065 * q/(q + np.sin(np.deg2rad(10.))**2)
                x = a * (n@t)*n
                if case != 'normal':
                    strength = np.sin(d)**2 / (np.sin(d)**2 + np.sin(np.deg2rad(1.))**2)
                    x -= .003 * strength * (s@t)*s
                return np.r_[(wob/100.)*(x - (x@t)*t), t]

            states = solve_ivp(rhs, (0., length), np.r_[t0, np.zeros(3)],
                               t_eval=stations, method='RK45', rtol=1e-11, atol=1e-13, max_step=5.).y.T
            perturb = rng.normal(0., np.deg2rad(noise_deg), (len(stations), 2))
            observed_t = states[:, :3].copy()
            observed_t[:, :2] += perturb
            observed_t /= np.linalg.norm(observed_t, axis=1, keepdims=True)
            section = {'well': well, 'interval_id': interval, 'normal': n.tolist(),
                       'down_dip_azimuth_deg': phi, 'initial_tangent': observed_t[0].tolist(),
                       'profiles': [{'lo': 0., 'hi': length, 'wob': wob, 'rpm': rpm}],
                       'true_EN_m': (states[-1, 3:5] + rng.normal(0., noise_deg*3., 2)).tolist()}
            sections.append(section)
            for lo, hi, a, b in zip(stations[:-1], stations[1:], observed_t, observed_t[1:]):
                ds = hi-lo
                t = (a+b)/np.linalg.norm(a+b)
                one = np.cross([0., 1., 0.], t)
                one /= np.linalg.norm(one)
                two = np.cross(t, one)
                curvature = (b-a)/ds
                edges.append({'well': well, 'interval_id': interval, 't': t, 'normal': n,
                              'ei': one, 'ea': two, 'wob': wob, 'rpm': rpm, 'ds': ds,
                              'MD_start': lo, 'MD_end': hi, 't_start': a, 't_end': b,
                              'ki': float(curvature @ one), 'ka': float(curvature @ two)})
    return sections, edges


def benchmark(seed, budget, well_count, noise_levels, modes, cases, proposals=()):
    runs = []
    for case, truth in TRUTHS.items():
        if case not in cases:
            continue
        for noise in noise_levels:
            sections, edges = generate(case, seed, noise, well_count)
            engine = Discovery(sections, edges)
            train = engine.wells[:-2]
            test = engine.wells[-2:]
            designs = [(mode, mode, ()) for mode in modes]
            if proposals:
                designs.extend([('llm_seeded', 'evolution', proposals),
                                ('random_seeded', 'evolution', matched_random_seeds(proposals, seed))])
            for label, mode, initial in designs:
                graph, scores = engine.search(train, mode, budget, seed, initial)
                coefficients = engine.fit(train, graph)
                test_rmse = np.sqrt(np.mean([np.mean([
                    np.sum((path(s, graph, coefficients)-s['true_EN_m'])**2)
                    for s in sections if s['well'] == w]) for w in test]))
                runs.append({'truth': case, 'survey_noise_deg': noise, 'search': label,
                             'budget': len(scores), 'seed': seed,
                             'selected_terms': [TERMS[i] for i in graph],
                             'true_terms': [TERMS[i] for i in truth], 'coefficients_per_m': coefficients.tolist(),
                             'exact_recovery': graph == truth, 'truth_evaluated': truth in scores,
                             'inner_rmse_m': scores[graph], 'test_rmse_m': float(test_rmse)})
            print(seed, case, noise, [(r['search'], r['selected_terms']) for r in runs[-len(designs):]], flush=True)
    return runs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[35, 52, 104])
    parser.add_argument('--wells', type=int, default=8)
    parser.add_argument('--budget', type=int, default=30)
    parser.add_argument('--noise', type=float, nargs='+', default=[0., .01, .03])
    parser.add_argument('--modes', choices=['evolution', 'random'], nargs='+', default=['evolution', 'random'])
    parser.add_argument('--cases', choices=list(TRUTHS), nargs='+', default=list(TRUTHS))
    parser.add_argument('--llm-ledgers', type=Path, nargs='+')
    args = parser.parse_args()
    if args.llm_ledgers and len(args.llm_ledgers) != len(args.seeds):
        parser.error('pass exactly one LLM ledger per seed')
    proposals = [()] * len(args.seeds)
    if args.llm_ledgers:
        proposals = [tuple(tuple(sorted(TERMS.index(t) for t in g)) for g in
                           json.loads(p.read_text(encoding='utf-8'))['accepted_graphs']) for p in args.llm_ledgers]
    runs = [r for seed, g in zip(args.seeds, proposals)
            for r in benchmark(seed, args.budget, args.wells, args.noise, args.modes, args.cases, g)]
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump({'wells_per_run': args.wells, 'independent_test_wells_per_run': 2, 'runs': runs}, handle, indent=2)
