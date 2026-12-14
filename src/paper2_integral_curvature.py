"""Calibrate the existing drift grammar with integral observation equations."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from paper2_drift_graph import Discovery, TERMS, fields, path, strike
from paper2_drift_synthetic import TRUTHS, generate
from paper2_graph_field_validation import prediction_row, read_json, refit_references, regional_rate, summarize


NODES = np.array([-(3/5)**.5, 0., (3/5)**.5])
QUAD_WEIGHTS = np.array([5/9, 8/9, 5/9])
FORMS = ('point_curvature', 'weak_tangent', 'integrated_displacement')


def endpoint_tangents(edge):
    if 't_start' in edge:
        return np.asarray(edge['t_start']), np.asarray(edge['t_end'])
    # The old ledger keeps the start tangent and the two orthogonal components
    # of its measured increment. Near-vertical consecutive tangents have a
    # positive dot product, fixing the longitudinal component of the end pose.
    a = np.asarray(edge['t'])
    cross_plane = edge['ds']*(edge['ki']*np.asarray(edge['ei']) + edge['ka']*np.asarray(edge['ea']))
    squared = cross_plane @ cross_plane
    if squared >= 1.:
        raise ValueError('Tangent increment outside the near-vertical regime')
    return a, a*np.sqrt(1.-squared) + cross_plane


def quadrature(section, edges, lo, hi, form):
    design = np.zeros((len(TERMS), 3))
    target = np.zeros(3)
    area = 0.
    thickness = hi-lo
    normal = np.asarray(section['normal'])
    horizontal_strike = strike(section['down_dip_azimuth_deg'])
    for edge in edges:
        start, stop = edge['MD_start'], edge['MD_end']
        a, b = max(lo, start), min(hi, stop)
        if b <= a:
            continue
        ta, tb = endpoint_tangents(edge)
        for node, w in zip(NODES, QUAD_WEIGHTS):
            z = (a+b)/2 + node*(b-a)/2
            weight = w*(b-a)/2
            p = (z-start)/(stop-start)
            t = (1-p)*ta + p*tb
            t /= np.linalg.norm(t)
            f = fields(t, normal, horizontal_strike, edge['wob'], edge['rpm'])
            if form == 'weak_tangent':
                u = (z-lo)/thickness
                phi = u*u*(1-u)**2
                dphi = 2*u*(1-u)*(1-2*u)/thickness
                design += weight*phi*f
                target -= weight*dphi*t
                area += weight*phi
            else:
                design += weight*(hi-z)*f
    if form == 'weak_tangent':
        return design/area, target/area
    target = np.asarray(section['true_EN_m']) - thickness*endpoint_tangents(edges[0])[0][:2]
    return design[:, :2], target


class IntegralDiscovery(Discovery):
    def __init__(self, sections, edges, form):
        self.sections = sections
        self.wells = tuple(sorted({s['well'] for s in sections}))
        by_interval = defaultdict(list)
        for edge in edges:
            by_interval[edge['interval_id']].append(edge)
        by_well = defaultdict(list)
        for s in sections:
            records = sorted(by_interval[s['interval_id']], key=lambda e: e['MD_start'])
            lo, hi = records[0]['MD_start'], records[-1]['MD_end']
            length = hi-lo
            if abs(length-s['length_m']) > 1e-6 or any(abs(a['MD_end']-b['MD_start']) > 1e-6
                                                        for a, b in zip(records, records[1:])):
                raise ValueError('Calibration window is not covered by one continuous section')
            parts = int(np.ceil(length/240.)) if form == 'weak_tangent' else 1
            cuts = np.linspace(lo, hi, parts+1)
            for a, b in zip(cuts, cuts[1:]):
                x, y = quadrature(s, records, a, b, form)
                by_well[s['well']].append((x, y, b-a if form == 'weak_tangent' else 1.))
        self.arrays = {}
        for well, points in by_well.items():
            x, y, weights = [np.array(z) for z in zip(*points)]
            self.arrays[well] = (x, y, np.sqrt(weights/weights.sum()))


def engines(sections, edges):
    return [Discovery(sections, edges)] + [IntegralDiscovery(sections, edges, f) for f in FORMS[1:]]


def field_trial(sections, edges):
    engines_by_form = engines(sections, edges)
    codes = {s['well']: s['well_code'] for s in sections}
    predictions, runs = [], []
    for held in engines_by_form[0].wells:
        training = tuple(sorted(set(codes)-{held}))
        testing = [{**s, 'interval_id': s['interval_id'].replace(held+':', codes[held]+':', 1)}
                   for s in sections if s['well'] == held]
        references = refit_references(sections, edges, training, testing)
        predictions.extend(references)
        rate = regional_rate(training, sections)
        predictions.extend(prediction_row('regional_mean_drift', s, rate*s['length_m']) for s in testing)
        for form, engine in zip(FORMS, engines_by_form):
            chosen, scores = engine.search(training, 'random', 30, 35)
            for label, graph in [('fixed_normal_strike', (0, 1)), ('selected', chosen)]:
                coefs = engine.fit(training, graph)
                method = form+'_'+label
                predictions.extend(prediction_row(method, s, path(s, graph, coefs)) for s in testing)
                runs.append({'held_out_well': codes[held], 'training_wells': [codes[w] for w in training],
                             'model': method, 'terms': [TERMS[i] for i in graph],
                             'coefficients_per_m': coefs.tolist(), 'inner_vector_RMSE_m': scores[graph],
                             'budget': len(scores), 'evaluated': [[TERMS[i] for i in g] for g in scores]})
        print(f'{codes[held]} integral calibration comparison complete', flush=True)
    return predictions, runs


def synthetic_trial():
    results = []
    for case, truth in TRUTHS.items():
        coef_true = np.asarray([.00025] + ([-.003] if len(truth) > 1 else []) +
                               ([.00065] if len(truth) > 2 else []))
        for seed in (35, 52, 104):
            for noise in (0., .01, .03):
                sections, edges = generate(case, seed, noise, 8)
                sections = [{**s, 'length_m': s['profiles'][-1]['hi']} for s in sections]
                for method, engine in zip(FORMS, engines(sections, edges)):
                    training, testing = engine.wells[:-2], engine.wells[-2:]
                    c = engine.fit(training, truth)
                    rmse = np.sqrt(np.mean([np.mean([np.sum((path(s, truth, c)-s['true_EN_m'])**2)
                                                     for s in sections if s['well'] == well]) for well in testing]))
                    results.append({'truth': case, 'seed': seed, 'noise_deg': noise, 'calibration': method,
                                    'known_coefficients_per_m': coef_true.tolist(), 'fitted_coefficients_per_m': c.tolist(),
                                    'coefficient_relative_l2_error': float(np.linalg.norm(c-coef_true)/np.linalg.norm(coef_true)),
                                    'held_out_vector_RMSE_m': float(rmse)})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    inputs = [args.input/'internal'/p for p in ('验证自然段与独立输入.json', '训练曲率观测.json')]
    s, e = map(read_json, inputs)
    if any('initial_tangent_available_MD_m' not in r for r in s):
        raise ValueError('Field comparison requires audited, depth-available starting posture')
    predictions, choices = field_trial(s, e)
    synth = synthetic_trial()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    protocol = {'scope': 'retrospective development wells', 'search_strategy': 'matched 30 distinct grammar structures',
                'synthetic_scope': 'coefficient estimation with fixed true structure, two independent simulated wells per run',
                'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'inputs_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    for filename, data in [('metrics', summarize(predictions)), ('synthetic', synth), ('folds', choices), ('protocol', protocol)]:
        (args.output/f'{filename}.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
