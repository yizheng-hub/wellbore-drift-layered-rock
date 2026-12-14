"""Measure the incremental value of bedding geometry over regional drift."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from paper2_drift_graph import Discovery, TERMS, path
from paper2_graph_field_validation import prediction_row, read_json, regional_rate, summarize


# Fixed beforehand for this development experiment. Vertical-only curvature is
# a bedding-free physical reference, assigned to both nested searches.
GRAPHS = ((), (2,), (0,), (0, 1), (0, 2), (0, 3), (0, 5), (0, 1, 3), (0, 1, 5))
WEIGHTS = (0., .25, .5, 1.)
ROTATIONS = (0, 90, 180, 270)
TOLERANCE_M = .02


def mean_by_well(sections, features):
    lengths = np.asarray([s['length_m'] for s in sections])
    ids = np.asarray([s['well'] for s in sections])
    return np.mean([np.average(features[ids == w], axis=0, weights=lengths[ids == w])
                    for w in sorted(set(ids))], axis=0)


def anchor(sections, background, t_mean, q_mean, alpha, beta, q):
    length = np.asarray([s['length_m'] for s in sections])[:, None]
    tangent = np.asarray([s['initial_tangent'][:2] for s in sections])
    return length * (background + alpha*(tangent - t_mean) + beta*(q - q_mean))


def rotate_bedding(sections, edges, degrees):
    # Down-dip is measured clockwise from north. Trajectory and operations stay fixed.
    theta = np.deg2rad(degrees)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    new_sections = [{**r, 'normal': rotation @ r['normal'],
                     'down_dip_azimuth_deg': (r['down_dip_azimuth_deg'] + degrees) % 360}
                    for r in sections]
    new_edges = [{**e, 'normal': rotation @ e['normal']} for e in edges]
    return new_sections, new_edges


def evaluate(sections, edges, rotation):
    sections, edges = rotate_bedding(sections, edges, rotation)
    engine = Discovery(sections, edges)

    @lru_cache(maxsize=None)
    def subset(wells):
        return tuple(s for s in sections if s['well'] in wells)

    @lru_cache(maxsize=None)
    def regional(training):
        rows = subset(training)
        return regional_rate(training, rows), mean_by_well(rows, np.asarray([s['initial_tangent'][:2] for s in rows]))

    @lru_cache(maxsize=None)
    def curvature_response(training, predicting, graph):
        rows = subset(predicting)
        if not graph:
            return np.zeros((len(rows), 2))
        coefs = engine.fit(training, graph)
        if coefs is None:
            return None
        return np.array([path(s, graph, coefs)/s['length_m'] - np.asarray(s['initial_tangent'][:2]) for s in rows])

    def forecast(training, well, graph, alpha, beta):
        background, t_mean = regional(training)
        q_train = curvature_response(training, training, graph)
        q_test = curvature_response(training, (well,), graph)
        if q_train is None or q_test is None:
            return None
        return anchor(subset((well,)), background, t_mean,
                      mean_by_well(subset(training), q_train), alpha, beta, q_test)

    options = [(g, a, b) for g in GRAPHS for a in WEIGHTS for b in (WEIGHTS[1:] if g else (0.,))]
    codes = {s['well']: s['well_code'] for s in sections}
    predictions, ledger = [], []
    for held in engine.wells:
        training = tuple(w for w in engine.wells if w != held)
        registry = []
        for graph, a, b in options:
            val_errors = []
            if graph and engine.fit(training, graph) is None:
                continue
            for inner in training:
                inner_train = tuple(w for w in training if w != inner)
                result = forecast(inner_train, inner, graph, a, b)
                if result is None:
                    break
                actual = np.asarray([s['true_EN_m'] for s in subset((inner,))])
                val_errors.append(np.mean(np.sum((result - actual)**2, axis=1)))
            if len(val_errors) == len(training):
                registry.append((graph, a, b, float(np.sqrt(np.mean(val_errors)))))

        def select(candidates):
            minimum = min(x[3] for x in candidates)
            return min((x for x in candidates if x[3] <= minimum + TOLERANCE_M),
                       key=lambda x: (len(x[0]) + (x[1] > 0), x[3], x[1], x[2], x[0]))

        no_bedding = [x for x in registry if x[0] in ((), (2,))]
        models = {
            'regional_mean_drift': next(x for x in registry if x[:3] == ((), 0., 0.)),
            'regional_plus_pose_vertical': select(no_bedding),
            f'regional_plus_geology_{rotation}deg': select(registry),
            f'regional_forced_geology_{rotation}deg': select([x for x in registry if x[0] not in ((), (2,))]),
            f'regional_no_pose_correction_{rotation}deg': select([x for x in registry if x[1] == 0.]),
        }
        for model, (graph, a, b, error) in models.items():
            if rotation and model in ('regional_mean_drift', 'regional_plus_pose_vertical'):
                continue
            values = forecast(training, held, graph, a, b)
            for s, predicted in zip(subset((held,)), values):
                clean = {**s, 'interval_id': s['interval_id'].replace(held + ':', codes[held] + ':', 1)}
                predictions.append(prediction_row(model, clean, predicted))
            ledger.append({'model': model, 'held_out_well': codes[held], 'training_wells': [codes[w] for w in training],
                           'terms': [TERMS[j] for j in graph], 'alpha_pose': a, 'beta_curvature': b,
                           'curvature_coefficients_per_m': engine.fit(training, graph).tolist(),
                           'inner_vector_RMSE_m': error})
    return predictions, ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sources = [args.input / 'internal' / name for name in ('验证自然段与独立输入.json', '训练曲率观测.json')]
    sections, edges = map(read_json, sources)
    rows, folds = [], []
    for angle in ROTATIONS:
        pred, ledger = evaluate(sections, edges, angle)
        rows.extend(pred)
        folds.extend(ledger)
        print(f'Bedding direction control {angle} degrees complete', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payloads = {'metrics': summarize(rows), 'folds': folds, 'protocol': {
        'rotations_clockwise_degrees': ROTATIONS, 'weight_grid': WEIGHTS, 'selection_tolerance_m': TOLERANCE_M,
        'graphs': [[TERMS[i] for i in g] for g in GRAPHS],
        'scope': 'previously analysed development wells with nested whole-well selection',
        'inputs_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }}
    for name, obj in payloads.items():
        (args.output/f'{name}.json').write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
