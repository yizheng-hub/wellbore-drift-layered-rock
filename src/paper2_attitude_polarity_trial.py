"""Test the directional bedding term separately from the reversal-invariant response."""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np

from paper2_drift_graph import Discovery, fit_arrays, path
from paper2_drift_incremental import rotate_bedding
from paper2_graph_field_validation import prediction_row, read_json, regional_rate, summarize


def decompose(original, reversed_bed):
    """Columns are reversal-even normal, reversal-odd normal, and strike."""
    normal = original[:, 0]
    opposite = reversed_bed[:, 0]
    return np.stack(((normal+opposite)/2, (normal-opposite)/2, original[:, 1]), axis=1)


def fit_and_score(sections, edges, well_flips):
    rotated_sections, rotated_edges = rotate_bedding(sections, edges, 180)
    a, b = Discovery(sections, edges), Discovery(rotated_sections, rotated_edges)
    rows = {'axial_response': (0, 2), 'oriented_response': (0, 1, 2)}
    codes = {s['well']: s['well_code'] for s in sections}
    arrays = {}
    forecasters = {r['interval_id']: r for r in rotated_sections if r['well_code'] in well_flips}
    for well in a.wells:
        x, y, weights = a.arrays[well]
        vectors = decompose(x, b.arrays[well][0])
        if codes[well] in well_flips:
            vectors[:, 1] *= -1.
        arrays[well] = vectors, y, weights

    @lru_cache(maxsize=None)
    def fit(training, columns):
        x, y, w = [np.concatenate(parts) for parts in zip(*(arrays[i] for i in training))]
        selected = fit_arrays(x, y, w, columns)
        if selected is None:
            raise ValueError('Cannot identify parity coefficients on training wells')
        output = np.zeros(3)
        output[list(columns)] = selected
        return output

    predictions, fits = [], []
    for held in a.wells:
        training = tuple(w for w in a.wells if w != held)
        selected = [s for s in sections if s['well'] == held]
        background = regional_rate(training, sections)
        for name, cols in rows.items():
            even, odd, strike = fit(training, cols)
            fits.append({'model': name, 'held_out_well': codes[held], 'training_wells': [codes[w] for w in training],
                         'even_normal_per_m': even, 'odd_normal_per_m': odd, 'strike_per_m': strike})
            for s in selected:
                dest = forecasters.get(s['interval_id'], s)
                lo, hi = dest['profiles'][0]['lo'], dest['profiles'][-1]['hi']
                grid = np.linspace(lo, hi, int(np.ceil(s['length_m']/2.)) + 1)[1:]
                state = path(dest, (1,), [strike], at=grid, max_step=10., normal_parity=(even, odd))
                t = np.vstack((dest['initial_tangent'], state[:, :3]))
                inc = float(np.rad2deg(np.max(np.arctan2(np.linalg.norm(t[:, :2], axis=1), t[:, 2]))))
                en = state[-1, 3:5]
                safe = {**s, 'interval_id': s['interval_id'].replace(held+':', codes[held]+':', 1)}
                predictions.append(prediction_row(name, safe, en))
                fallback = prediction_row(name+'_domain_fallback', safe, s['length_m']*background if inc > 3. else en)
                fallback['used_regional_fallback'] = inc > 3.
                predictions.append(fallback)
        for s in selected:
            safe = {**s, 'interval_id': s['interval_id'].replace(held+':', codes[held]+':', 1)}
            predictions.append(prediction_row('regional_mean_drift', safe, background*s['length_m']))
    return predictions, fits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = args.input/'internal'
    sections, edges = (read_json(data/p) for p in ('验证自然段与独立输入.json', '训练曲率观测.json'))
    codes = sorted({s['well_code'] for s in sections})
    study, seen = [], defaultdict(list)
    original, fits = fit_and_score(sections, edges, set())
    # Inverting every orientation is equivalent to changing the sign of a shared
    # odd coefficient. Fix the first well and enumerate the remaining relative signs.
    for signs in product((False, True), repeat=len(codes)-1):
        changed = {w for w, flag in zip(codes[1:], signs) if flag}
        predictions, _ = fit_and_score(sections, edges, changed) if changed else (original, fits)
        models = summarize(predictions)
        for m in models:
            key = m['model']
            seen[key].append(m['vector_RMSE_m'])
            if key.endswith('_fallback'):
                m['fallback_sections'] = sum(r.get('used_regional_fallback', False) for r in predictions if r['model']==key)
        study.append({'reversed_wells': sorted(changed), 'metrics': models})
    if np.ptp(seen['axial_response']) > 1e-10 or np.ptp(seen['axial_response_domain_fallback']) > 1e-10:
        raise RuntimeError('A polarity reversal altered the axial-only model')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(original[0])+['used_regional_fallback'])
        writer.writeheader()
        writer.writerows(original)
    for name, out in [('folds', fits), ('polarity_controls', study)]:
        (args.output/f'{name}.json').write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')
