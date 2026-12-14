"""Nested development-well evaluation against same-section references."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from paper2_drift_graph import Discovery, FIXED_GRAPHS, GRAPHS, TERMS, matched_random_seeds, path


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / 'output/knowledge_discovery/four_well_supplementary_experiments_20261101/自然段直接验证逐段预测_脱敏.csv'


def read_json(filename):
    return json.loads(filename.read_text(encoding='utf-8-sig'))


def regional_rate(training, sections):
    rates = []
    for well in training:
        chosen = [s for s in sections if s['well'] == well]
        rates.append(np.sum([s['true_EN_m'] for s in chosen], axis=0) /
                     sum(s['length_m'] for s in chosen))
    return np.mean(rates, axis=0)


def prediction_row(model, section, predicted):
    actual = np.asarray(section['true_EN_m'])
    observed, forecast = np.linalg.norm(actual), np.linalg.norm(predicted)
    angle = None
    if min(observed, forecast) >= .01:
        angle = float(np.rad2deg(np.arccos(np.clip(actual @ predicted / (observed*forecast), -1, 1))))
    return {'model': model, 'well': section['well_code'], 'interval': section['interval_id'],
            'layer': section['surface_top'], 'actual_E_m': actual[0], 'actual_N_m': actual[1],
            'predicted_E_m': predicted[0], 'predicted_N_m': predicted[1],
            'vector_squared_error_m2': float(np.sum((actual-predicted)**2)),
            'distance_abs_error_m': float(abs(observed-forecast)), 'direction_abs_error_deg': angle}


def summarize(rows):
    results = []
    for name in sorted({r['model'] for r in rows}):
        group = [r for r in rows if r['model'] == name]
        wells = {w: [r for r in group if r['well'] == w] for w in sorted({r['well'] for r in group})}

        def well_means(key):
            groups = [[r[key] for r in v if r[key] is not None] for v in wells.values()]
            return [float(np.mean(values)) for values in groups if values]

        mse = well_means('vector_squared_error_m2')
        angles = well_means('direction_abs_error_deg')
        results.append({'model': name, 'wells': len(wells), 'sections': len(group),
                        'vector_RMSE_m': float(np.sqrt(np.mean(mse))),
                        'distance_MAE_m': float(np.mean(well_means('distance_abs_error_m'))),
                        'azimuth_MAE_deg': float(np.mean(angles)) if angles else None,
                        'angle_defined_sections': sum(r['direction_abs_error_deg'] is not None for r in group),
                        'well_vector_RMSE_m': dict(zip(wells, np.sqrt(mse).tolist()))})
    return sorted(results, key=lambda r: r['vector_RMSE_m'])


def refit_references(sections, edges, training, testing):
    """Use the same controls when the available input posture changes."""
    import paper2_restore_four_wells_three_intervals_20261101 as reference

    base = reference.base
    train = set(training)
    gao_candidates = [c for c in base.candidates() if c['shape'] == 'identity']
    scored = []
    for candidate in gao_candidates:
        losses = []
        for inner in training:
            model = base.fit(edges, train - {inner}, candidate)
            losses.append(np.mean([np.linalg.norm(base.predict(s, model) - s['true_EN_m'])
                                   for s in sections if s['well'] == inner]))
        scored.append((float(np.mean(losses)), candidate))
    best = min(x[0] for x in scored)
    gao = min((c for score, c in scored if score <= best + 1e-9), key=lambda c: (abs(c['h']), c['h']))
    fitted_gao = base.fit(edges, train, gao)
    models = {kind: reference.fit(kind, edges, sections, train) for kind in reference.POOL}
    selected, _ = reference.select(edges, sections, train)
    predictions = []
    for s in testing:
        predictions.append(prediction_row('geometry', s, np.asarray(s['initial_tangent'][:2])*s['length_m']))
        predictions.append(prediction_row('gao_natural', s, base.predict(s, fitted_gao)))
        predictions.extend(prediction_row(kind, s, reference.natural_predict(s, model)) for kind, model in models.items())
        predictions.append(prediction_row('training_selected', s, reference.natural_predict(s, models[selected])))
    return predictions


def validate(sections, edges, seed, budget, proposals=()):
    codes = {s['well']: s['well_code'] for s in sections}
    sections = [{**s, 'interval_id': s['interval_id'].replace(s['well'] + ':', codes[s['well']] + ':', 1)}
                for s in sections]
    edges = [{**e, 'interval_id': e['interval_id'].replace(e['well'] + ':', codes[e['well']] + ':', 1)}
             for e in edges]
    by_id = {s['interval_id']: s for s in sections}
    engine = Discovery(sections, edges)
    predictions, ledger = [], []
    available_pose = ['initial_tangent_available_MD_m' in s for s in sections]
    if any(available_pose) != all(available_pose):
        raise ValueError('Mixed start posture conventions')
    if not all(available_pose):
        with LEGACY.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                s = by_id[row['interval_id']]
                expected = (float(row['true_E_m']), float(row['true_N_m']))
                if (s['well_code'] != row['well_code'] or
                        not np.allclose(s['true_EN_m'], expected, rtol=0, atol=1e-9) or
                        not np.isclose(s['length_m'], float(row['length_m']), rtol=0, atol=1e-9)):
                    raise ValueError('Legacy baseline does not match the current response')
                predictions.append(prediction_row(row['model'], s, [float(row['pred_E_m']), float(row['pred_N_m'])]))
        for model in {r['model'] for r in predictions}:
            ids = [r['interval'] for r in predictions if r['model'] == model]
            if len(ids) != len(by_id) or set(ids) != set(by_id):
                raise ValueError(f'Legacy baseline coverage differs for {model}')
    for held in engine.wells:
        training = tuple(w for w in engine.wells if w != held)
        testing = [s for s in sections if s['well'] == held]
        if all(available_pose):
            predictions.extend(refit_references(sections, edges, training, testing))
        rate = regional_rate(training, sections)
        for s in testing:
            predictions.append(prediction_row('regional_mean_drift', s, rate*s['length_m']))
        designs = [('graph_evolution', 'evolution', budget, ()), ('grammar_random', 'random', budget, ()),
                   ('grammar_enumeration', 'random', len(GRAPHS), ())]
        if proposals:
            designs.extend([('llm_seeded_graph_evolution', 'evolution', budget, proposals),
                            ('random_seeded_graph_evolution', 'evolution', budget, matched_random_seeds(proposals, seed))])
        for label, mode, count, seeds in designs:
            graph, scores = engine.search(training, mode, count, seed, proposals=seeds)
            coefficients = engine.fit(training, graph)
            for s in testing:
                predictions.append(prediction_row(label, s, path(s, graph, coefficients)))
            ledger.append({'held_out_well': codes[held], 'train_wells': [codes[w] for w in training],
                           'method': label, 'terms': [TERMS[i] for i in graph],
                           'coefficients_per_m': coefficients.tolist(), 'inner_vector_RMSE_m': scores[graph],
                           'evaluated': [{'terms': [TERMS[i] for i in g], 'inner_vector_RMSE_m': v if np.isfinite(v) else None}
                                         for g, v in scores.items()]})
        print(f'Development fold {codes[held]} complete', flush=True)
    return predictions, ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=35)
    parser.add_argument('--budget', type=int, default=30)
    parser.add_argument('--llm-ledger', type=Path)
    args = parser.parse_args()
    if not len(FIXED_GRAPHS) <= args.budget <= len(GRAPHS):
        parser.error(f'budget must be between {len(FIXED_GRAPHS)} and {len(GRAPHS)}')
    file_names = ['验证自然段与独立输入.json', '训练曲率观测.json']
    source = [args.input / 'internal' / p for p in file_names]
    proposals = ()
    if args.llm_ledger:
        source.append(args.llm_ledger)
        proposals = tuple(tuple(sorted(TERMS.index(name) for name in g))
                          for g in read_json(args.llm_ledger)['accepted_graphs'])
        if any(g not in GRAPHS for g in proposals) or len(proposals) + 3 > args.budget:
            raise ValueError('LLM proposals violate the frozen grammar or budget')
    sections, edges = map(read_json, source[:2])
    rows, ledger = validate(sections, edges, args.seed, args.budget, proposals)
    results = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    causal_pose = all('initial_tangent_available_MD_m' in s for s in sections)
    for name, obj in [('folds.json', ledger), ('metrics.json', results), ('protocol.json', {
        'scope': 'previously analysed development wells, nested whole-well evaluation',
        'seed': args.seed, 'unique_budget': args.budget, 'llm_seed_count': len(proposals),
        'selection': 'minimum terms within 0.02 m of best inner equal-well endpoint vector RMSE',
        'reference_predictions': 'refitted in the same folds at available start posture' if causal_pose else 'frozen matched development predictions',
        'inputs_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source if causal_pose else [*source, LEGACY])},
    })]:
        (args.output/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps(results, indent=2))
