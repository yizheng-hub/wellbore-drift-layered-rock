"""Check observed survey closure and the near-vertical domain of frozen candidates."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from paper2_drift_graph import Discovery, TERMS, path
from paper2_drift_incremental import rotate_bedding
from paper2_graph_field_validation import prediction_row, read_json, regional_rate, summarize
from paper2_integral_curvature import endpoint_tangents


def minimum_curvature_delta(edge):
    a, b = endpoint_tangents(edge)
    angle = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
    ratio = 1. if angle < 1e-12 else 2*np.tan(angle/2)/angle
    return .5*edge['ds']*ratio*(a[:2]+b[:2])


def audit(sections, edges, choices, tilt_cutoff=3.):
    sections = [{**s, 'interval_safe': s['interval_id'].replace(s['well']+':', s['well_code']+':', 1)}
                for s in sections]
    edges_by_interval = defaultdict(list)
    for edge in edges:
        edges_by_interval[edge['interval_id']].append(edge)
    measured = []
    for s in sections:
        integral = np.sum([minimum_curvature_delta(e) for e in edges_by_interval[s['interval_id']]], axis=0)
        measured.append({'well_code': s['well_code'], 'interval': s['interval_safe'],
                         'length_m': s['length_m'], 'survey_geometry_gap_m': float(np.linalg.norm(integral-s['true_EN_m']))})
    by_well = defaultdict(list)
    for row in measured:
        by_well[row['well_code']].append(row['survey_geometry_gap_m']**2)
    closure = {'scope': 'consistency of trajectory geometry and coordinate labels, which can share a survey source',
               'equal_well_geometry_gap_RMSE_m': float(np.sqrt(np.mean([np.mean(x) for x in by_well.values()]))),
               'maximum_section_geometry_gap_m': max(x['survey_geometry_gap_m'] for x in measured)}

    records, predictions = [], []
    for model in choices:
        held = model['held_out_well']
        testing = [s for s in sections if s['well_code'] == held]
        training = tuple(sorted({s['well'] for s in sections if s['well_code'] in model['training_wells']}))
        if any(s['well'] in training for s in testing):
            raise ValueError('Training contains the held-out well')
        rate = regional_rate(training, sections)
        graph = tuple(TERMS.index(t) for t in model['terms'])
        coefficients = model['coefficients_per_m']
        for s in testing:
            start_md, end_md = s['profiles'][0]['lo'], s['profiles'][-1]['hi']
            grid = np.linspace(start_md, end_md, int(np.ceil(s['length_m']/2.))+1)[1:]
            states = path(s, graph, coefficients, at=grid, max_step=10.)
            if states.shape != (len(grid), 6):
                raise ValueError('Forecast profile does not cover the domain-check grid')
            t = np.vstack((s['initial_tangent'], states[:, :3]))
            tilt = np.rad2deg(np.arctan2(np.linalg.norm(t[:, :2], axis=1), t[:, 2]))
            beyond = np.flatnonzero(tilt > tilt_cutoff)
            point = int(beyond[0]) if len(beyond) else None
            fallback = point is not None
            pred = rate*s['length_m'] if fallback else states[-1, 3:5]
            safe = {**s, 'interval_id': s['interval_safe']}
            predictions.append(prediction_row(model['model']+'_domain_fallback', safe, pred))
            records.append({'well_code': held, 'interval': s['interval_safe'], 'model': model['model'],
                            'max_predicted_tilt_deg': float(tilt.max()),
                            'first_above_domain_m_from_start': None if point is None else float(np.r_[start_md, grid][point]-start_md),
                            'regional_fallback': fallback})
    covered = {m: {'sections': len(r), 'used_regional_fallback': sum(x['regional_fallback'] for x in r)}
               for m in sorted({x['model'] for x in records}) if (r := [x for x in records if x['model'] == m])}
    return closure, measured, covered, records, summarize(predictions)


def rotation_sensitivity(sections, edges):
    codes = {s['well']: s['well_code'] for s in sections}
    study = []
    for degrees in (0, 90, 180, 270):
        turn_sections, turn_edges = rotate_bedding(sections, edges, degrees)
        engine = Discovery(turn_sections, turn_edges)
        graph = (0, 1)
        choices = []
        for held in engine.wells:
            train = tuple(w for w in engine.wells if w != held)
            choices.append({'model': 'normal_strike', 'held_out_well': codes[held],
                            'training_wells': [codes[w] for w in train], 'terms': [TERMS[i] for i in graph],
                            'coefficients_per_m': engine.fit(train, graph).tolist()})
        for limit in (2.5, 3., 3.5):
            _, _, coverage, records, metrics = audit(turn_sections, turn_edges, choices, limit)
            study.append({'bed_rotation_deg': degrees, 'tilt_cutoff_deg': limit, **metrics[0],
                          'coverage': coverage['normal_strike'],
                          'fallback_intervals': [r['interval'] for r in records if r['regional_fallback']]})
    return study


def component_controls(sections, edges):
    codes = {s['well']: s['well_code'] for s in sections}
    engine = Discovery(sections, edges)
    choices = []
    for held in engine.wells:
        training = tuple(w for w in engine.wells if w != held)
        for name, graph in [('initial_tangent_only', ()), ('normal_only', (0,)),
                            ('strike_only', (1,)), ('vertical_only', (2,))]:
            choices.append({'model': name, 'held_out_well': codes[held],
                            'training_wells': [codes[w] for w in training], 'terms': [TERMS[i] for i in graph],
                            'coefficients_per_m': engine.fit(training, graph).tolist()})
    _, _, coverage, _, metrics = audit(sections, edges, choices)
    return {'coverage': coverage, 'metrics': metrics}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('choices', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rotation-sensitivity', action='store_true')
    args = parser.parse_args()
    data = args.input / 'internal'
    sections, edges = (read_json(data/p) for p in ('验证自然段与独立输入.json', '训练曲率观测.json'))
    results = audit(sections, edges, read_json(args.choices))
    closure, measured, coverage, records, metrics = results
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('survey_consistency', measured), ('domain_checks', records)]:
        with (args.output/f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {'survey_consistency': closure, 'coverage': coverage, 'fallback_metrics': metrics,
               'fallback_rule': 'If predicted inclination exceeds 3 degrees on a 2 m grid, route the entire interval to regional mean.'}
    if args.rotation_sensitivity:
        summary['rotation_and_cutoff_sensitivity'] = rotation_sensitivity(sections, edges)
        summary['component_controls'] = component_controls(sections, edges)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))
