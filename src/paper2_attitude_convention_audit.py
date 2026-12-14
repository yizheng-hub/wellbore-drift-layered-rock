"""Check bedding bearing polarity from survey registration and horizon geometry."""

import argparse
import csv
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_drift_graph import Discovery
from paper2_drift_incremental import rotate_bedding
from paper2_graph_field_validation import read_json


def azimuth(east_north):
    return float(np.rad2deg(np.arctan2(*east_north)) % 360.)


def angular_gap(a, b):
    return float(abs((a-b+180.) % 360. - 180.))


def register_axes(sections, attitudes):
    nodes, sources = legacy.raw_nodes(sections)
    by_well = defaultdict(set)
    rows = []
    for section in sections:
        by_well[(section['well'], section['well_code'])].add((section['source_file'], section['sheet']))
    for (well, code), surveys in sorted(by_well.items()):
        for n, source in enumerate(sorted(surveys), 1):
            points = []
            for v in attitudes[well].values():
                if v['MD'] is None or v['X'] is None or v['Y'] is None:
                    continue
                try:
                    ref = legacy.interpolate_node(nodes[source], v['MD'])
                except AssertionError:
                    continue
                points.append(([v['X'], v['Y']], [ref['E'], ref['N']]))
            if len(points) < 3:
                continue
            xy, en = (np.asarray(a, dtype=float) for a in zip(*points))
            for swap, east_sign, north_sign in product((False, True), (1, -1), (1, -1)):
                aligned = (xy[:, ::-1] if swap else xy) * [east_sign, north_sign]
                translations = aligned-en
                residual = np.linalg.norm(translations-np.median(translations, axis=0), axis=1)
                rows.append({'well_code': code, 'survey_number': n, 'interface_pairs': len(points),
                             'swap_xy': swap, 'sign_e': east_sign, 'sign_n': north_sign,
                             'median_axis_residual_m': float(np.median(residual)),
                             'max_axis_residual_m': float(residual.max())})
    groups = defaultdict(list)
    for row in rows:
        groups[(row['well_code'], row['survey_number'])].append(row)
    reference = [min(rs, key=lambda x: x['median_axis_residual_m']) for rs in groups.values()]
    return reference, rows, [s['sha256'] for s in sources]


def horizon_planes(attitudes, sections):
    ids = {s['well']: s['well_code'] for s in sections}
    model_support = {(s['well'], s['surface_top']) for s in sections}
    horizon = defaultdict(dict)
    for well, entries in attitudes.items():
        for name, v in entries.items():
            if all(isinstance(v[key], (int, float)) for key in ('X', 'Y', 'Z', 'dip', 'dip_azimuth')):
                horizon[name][well] = v
    for name, by_well in sorted(horizon.items()):
        for well, v in sorted(by_well.items()):
            others = np.array([[s['X']-v['X'], s['Y']-v['Y'], s['Z']] for w, s in by_well.items() if w != well])
            if len(others) < 4:
                continue
            by_distance = others[np.argsort(np.linalg.norm(others[:, :2], axis=1))]
            for k in (4, 6, 8):
                if len(others) < k:
                    continue
                nearby = by_distance[:k]
                xy = nearby[:, :2] - np.mean(nearby[:, :2], axis=0)
                z = nearby[:, 2] - np.mean(nearby[:, 2])
                condition = np.linalg.cond(xy)
                if not np.isfinite(condition) or condition > 20.:
                    continue
                dz = np.linalg.lstsq(xy, z, rcond=None)[0]
                inclination = np.rad2deg(np.arctan(np.linalg.norm(dz)))
                if inclination < .1:
                    continue
                bearing = azimuth(-dz)
                yield {'well_code': ids.get(well, 'other'), 'layer': name, 'neighbors': k,
                       'matches_development_section': (well, name) in model_support,
                       'neighborhood_radius_m': float(np.linalg.norm(nearby[-1, :2])),
                       'local_plane_condition': float(condition), 'plane_slope_deg': float(inclination),
                       'plane_down_dip_deg': bearing, 'workbook_dip_azimuth_deg': v['dip_azimuth'],
                       'reported_bearing_gap_deg': angular_gap(bearing, v['dip_azimuth']),
                       'reversed_bearing_gap_deg': angular_gap(bearing, v['dip_azimuth']+180.)}


def reversal_alias(sections, edges):
    rotated_sections, rotated_edges = rotate_bedding(sections, edges, 180)
    original, rotated = Discovery(sections, edges), Discovery(rotated_sections, rotated_edges)
    ids = {s['well']: s['well_code'] for s in sections}
    report = []
    for held in original.wells:
        train = tuple(w for w in original.wells if w != held)
        source_features, rotated_features = [np.concatenate([engine.arrays[w][0][:, :2, :2] *
                                                             engine.arrays[w][2][:, None, None] for w in train])
                                             for engine in (original, rotated)]
        cosine = [float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)))
                  for a, b in zip(source_features.transpose(1, 0, 2), rotated_features.transpose(1, 0, 2))]
        report.append({'held_out_well': ids[held], 'normal_horizontal_feature_cosine': cosine[0],
                       'strike_horizontal_feature_cosine': cosine[1],
                       'original_coefficients_per_m': original.fit(train, (0, 1)).tolist(),
                       'rotated_coefficients_per_m': rotated.fit(train, (0, 1)).tolist()})
    return report


def summarize_planes(planes):
    stats = []
    for k in (4, 6, 8):
        group = [r for r in planes if r['neighbors'] == k]
        for scope, rows in [('all', group), ('development_horizons', [r for r in group if r['matches_development_section']])]:
            good = [r['reported_bearing_gap_deg'] for r in rows]
            bad = [r['reversed_bearing_gap_deg'] for r in rows]
            stats.append({'scope': scope, 'neighbors': k, 'pairs': len(good),
                          'median_reported_gap_deg': float(np.median(good)),
                          'median_reversed_gap_deg': float(np.median(bad)),
                          'reported_closer_fraction': float(np.mean(np.array(good) < np.array(bad)))})
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = args.input/'internal'
    sections, edges = (read_json(data/p) for p in ('验证自然段与独立输入.json', '训练曲率观测.json'))
    source, attitudes = legacy.attitude()
    best, axis_options, survey_hashes = register_axes(sections, attitudes)
    planes = list(horizon_planes(attitudes, sections))
    summary = {'source_attitude_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'survey_sha256': survey_hashes, 'axis_registration': best,
               'local_horizon_planes': summarize_planes(planes), 'azimuth_reversal_alias': reversal_alias(sections, edges),
               'scope': 'diagnostic registration and horizon gradient in existing workbook, without using drift model error; no absolute north datum certification'}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('survey_axis_options', axis_options), ('horizon_gradient_checks', planes)]:
        with (args.output/f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
