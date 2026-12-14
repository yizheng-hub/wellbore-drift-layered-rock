"""Rebuild section-start posture using same-source stations available by start MD."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
from paper2_graph_field_validation import read_json


def previous_station(nodes, md):
    eligible = [r for r in nodes if r['MD'] <= md]
    if not eligible or not eligible[-1]['valid'] or md - eligible[-1]['MD'] > 30. + legacy.EPS:
        raise ValueError('No valid same-source station in the preceding 30 m')
    return eligible[-1]


def replace_poses(sections, nodes):
    converted, audit = [], []
    for old in sections:
        seq = nodes[(old['source_file'], old['sheet'])]
        md = old['start_MD_m']
        raw = previous_station(seq, md)
        lookup = {q['row']: q for q in seq}
        original_depths = [lookup[r]['MD'] for r in old['start_bracket_rows']]
        t = legacy.tangent(raw['DEVI'], raw['AZIM'])
        delta_deg = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(t, old['initial_tangent'])),
                                         t @ old['initial_tangent']))
        converted.append({**old, 'initial_tangent': t.tolist(), 'start_bracket_rows': [raw['row']],
                          'initial_tangent_available_MD_m': raw['MD']})
        audit.append({'well_code': old['well_code'],
                      'interval': old['interval_id'].replace(old['well'] + ':', old['well_code'] + ':', 1),
                      'original_used_station_beyond_start': max(original_depths) > md,
                      'lag_m': md - raw['MD'], 'post_start_original_station_md_offset_m': max(0., max(original_depths) - md),
                      'pose_vector_angle_change_deg': float(delta_deg), 'available_inclination_deg': raw['DEVI']})
    return converted, audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw_sections = '验证自然段与独立输入.json'
    raw_edges = '训练曲率观测.json'
    sections = read_json(args.input / 'internal' / raw_sections)
    edges = read_json(args.input / 'internal' / raw_edges)
    nodes, checks = legacy.raw_nodes(sections)
    converted, audit = replace_poses(sections, nodes)
    summary = {'sections': len(sections), 'wells': len({s['well'] for s in sections}),
               'original_start_pose_used_post_start_station': sum(x['original_used_station_beyond_start'] for x in audit),
               'maximum_lag_m': max(x['lag_m'] for x in audit),
               'maximum_post_start_station_offset_m': max(x['post_start_original_station_md_offset_m'] for x in audit),
               'maximum_pose_change_deg': max(x['pose_vector_angle_change_deg'] for x in audit),
               'sections_with_past_station_inclination_gt_3deg': sum(x['available_inclination_deg'] > 3 for x in audit),
               'scope': 'same retrospective sections and logged operations; start tangent only is made causal by MD'}
    (args.output/'internal').mkdir(parents=True, exist_ok=False)
    for name, payload in ((raw_sections, converted), (raw_edges, edges), ('轨迹原件复读核查.json', checks)):
        (args.output/'internal'/name).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    with (args.output/'audit.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
