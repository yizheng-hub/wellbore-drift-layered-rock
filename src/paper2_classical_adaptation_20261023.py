"""Evidence-first, separately versioned classic-physics adaptation experiment.

Read-only source access; neither old cohorts nor Paper 1 are changed. The raw
log cache is accepted only after its source-file fingerprints are rechecked.
"""
from __future__ import annotations

import collections
import copy
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import paper2_strict_natural_cohort_20261023 as strict
from paper2_stratigraphic_readiness_audit import attitude

ROOT = strict.ROOT
OLD = strict.OUT
OUT = ROOT / 'output/knowledge_discovery/classical_model_adaptation_20261023'
EPS = 1e-6
ALLOW_VERIFIED_SURFACE_COMPONENT = True
STRAIGHT = r'直径\s*\d+(?:\.\d+)?\s*(?:mm|毫米)?\s*直螺杆|(?<!垂)直螺杆'
BENT = r'弯螺杆|单弯|双弯|弯角|旋转导向'
FULL_TRIP = r'起钻完|起钻结束|起钻出井'
RELEASE = r'更换(?:为)?常规钻具(?:组合)?|改用常规钻具|(?:甩掉|甩|卸下|拆除|不带)(?:井下)?(?:螺杆|马达)'


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def csv(p):
    if not p.exists():
        return []
    return pd.read_csv(p, encoding='utf-8-sig', keep_default_na=False).to_dict('records')


def public(rows, ids):
    # Sources and raw well names are internal only. Public IDs reuse the strict
    # audit mapping, not any older endpoint-study numbering.
    result = []
    for r in rows:
        z = {k: v for k, v in r.items() if k not in {
            'well', 'record_ids', 'source_file', 'sheet', 'record_id',
            'source_cells', 'evidence_id', 'source_id', 'raw_text', 'date'}}
        if 'well' in r:
            z['well_code'] = ids[r['well']]
        for k in ['segment_id', 'interval_id']:
            if k in z:
                z[k] = z[k].replace(r.get('well', '___'), ids.get(r.get('well'), '___'))
        result.append(z)
    return result


def protocol():
    return {
        'date': '2026-10-23', 'version': 'physics-expansion-v1',
        'old_cohort': 'frozen, unchanged; expansion is a separate analysis',
        'source': 'actual daily drilling reports, not plans or formation names',
        'natural': 'inferred natural drilling, not proof of absence of unrecorded control',
        'thresholds': {'surface_rpm_low_ge': 30, 'wob_kN_low_gt': 1,
                       'daily_advance_m_gt': .1, 'pure_drilling_h_low_gt': .1,
                       'inclination_deg_max': 3, 'raw_survey_gap_m_max': 30,
                       'minimum_validation_segment_m': 30},
        'passive_bha': 'stabilizers/passive anti-deviation arrangements alone do not establish active steering',
        'motor': 'straight motor must be explicitly installed before the reported new drilling; bent/unknown motors not recovered',
        'straight_validity': 'ends at full trip without explicit reinstatement, date gap >1 day, new/ambiguous motor, steering or branch change',
        'additive_rpm': 'numeric component in surface-speed column used only during independently verified straight-motor run; component remains a reported proxy',
        'allow_verified_surface_component': ALLOW_VERIFIED_SURFACE_COMPONENT,
        'rpm_sensitivity': 'repeat the complete same-rule cohort and nested validation excluding all motor-additive speed cells, to expose dependence on their interpretation',
        'mixed_day': 'mixed controlled/uncontrolled advance without depth allocation is unknown',
        'risk_persistence': 'generic drilling and routine trips do not clear unknown motor/steering risk; explicit conventional replacement may clear later reports',
        'geology': 'actual-well sheet only; top-interface attitude is an explicitly labelled proxy between adjacent interfaces; no extrapolation',
        'targets': 'continuous, source-consistent natural segments, split at attitude boundaries; no fixed prediction window',
        'model_design': {
            'baseline': 'one initial tangent, constant along the segment',
            'C0': 'Gao transverse-isotropy relative geometry, common nonnegative effective force-to-curvature gain',
            'C1': 'same geometry, separate nonnegative inclination and azimuth effective gains',
            'C1E': 'C1 multiplied by exp(gamma*z_surface_RPM); at most this single modulation field',
            'h_grid': [-.5, -.2, .2, .4, .6],
            'gamma_grid': [-.5, 0., .5],
            'h_interpretation': 'sensitivity/design settings, not independently measured rock anisotropy; h1=h2',
            'force_normalization': 'reported daily WOB midpoint /100 kN; same for C0,C1,C1E',
            'fit': 'nonnegative curvature regression, equal weight per physical training well, length-weighted within well',
            'selection': 'if >=3 wells, inner leave-well-out end-vector error; if 2, all fixed h settings reported, gamma fixed to zero (no learned selection)',
            'held_out_prediction': 'initial measured tangent only; numerical integration uses geology and reported daily engineering inputs, no interior measured pose',
            'integrator': 'normalized 3D Runge-Kutta order 4, maximum 1.25 m step; independently checked against 0.15625 m steps; numerical refinement, no new candidate structure',
            'one_well': 'no cross-well validation; descriptive only',
            'metrics': 'distance MAE/RMSE, circular azimuth MAE, vector RMSE; per well and equal-well summaries',
            'zero_distance': 'angles undefined if actual or predicted displacement <0.01 m; counts reported',
        },
        'no_new_llm_request': True,
        'not_done': 'no complete wellhead-to-geological-base natural displacement claim',
    }


def rpm_for(r, verified):
    p = copy.deepcopy(r['parameters']['rpm'])
    p['interpretation'] = 'declared surface-speed field'
    if p['low'] is None and verified:
        s = strict.clean(p['raw']).replace(' ', '')
        m = re.fullmatch(r'(?:螺杆\+(\d+(?:\.\d+)?)(?:[-~](\d+(?:\.\d+)?))?|(\d+(?:\.\d+)?)(?:[-~](\d+(?:\.\d+)?))?\+螺杆)', s)
        if m:
            a = float(m[1] or m[3]); b = float(m[2] or m[4] or a)
            if 0 <= a <= b <= 1000:
                p.update(low=a, high=b, status='verified_straight_surface_component',
                         interpretation='numeric component in surface-speed column, independently verified straight motor; not total bit RPM')
    return p


def classify_logs(rows):
    result = copy.deepcopy(rows)
    bywell = collections.defaultdict(list)
    for r in result:
        if not r['duplicate_of']:
            bywell[r['well']].append(r)
    for well, rr in bywell.items():
        rr.sort(key=lambda r: (r['date'] or '', r['row'], r['record_id']))
        state, evidence, prevdate = 'unreported_motor_no_seen_control', '', None
        dates = collections.Counter(r['date'] for r in rr)
        for r in rr:
            r['old_operation_class'] = r['operation_class']
            r['old_reason_codes'] = r['reason_codes']
            text = strict.actual_text(r['engineering_summary'] + ' ' + r['main_work'] + ' ' + r.get('current_progress', ''))
            f = strict.mode_flags(r['engineering_summary'], r['main_work'] + ' ' + r.get('current_progress', ''))
            date = dt.date.fromisoformat(r['date'][:10]) if r['date_ok'] else None
            before = state
            why = []
            # Do not carry positive configuration knowledge across missing days.
            if state == 'verified_straight' and date and prevdate and (date-prevdate).days > 1:
                state = 'unknown_motor_or_control'; evidence = ''; why.append('straight_ended_at_report_gap')
            drillpos = re.search(strict.DRILL, text)
            full = re.search(FULL_TRIP, text)
            install = re.search(STRAIGHT, text)
            # Straight installation is current-day evidence only if it precedes
            # every reported new-hole drilling action; never erase mixed modes.
            verified_install = bool(install and drillpos and install.start() < drillpos.start()
                                    and not re.search(BENT, text) and not f['intervention'])
            if full and drillpos and full.start() < drillpos.start() and state == 'verified_straight' and not verified_install:
                state = 'unknown_motor_or_control'; evidence = ''; why.append('full_trip_before_drilling')
            if verified_install:
                state = 'verified_straight'; evidence = r['record_id']
            has_motor = f['motor'] or bool(re.search('螺杆|马达', r['parameters']['rpm']['raw']))
            # An explicit unqualified motor replacement invalidates straight carry.
            if re.search(r'更换螺杆|换螺杆|接螺杆|下入[^。;；~]{0,30}螺杆', text) and not verified_install:
                state = 'unknown_motor_or_control'; evidence = ''; why.append('unverified_motor_installation')
            if re.search(BENT, text):
                state = 'bent_or_control'; evidence = r['record_id']; why.append('bent_motor')
            during = state
            p = rpm_for(r, during == 'verified_straight' and ALLOW_VERIFIED_SURFACE_COMPONENT)
            reasons = []
            if not r['identity_ok']: reasons.append('identity_unverified')
            if not r['date_ok']: reasons.append('invalid_date')
            if not r['span_valid']: reasons.append('invalid_depth_span')
            if dates[r['date']] > 1: reasons.append('nonduplicate_same_day_ambiguous_order')
            if f['redrill']: reasons.append('redrill_or_branch')
            if f['intervention']: reasons.append('mixed_controlled_advance' if f['generic'] else 'active_control')
            if re.search(BENT, text): reasons.append('bent_motor')
            if during in {'bent_or_control', 'unknown_motor_or_control'}: reasons.append('unresolved_configuration')
            if has_motor and during != 'verified_straight': reasons.append('motor_type_unverified')
            if f['composite'] and during != 'verified_straight': reasons.append('composite_without_verified_straight')
            if not f['drill']: reasons.append('no_actual_drilling_text')
            if p['low'] is None or p['low'] < 30: reasons.append('numeric_rpm')
            for name, threshold in [('wob', 1), ('pure_h', .1)]:
                v = r['parameters'][name]['low']
                if v is None or v <= threshold: reasons.append('numeric_' + name)
            if not reasons:
                cls = 'natural_inferred'
                reasons = ['verified_straight_joint_evidence' if during == 'verified_straight' else 'rotary_joint_evidence']
            elif (r['footage_m'] or 0) == 0 and not f['drill']:
                cls = 'non_drilling'
            elif ('active_control' in reasons or 'bent_motor' in reasons) and not f['generic'] and r['identity_ok']:
                cls = 'intervention'
            else:
                cls = 'unknown'
            r.update(operation_class=cls, reason_codes=list(dict.fromkeys(reasons)),
                     configuration_before=before, configuration_during=during,
                     evidence_id=evidence, surface_rpm=p,
                     passive_configuration_recorded=f['anti'], flags=f)
            r['wob_mid_kN'] = None if r['parameters']['wob']['low'] is None else (r['parameters']['wob']['low']+r['parameters']['wob']['high'])/2
            r['rpm_mid'] = None if p['low'] is None else (p['low']+p['high'])/2
            if f['intervention'] or re.search(BENT, text):
                state = 'bent_or_control'; evidence = r['record_id']
            elif has_motor and state != 'verified_straight':
                state = 'unknown_motor_or_control'; evidence = r['record_id']
            # Releases after drilling are future-day evidence only.
            release = re.search(RELEASE, text)
            release_tail = text[release.end():] if release else ''
            release_conflict = bool(re.search(r'接螺杆|下入[^。;；~]{0,30}螺杆|调试定向|定向钻进|滑动|工具面|弯螺杆', release_tail))
            if release and not re.search(BENT, text) and not release_conflict:
                state = 'unreported_motor_no_seen_control'; evidence = r['record_id']
                why.append('explicit_conventional_release_for_later_reports')
            if full and state == 'verified_straight':
                state = 'unknown_motor_or_control'; evidence = ''
                why.append('straight_ended_at_full_trip')
            r['configuration_after'] = state
            r['transition_notes'] = why
            if date: prevdate = date
    # Duplicates never produce depth coverage.
    return result


def make_intersections(segments, attitudes):
    out, coverage = [], []
    for s in segments:
        w = s['well']; matched = 0.
        layers = sorted((float(v['MD']), name, v) for name, v in attitudes.get(w, {}).items()
                        if v['MD'] is not None)
        for (a, name, v), (b, nxt, _) in zip(layers, layers[1:]):
            if v['dip'] is None or v['dip_azimuth'] is None or not (0 <= float(v['dip']) < 90):
                continue
            lo, hi = max(a, s['start_MD_m']), min(b, s['end_MD_m'])
            if hi-lo <= EPS: continue
            matched += hi-lo
            out.append({**s, 'start_MD_m': lo, 'end_MD_m': hi, 'length_m': hi-lo,
                        'surface_top': name, 'surface_next': nxt, 'dip_deg': float(v['dip']),
                        'down_dip_azimuth_deg': float(v['dip_azimuth']) % 360,
                        'attitude_row': v['row'], 'attitude_kind': 'top_interface_proxy_between_measured_interfaces',
                        'supports_30m': hi-lo >= 30-EPS})
        coverage.append({'well': w, 'segment_id': s['segment_id'], 'start_MD_m': s['start_MD_m'],
                         'end_MD_m': s['end_MD_m'], 'natural_length_m': s['length_m'],
                         'has_attitude_table': w in attitudes, 'attitude_overlap_m': matched,
                         'uncovered_m': s['length_m']-matched})
    for j, r in enumerate(out): r['interval_id'] = f"{r['well']}:G{j+1:04d}"
    return out, coverage


def source_check(rows):
    manifest = load(OLD/'internal/来源文件指纹.json')
    want = {r['source_file'] for r in rows if not r['duplicate_of']}
    checks = []
    for r in manifest:
        if r['path'] not in want: continue
        h = strict.sha(ROOT/r['path'])
        checks.append({'path': r['path'], 'expected': r['sha256'], 'current': h, 'passed': h == r['sha256']})
    assert len(checks) == len(want) and all(x['passed'] for x in checks), 'Raw log changed or manifest incomplete'
    return checks


def cohort():
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'internal').mkdir(exist_ok=True)
    frozen = {'baseline_summary': strict.sha(OLD/'结果汇总.json'),
              'baseline_segments': strict.sha(OLD/'internal/连续自然段清单_内部.csv')}
    strict.dump(OUT/'冻结实验协议.json', protocol())
    logs = load(OLD/'internal/逐条日志判定账本.json')
    ids = load(OLD/'internal/井号脱敏映射.json')
    checks = source_check(logs)
    classified = classify_logs(logs)
    traj = csv(OLD/'internal/轨迹支持区间.csv')
    universe = {r['well']: float(r['end_MD_m']) for r in csv(OLD/'internal/逐井分类汇总_内部.csv') if 'end_MD_m' in r}
    for t in traj: universe[t['well']] = max(universe.get(t['well'], 0), t['end_MD_m'])
    for r in classified: universe[r['well']] = max(universe.get(r['well'], 0), r['end_MD_m'] or 0)
    atoms = strict.operation_atoms(classified, universe)
    segments = strict.build_natural_segments(atoms, traj)
    apath, att = attitude()
    intersections, coverage = make_intersections(segments, att)
    stats = []
    for w in sorted(universe):
        rr = [r for r in classified if r['well'] == w and not r['duplicate_of']]
        ss = [s for s in segments if s['well'] == w]
        gg = [s for s in intersections if s['well'] == w]
        old = [s for s in csv(OLD/'internal/连续自然段清单_内部.csv') if s['well'] == w]
        stats.append({'well': w, 'log_class_counts': dict(collections.Counter(r['operation_class'] for r in rr)),
            'old_natural_m': sum(x['length_m'] for x in old), 'expanded_natural_m': sum(x['length_m'] for x in ss),
            'segment_count': len(ss), 'main_well': any(x['length_m'] >= 30-EPS for x in ss),
            'has_attitude_table': w in att, 'matched_m': sum(x['length_m'] for x in gg),
            'matched_segment_count': len(gg), 'matched_main_well': any(x['length_m'] >= 30-EPS for x in gg),
            'verified_straight_log_records': sum(r['operation_class']=='natural_inferred' and r['configuration_during']=='verified_straight' for r in rr)})
    oldi = strict.index_intervals(csv(OLD/'internal/工况原子区间.csv'))
    changes = []
    for a in atoms:
        o = strict.locate(oldi, a['well'], (a['start_MD_m']+a['end_MD_m'])/2)
        oldclass = o['operation_class'] if o else 'unknown'
        if a['operation_class'] != oldclass:
            changes.append({**a, 'old_operation_class': oldclass})
    strict.dump(OUT/'internal/原始日志指纹核查.json', checks)
    strict.dump(OUT/'internal/逐条配置及作业账本.json', classified)
    strict.table(OUT/'internal/工况原子区间.csv', atoms)
    strict.table(OUT/'internal/连续自然段.csv', segments)
    strict.table(OUT/'internal/产状匹配自然段.csv', intersections)
    strict.table(OUT/'internal/逐井覆盖.csv', stats)
    strict.table(OUT/'internal/新旧作业差异.csv', changes)
    strict.table(OUT/'连续自然段_脱敏.csv', public(segments, ids))
    strict.table(OUT/'产状匹配自然段_脱敏.csv', public(intersections, ids))
    strict.table(OUT/'逐井资料覆盖_脱敏.csv', public(stats, ids))
    strict.table(OUT/'自然段产状缺口_脱敏.csv', public(coverage, ids))
    summary = {'old_19_unchanged': frozen == {'baseline_summary': strict.sha(OLD/'结果汇总.json'),
                'baseline_segments': strict.sha(OLD/'internal/连续自然段清单_内部.csv')},
        'raw_log_files_verified': len(checks), 'unique_logs': sum(not r['duplicate_of'] for r in classified),
        'log_class_counts': dict(collections.Counter(r['operation_class'] for r in classified if not r['duplicate_of'])),
        'expanded_main_wells': sum(s['main_well'] for s in stats), 'expanded_segments': len(segments),
        'expanded_nearvertical_natural_m': sum(s['length_m'] for s in segments),
        'geology_matched_wells': sum(s['matched_main_well'] for s in stats),
        'geology_matched_m': sum(s['length_m'] for s in intersections),
        'geology_matched_segments_ge30m': sum(s['length_m'] >= 30-EPS for s in intersections),
        'attitude_source': '已钻井产状原始工作簿；真实来源单列于internal', 'attitude_sha256': strict.sha(apath),
        'state': 'cohort_audited_pending_validation'}
    strict.dump(OUT/'internal/产状来源.json',{'path':strict.rel(apath),'sheet':'已钻井产状','sha256':strict.sha(apath)})
    strict.dump(OUT/'数据核查汇总.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return classified, atoms, intersections, stats, ids


def raw_nodes(intervals):
    """Read raw selected survey sources again, keeping double coordinates."""
    parser = strict.load_paper1_parser()
    nodes, checks = {}, []
    manifest = {x['path']: x['sha256'] for x in load(OLD/'internal/来源文件指纹.json')}
    for path in sorted({s['source_file'] for s in intervals}):
        p = ROOT/path
        assert strict.sha(p) == manifest[path]
        tables = strict.trajectory_tables(p, parser)
        for sheet, cols, rows, issue in tables:
            if issue: continue
            ix = {k: cols.index(k) for k in ['MD', 'DEVI', 'AZIM', 'XE', 'YN']}
            bymd = collections.defaultdict(list)
            for rn, vs in rows:
                v = {k: strict.num(vs[j]) if j < len(vs) else None for k, j in ix.items()}
                if v['MD'] is not None:
                    bymd[v['MD']].append({**v, 'row': rn})
            seq = []
            for md, group in sorted(bymd.items()):
                good = all(g[k] is not None for g in group for k in ix)
                conflict = any(any(g[k] != group[0][k] for k in ix) for g in group[1:])
                seq.append({**group[0], 'valid': good and not conflict})
            nodes[(path, sheet)] = seq
        checks.append({'path': path, 'sha256': manifest[path], 'raw_file_reopened': True})
    return nodes, checks


def tangent(i, a):
    i, a = np.deg2rad([i, a])
    return np.array([np.sin(i)*np.sin(a), np.sin(i)*np.cos(a), np.cos(i)])


def bit_basis(t):
    h = np.hypot(t[0], t[1])
    if h < 1e-10:
        return np.array([0., 1., 0.]), np.array([-1., 0., 0.])
    return np.array([t[2]*t[0]/h, t[2]*t[1]/h, -h]), np.array([-t[1]/h, t[0]/h, 0.])


def interpolate_node(seq, md):
    x = np.array([q['MD'] for q in seq])
    j = int(np.searchsorted(x, md))
    if j < len(seq) and abs(x[j]-md) < EPS:
        q = seq[j]
        assert q['valid']
        return {'MD': md, 't': tangent(q['DEVI'], q['AZIM']),
                'E': q['XE'], 'N': q['YN'], 'bracket_rows': [q['row']]}
    assert 0 < j < len(seq), 'No extrapolation'
    a, b = seq[j-1:j+1]
    assert a['valid'] and b['valid'] and b['MD']-a['MD'] <= 30+EPS
    f = (md-a['MD'])/(b['MD']-a['MD'])
    ta, tb = tangent(a['DEVI'], a['AZIM']), tangent(b['DEVI'], b['AZIM'])
    t = (1-f)*ta+f*tb; t /= np.linalg.norm(t)
    return {'MD': md, 't': t, 'E': a['XE']+f*(b['XE']-a['XE']),
            'N': a['YN']+f*(b['YN']-a['YN']), 'bracket_rows': [a['row'], b['row']]}


def model_data(logs, atoms, intervals, ids):
    nodes, file_checks = raw_nodes(intervals)
    byid = {r['record_id']: r for r in logs}
    ai = strict.index_intervals(atoms)
    segments, edges, exclusions = [], [], []
    # Independently documented shared-path limit from the actual window-opening
    # report. Do not interpolate using a post-fork point, even if I is small.
    forks = {}
    for r in logs:
        if r['duplicate_of'] or not r['identity_ok']: continue
        m = re.search(r'开窗深度\s*(\d+(?:\.\d+)?)\s*[-~]\s*(\d+(?:\.\d+)?)', strict.clean(r['engineering_summary']))
        if m:
            forks[r['well']] = min(forks.get(r['well'], math.inf), float(m[1]))
    for g in intervals:
        q = dict(g); seq = nodes[(q['source_file'], q['sheet'])]
        if q['well'] in forks:
            cut = forks[q['well']]
            verified = [x['MD'] for x in seq if x['valid'] and x['MD'] < cut-EPS]
            hi = min(q['end_MD_m'], max(verified, default=-1))
            if hi < q['end_MD_m']-EPS:
                exclusions.append({'well': q['well'], 'interval_id': q['interval_id'],
                    'reason': 'shared_path_ends_at_last_raw_station_before_window',
                    'start_MD_m': max(hi, q['start_MD_m']), 'end_MD_m': q['end_MD_m'],
                    'length_m': max(0, q['end_MD_m']-max(hi, q['start_MD_m']))})
                q['end_MD_m'] = hi; q['length_m'] = hi-q['start_MD_m']
        if q['length_m'] < 30-EPS:
            exclusions.append({'well': q['well'], 'interval_id': q['interval_id'], 'reason': 'natural_same_layer_source_segment_under_30m',
                               'start_MD_m': q['start_MD_m'], 'end_MD_m': q['end_MD_m'], 'length_m': max(0,q['length_m'])})
            continue
        lo, hi = q['start_MD_m'], q['end_MD_m']
        # Survey boundaries and log boundaries are retained for training; all
        # future observed poses are kept out of the test integration inputs.
        aa, starts = ai[q['well']]
        used_atoms = [a for a in aa if a['start_MD_m'] < hi-EPS and a['end_MD_m'] > lo+EPS]
        assert all(a['operation_class']=='natural_inferred' and len(a['record_ids']) == 1 for a in used_atoms)
        profiles = []
        for a in used_atoms:
            r = byid[a['record_ids'][0]]
            profiles.append({'lo': max(lo,a['start_MD_m']), 'hi': min(hi,a['end_MD_m']),
                             'wob': r['wob_mid_kN'], 'rpm': r['rpm_mid'], 'record_id': r['record_id']})
        q['profiles'] = profiles
        cuts = sorted({lo, hi} | {x['MD'] for x in seq if lo < x['MD'] < hi}
                      | {v for p in profiles for v in [p['lo'], p['hi']]})
        states = [interpolate_node(seq, md) for md in cuts]
        q['initial_tangent'] = states[0]['t'].tolist()
        q['true_EN_m'] = [states[-1]['E']-states[0]['E'], states[-1]['N']-states[0]['N']]
        q['start_bracket_rows'], q['end_bracket_rows'] = states[0]['bracket_rows'], states[-1]['bracket_rows']
        # The normal follows the source's down-dip azimuth convention.
        d, p = np.deg2rad([q['dip_deg'], q['down_dip_azimuth_deg']])
        q['normal'] = [-np.sin(d)*np.sin(p), -np.sin(d)*np.cos(p), np.cos(d)]
        for a, b in zip(states, states[1:]):
            mid = (a['MD']+b['MD'])/2; ds = b['MD']-a['MD']
            eng = next(p for p in profiles if p['lo']-EPS <= mid < p['hi']+EPS)
            ei, ea = bit_basis(a['t'])
            curv = (b['t']-a['t'])/ds
            edges.append({'well': q['well'], 'interval_id': q['interval_id'], 'MD_start': a['MD'], 'MD_end': b['MD'],
                'ds': ds, 't': a['t'].tolist(), 'ei': ei.tolist(), 'ea': ea.tolist(),
                'normal': q['normal'], 'ki': float(ei@curv), 'ka': float(ea@curv),
                'wob': eng['wob'], 'rpm': eng['rpm'], 'record_id': eng['record_id']})
        segments.append(q)
    strict.dump(OUT/'internal/轨迹原件复读核查.json', file_checks)
    strict.dump(OUT/'internal/验证自然段与独立输入.json', segments)
    strict.dump(OUT/'internal/训练曲率观测.json', edges)
    strict.table(OUT/'internal/建模质量排除.csv', exclusions)
    strict.table(OUT/'建模质量排除_脱敏.csv', public(exclusions, ids))
    safe = [{k:v for k,v in r.items() if k not in {'profiles','normal','initial_tangent','true_EN_m','record_ids'}} for r in segments]
    strict.table(OUT/'验证自然段_脱敏.csv', public(safe, ids))
    print(f'Validation dataset: {len({s["well"] for s in segments})} wells / {len(segments)} segments / {sum(s["length_m"] for s in segments):.2f} m', flush=True)
    return segments, edges


def force_vector(t, n, h):
    """Exact transverse-isotropic special case of Gao's Eq. 12 in 3D."""
    nt = float(np.dot(n, t))
    return h*nt/(1-h*nt*nt)*(n-nt*t)


def fit_model(edges, wells, kind, h, gamma):
    train = [e for e in edges if e['well'] in wells]
    totals = collections.Counter()
    for e in train: totals[e['well']] += e['ds']
    weights = np.array([e['ds']/totals[e['well']]/len(wells) for e in train])
    rpms = np.array([e['rpm'] for e in train])
    mu = float(weights@rpms); scale = float(np.sqrt(weights@((rpms-mu)**2)))
    scale = max(scale, 1.)
    xi, xa, yi, ya = [], [], [], []
    for e in train:
        g = force_vector(np.array(e['t']), np.array(e['normal']), h)
        modulation = math.exp(gamma*float(np.clip((e['rpm']-mu)/scale,-2,2)))
        f = e['wob']/100*modulation
        xi.append(f*float(np.dot(g, e['ei']))); xa.append(f*float(np.dot(g, e['ea'])))
        yi.append(e['ki']); ya.append(e['ka'])
    xi, xa, yi, ya = map(np.array, (xi, xa, yi, ya))
    def nonneg_ratio(xy, xx): return max(0., float(xy/xx)) if xx > 1e-24 else 0.
    if kind == 'C0':
        ai = aa = nonneg_ratio(weights@(xi*yi+xa*ya), weights@(xi*xi+xa*xa))
    else:
        ai = nonneg_ratio(weights@(xi*yi), weights@(xi*xi))
        aa = nonneg_ratio(weights@(xa*ya), weights@(xa*xa))
    return {'kind': kind, 'h': h, 'gamma': gamma, 'gain_inc_per_m': ai,
            'gain_decreasing_az_per_m': aa, 'rpm_train_mean': mu, 'rpm_train_scale': scale,
            'training_wells': sorted(wells), 'training_edges': len(train)}


def integrate_inputs(initial_tangent, profiles, normal, model, max_step=1.25):
    # The signature deliberately has no observed interior survey or endpoint.
    t = np.array(initial_tangent, dtype=float); pos = np.zeros(3)
    if model['kind'] == 'geometry':
        return (t*sum(p['hi']-p['lo'] for p in profiles))[:2]
    n = np.array(normal)
    def rhs(v, eng):
        g = force_vector(v,n,model['h'])
        ei, ea = bit_basis(v)
        if np.hypot(v[0],v[1]) < 1e-10:
            # At exactly vertical the inclination/azimuth basis is arbitrary.
            # An isotropic tangent-plane gain prevents an arbitrary azimuth.
            gain = (model['gain_inc_per_m']+model['gain_decreasing_az_per_m'])/2
            dv = gain*g
        else:
            dv = model['gain_inc_per_m']*float(g@ei)*ei + model['gain_decreasing_az_per_m']*float(g@ea)*ea
        z = float(np.clip((eng['rpm']-model['rpm_train_mean'])/model['rpm_train_scale'],-2,2))
        return dv*(eng['wob']/100)*math.exp(model['gamma']*z)
    for p in profiles:
        length = p['hi']-p['lo']; count = max(1,math.ceil(length/max_step)); ds = length/count
        for _ in range(count):
            k1 = rhs(t,p)
            v2 = t+.5*ds*k1; v2 /= np.linalg.norm(v2)
            k2 = rhs(v2,p)
            v3 = t+.5*ds*k2; v3 /= np.linalg.norm(v3)
            k3 = rhs(v3,p)
            v4 = t+ds*k3; v4 /= np.linalg.norm(v4)
            k4 = rhs(v4,p)
            pos += ds*(t+2*v2+2*v3+v4)/6
            t = t+ds*(k1+2*k2+2*k3+k4)/6; t /= np.linalg.norm(t)
    return pos[:2]


def predict(s, model, step=1.25):
    return integrate_inputs(s['initial_tangent'],s['profiles'],s['normal'],model,step)


def select_model(edges, segments, wells, kind):
    candidates = [(h,g) for h in protocol()['model_design']['h_grid']
                   for g in (protocol()['model_design']['gamma_grid'] if kind=='C1E' else [0.])]
    # Every selection fold holds a complete physical well out of fitting and
    # RPM scaling. The same endpoint loss and folds are used by all structures.
    trials = []
    for h, gamma in candidates:
        losses = []
        for held in sorted(wells):
            train = set(wells)-{held}
            model = fit_model(edges,train,kind,h,gamma)
            tests = [s for s in segments if s['well']==held]
            errors = [float(np.linalg.norm(predict(s,model)-s['true_EN_m'])) for s in tests]
            losses.append(float(np.mean(errors)))
        trials.append({'h':h,'gamma':gamma,'inner_equal_well_vector_MAE_m':float(np.mean(losses)),
                       'inner_wells':sorted(wells),'kind':kind})
    # A tie favors no engineering modulation and the smaller |h| setting;
    # external test scores never determine these choices.
    best = min(trials,key=lambda r:(r['inner_equal_well_vector_MAE_m'],abs(r['gamma']),abs(r['h'])))
    model = fit_model(edges,wells,kind,best['h'],best['gamma'])
    model['selection_loss_m'] = best['inner_equal_well_vector_MAE_m']
    return model, trials


def prediction_row(s, model, pred):
    y = np.array(s['true_EN_m']); r = float(np.linalg.norm(y)); rp = float(np.linalg.norm(pred))
    theta = math.degrees(math.atan2(y[0],y[1])) % 360
    tp = math.degrees(math.atan2(pred[0],pred[1])) % 360
    angle = abs((tp-theta+180)%360-180) if min(r,rp) >= .01 else None
    return {'well':s['well'], 'interval_id':s['interval_id'], 'start_MD_m':s['start_MD_m'],
            'end_MD_m':s['end_MD_m'], 'length_m':s['length_m'], 'surface_top':s['surface_top'],
            'model':model['kind'], 'true_E_m':float(y[0]),'true_N_m':float(y[1]),
            'pred_E_m':float(pred[0]),'pred_N_m':float(pred[1]),
            'true_distance_m':r,'pred_distance_m':rp,'true_azimuth_deg':theta,'pred_azimuth_deg':tp,
            'distance_error_m':rp-r,'angular_abs_error_deg':angle,
            'vector_error_m':float(np.linalg.norm(pred-y))}


def metrics(rows):
    dr = np.array([r['distance_error_m'] for r in rows]); dv = np.array([r['vector_error_m'] for r in rows])
    da = [r['angular_abs_error_deg'] for r in rows if r['angular_abs_error_deg'] is not None]
    return {'segment_count':len(rows),'distance_MAE_m':float(np.mean(np.abs(dr))),
            'distance_RMSE_m':float(np.sqrt(np.mean(dr*dr))),
            'azimuth_MAE_deg':float(np.mean(da)) if da else None,
            'vector_MAE_m':float(np.mean(dv)),'vector_RMSE_m':float(np.sqrt(np.mean(dv*dv))),
            'angle_valid_count':len(da)}


def validate(segments, edges, ids):
    wells = sorted({s['well'] for s in segments})
    if len(wells) < 3:
        strict.dump(OUT/'验证状态.json', {'status':'insufficient_independent_wells_for_nested_validation',
            'well_count':len(wells),'no_crosswell_metrics_fabricated':True})
        return [], [], []
    predictions, fits, choices = [], [], []
    for held in wells:
        train = set(wells)-{held}; tests = [s for s in segments if s['well']==held]
        for s in tests:
            geometry = {'kind':'geometry'}
            predictions.append(prediction_row(s,geometry,predict(s,geometry)))
        for kind in ['C0','C1','C1E']:
            model,trials = select_model(edges,segments,train,kind)
            fits.append({'held_out_well':held, **model})
            choices.extend({'outer_held_out_well':held,**q} for q in trials)
            for s in tests: predictions.append(prediction_row(s,model,predict(s,model)))
        print(f'Completed held-out well {ids[held]}, {len(tests)} segments',flush=True)
    perwell, summary = [], []
    for kind in ['geometry','C0','C1','C1E']:
        for w in wells:
            rr = [r for r in predictions if r['model']==kind and r['well']==w]
            perwell.append({'well':w,'model':kind,**metrics(rr)})
        pw = [r for r in perwell if r['model']==kind]
        pooled = metrics([r for r in predictions if r['model']==kind])
        summary.append({'model':kind,'aggregation':'pooled_segments',**pooled})
        summary.append({'model':kind,'aggregation':'equal_physical_well','well_count':len(wells),
            'segment_count':pooled['segment_count'],
            'distance_MAE_m':float(np.mean([p['distance_MAE_m'] for p in pw])),
            'distance_RMSE_m':float(np.sqrt(np.mean([p['distance_RMSE_m']**2 for p in pw]))),
            'azimuth_MAE_deg':float(np.mean([p['azimuth_MAE_deg'] for p in pw if p['azimuth_MAE_deg'] is not None])),
            'vector_MAE_m':float(np.mean([p['vector_MAE_m'] for p in pw])),
            'vector_RMSE_m':float(np.sqrt(np.mean([p['vector_RMSE_m']**2 for p in pw]))),
            'angle_valid_count':pooled['angle_valid_count']})
    strict.table(OUT/'internal/逐段留出预测.csv',predictions)
    strict.dump(OUT/'internal/各留出折参数.json',fits)
    strict.table(OUT/'internal/训练内部选参.csv',choices)
    strict.table(OUT/'逐段留出预测_脱敏.csv',public(predictions,ids))
    strict.table(OUT/'逐井验证指标_脱敏.csv',public(perwell,ids))
    strict.table(OUT/'模型比较指标.csv',summary)
    strict.dump(OUT/'验证状态.json',{'status':'completed_small_cohort_nested_leave_well_out',
        'wells':len(wells),'segments':len(segments),'curvature_observations':len(edges),
        'main_aggregation':'equal_physical_well','evaluation_unit':'same-layer continuous natural interval, not entire well endpoints',
        'all_models_same_wells_and_splits':True,'LLM_requests':0})
    return predictions, fits, summary


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if '--unambiguous-rpm' in sys.argv:
        ALLOW_VERIFIED_SURFACE_COMPONENT = False
        OUT = OUT/'rpm_unambiguous_sensitivity'
    logs, atoms, intervals, stats, ids = cohort()
    segments, edges = model_data(logs, atoms, intervals, ids)
    validate(segments, edges, ids)
    summary = load(OUT/'数据核查汇总.json')
    summary.update(state='completed_small_cohort_validation',
                   validation_wells=len({s['well'] for s in segments}),
                   validation_segments=len(segments),validation_length_m=sum(s['length_m'] for s in segments))
    strict.dump(OUT/'数据核查汇总.json',summary)
