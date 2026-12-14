"""Source and numerical audits of the separately versioned physics pilot."""
from __future__ import annotations

import copy
import json
import math
import re
import sys
from collections import defaultdict

import numpy as np
import openpyxl

import paper2_classical_adaptation_20261023 as a
import paper2_strict_natural_cohort_20261023 as strict
from paper2_gao_orthotropic_core import formation_parameters
from paper2_primary_stratigraphic_definition import confirmed_attitude_inputs


def algorithm_cases():
    original_rpm_policy = a.ALLOW_VERIFIED_SURFACE_COMPONENT
    a.ALLOW_VERIFIED_SURFACE_COMPONENT = True
    results = []
    def check(name, ok):
        assert ok, name
        results.append({'case':name,'passed':True})
    raw = a.load(strict.OUT/'internal/逐条日志判定账本.json')
    base = next(r for r in raw if r['operation_class']=='natural_inferred' and not r['duplicate_of'])
    def row(text='钻进', date='2020-01-01T00:00:00', **kw):
        r = copy.deepcopy(base)
        r.update(well='TEST',record_id=date,date=date,engineering_summary=text,
                 main_work='钻进',current_progress='',next_plan_ignored='定向钻进',
                 start_MD_m=100.,end_MD_m=150.,footage_m=50.,span_valid=True,
                 date_ok=True,identity_ok=True,duplicate_of='',row=2)
        r['parameters'] = {'rpm':strict.parse_param('60',0,1000,'r/min'),
                           'wob':strict.parse_param('20',0,1000,'kN'),
                           'pure_h':strict.parse_param('12',0,24,'h')}
        r.update(kw)
        return r
    def cls(rr): return a.classify_logs(rr)
    check('passive_stabilizer_not_active_control',cls([row('下入扶正器后钻进')])[0]['operation_class']=='natural_inferred')
    check('active_steering_not_natural',cls([row('定向钻进')])[0]['operation_class']!='natural_inferred')
    check('mixed_steering_ordinary_unknown',cls([row('定向钻进~钻进')])[0]['operation_class']=='unknown')
    check('bent_motor_excluded',cls([row('下入2度弯螺杆后钻进')])[0]['operation_class']!='natural_inferred')
    check('unqualified_motor_unknown',cls([row('下入螺杆后钻进')])[0]['operation_class']=='unknown')
    installed = row('下入直径197mm直螺杆~下钻完~钻进')
    check('explicit_straight_before_drilling',cls([installed])[0]['operation_class']=='natural_inferred')
    nxt = row('钻进',date='2020-01-02T00:00:00')
    nxt['parameters']['rpm'] = strict.parse_param('50+螺杆',0,1000,'r/min')
    pair = cls([installed,nxt])
    check('surface_component_requires_verified_straight',pair[1]['operation_class']=='natural_inferred' and pair[1]['surface_rpm']['low']==50)
    a.ALLOW_VERIFIED_SURFACE_COMPONENT = False
    check('rpm_sensitivity_excludes_even_verified_additive_cell',cls([installed,nxt])[1]['operation_class']=='unknown')
    a.ALLOW_VERIFIED_SURFACE_COMPONENT = True
    check('unverified_additive_rpm_not_accepted',cls([nxt])[0]['operation_class']=='unknown')
    tripped = row('下入直螺杆~钻进~起钻完')
    check('full_trip_ends_positive_configuration',cls([tripped,nxt])[1]['operation_class']=='unknown')
    gap = copy.deepcopy(nxt);gap['date']='2020-01-03T00:00:00';gap['record_id']='gap'
    check('missing_day_ends_straight_carry',cls([installed,gap])[1]['operation_class']=='unknown')
    release = row('定向钻进~甩螺杆~接螺杆~调试定向仪器')
    check('removal_then_reinstall_not_release',cls([release,nxt])[1]['operation_class']=='unknown')
    release = row('钻进~甩螺杆、组合常规钻具')
    check('actual_removal_can_clear_later_report',cls([release,row(date='2020-01-02T00:00:00')])[1]['operation_class']=='natural_inferred')
    check('identity_conflict_unknown',cls([row(identity_ok=False)])[0]['operation_class']=='unknown')
    r = row();r['parameters']['rpm']=strict.parse_param('20-80',0,1000,'r/min')
    check('range_lower_bound_applied',cls([r])[0]['operation_class']=='unknown')
    check('plan_does_not_establish_drilling',cls([row('计划钻进',main_work='下钻')])[0]['operation_class']!='natural_inferred')
    check('duplicate_does_not_add_depth',not strict.operation_atoms([{**installed,'duplicate_of':'original'}],{'TEST':150})[0]['record_ids'])
    rng=np.random.default_rng(20261023)
    errors=[]
    for _ in range(100):
        i, az, d, p = rng.uniform(.001,10),rng.uniform(0,360),rng.uniform(0,30),rng.uniform(0,360)
        h=rng.uniform(-.8,.8)
        z=formation_parameters(i,az,d,p,h,h)
        n=z['formation_tensor']  # use independently constructed basis normal below
        dip, phi=np.deg2rad([d,p]);normal=np.array([-np.sin(dip)*np.sin(phi),-np.sin(dip)*np.cos(phi),np.cos(dip)])
        g=a.force_vector(a.tangent(i,az),normal,h)
        errors.append(float(np.max(np.abs(g-z['force_parameter_world_vector']))))
    check('fast_TI_special_case_matches_original_matrix',max(errors)<1e-12)
    prof=[{'lo':0.,'hi':300.,'wob':80.,'rpm':60.}]
    m={'kind':'C1','h':.4,'gamma':0.,'gain_inc_per_m':0.,'gain_decreasing_az_per_m':0.,'rpm_train_mean':60.,'rpm_train_scale':10.}
    t=a.tangent(1.,15);n=[0.,-.1,np.sqrt(.99)]
    check('zero_gain_exact_geometry',np.allclose(a.integrate_inputs(t,prof,n,m),t[:2]*300,atol=1e-12))
    m['gain_inc_per_m']=.0005;m['gain_decreasing_az_per_m']=.0003
    check('vertical_initial_state_finite',np.isfinite(a.integrate_inputs([0,0,1],prof,n,m)).all())
    m['h']=0
    check('isotropy_zero_formation_response',np.allclose(a.integrate_inputs(t,prof,n,m),t[:2]*300,atol=1e-12))
    m['h']=.4
    p0=copy.deepcopy(prof);p0[0]['wob']=0
    check('zero_wob_zero_response',np.allclose(a.integrate_inputs(t,p0,n,m),t[:2]*300,atol=1e-12))
    check('angle_periodicity',np.allclose(a.tangent(1,375),a.tangent(1,15),atol=1e-12))
    a.ALLOW_VERIFIED_SURFACE_COMPONENT = original_rpm_policy
    return results,max(errors)


def raw_cell_audit(logs):
    grouped=defaultdict(list)
    for r in logs:
        if not r['duplicate_of'] and r['operation_class']=='natural_inferred':
            grouped[(r['source_file'],r['sheet'])].append(r)
    verified, mismatches = [], []
    for (path,sheet),rows in sorted(grouped.items()):
        wb=openpyxl.load_workbook(strict.ROOT/path,read_only=True,data_only=True)
        ws=wb[sheet]; wanted={r['row']:r for r in rows}
        for rn,vs in enumerate(ws.iter_rows(values_only=True),1):
            if rn not in wanted:continue
            r=wanted[rn]
            for header,cell in r['source_cells'].items():
                col=openpyxl.utils.cell.coordinate_from_string(cell)[0]
                j=openpyxl.utils.column_index_from_string(col)-1
                value=strict.clean(vs[j] if j<len(vs) else None)
                if value!=r['raw_fields'][header]:
                    mismatches.append({'record_id':r['record_id'],'cell':cell,'cached':r['raw_fields'][header],'raw':value})
            verified.append({'record_id':r['record_id'],'source_file':path,'sheet':sheet,'row':rn,
                             'cells_checked':len(r['source_cells']),'passed':not any(x['record_id']==r['record_id'] for x in mismatches)})
        wb.close()
    assert not mismatches, mismatches[:3]
    assert len(verified)==sum(len(v) for v in grouped.values())
    strict.table(a.OUT/'internal/自然记录原件逐格复核.csv',verified)
    return len(verified),sum(x['cells_checked'] for x in verified)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if '--unambiguous-rpm' in sys.argv:
        a.OUT = a.OUT/'rpm_unambiguous_sensitivity'
        a.ALLOW_VERIFIED_SURFACE_COMPONENT = False
    results,formula_error=algorithm_cases()
    logs=a.load(a.OUT/'internal/逐条配置及作业账本.json')
    segments=a.load(a.OUT/'internal/验证自然段与独立输入.json')
    edges=a.load(a.OUT/'internal/训练曲率观测.json')
    fits=a.load(a.OUT/'internal/各留出折参数.json')
    atoms=a.csv(a.OUT/'internal/工况原子区间.csv')
    checked,cells=raw_cell_audit(logs)
    apath,att=a.attitude(); confirmed_attitude_inputs(apath,att)
    ai=strict.index_intervals(atoms)
    for g in segments:
        for r in atoms:
            if r['well']==g['well'] and r['operation_class']!='natural_inferred':
                assert min(r['end_MD_m'],g['end_MD_m'])-max(r['start_MD_m'],g['start_MD_m'])<=a.EPS
        assert min(np.linalg.norm(g['initial_tangent']),1.)>1-1e-12
        assert abs(sum(p['hi']-p['lo'] for p in g['profiles'])-g['length_m'])<1e-6
        for p in g['profiles']:
            r=next(x for x in logs if x['record_id']==p['record_id'])
            assert r['operation_class']=='natural_inferred' and r['identity_ok']
    max_step_error=0.; max_label_mutation_error=0.
    recomputed=[]
    for m in fits:
        assert m['held_out_well'] not in m['training_wells']
        recalculated=a.fit_model(edges,set(m['training_wells']),m['kind'],m['h'],m['gamma'])
        for k in ['gain_inc_per_m','gain_decreasing_az_per_m','rpm_train_mean','rpm_train_scale']:
            assert abs(recalculated[k]-m[k])<1e-12
        for g in segments:
            if g['well']!=m['held_out_well']:continue
            p=a.predict(g,m); fine=a.predict(g,m,.15625)
            max_step_error=max(max_step_error,float(np.linalg.norm(p-fine)))
            altered=copy.deepcopy(g);altered['true_EN_m']=[123456.,-654321.]
            delta=float(np.linalg.norm(a.predict(altered,m)-p))
            max_label_mutation_error=max(max_label_mutation_error,delta)
            assert delta==0.
            recomputed.append(a.prediction_row(g,m,p))
    assert max_step_error<.01
    ns,_=a.raw_nodes(segments);coordqc=[]
    for g in segments:
        seq=ns[(g['source_file'],g['sheet'])];lo,hi=g['start_MD_m'],g['end_MD_m']
        cuts=sorted({lo,hi}|{x['MD'] for x in seq if lo<x['MD']<hi})
        pts=[a.interpolate_node(seq,x) for x in cuts]
        trap=sum(((p['t']+q['t'])[:2]/2*(q['MD']-p['MD']) for p,q in zip(pts,pts[1:])),np.zeros(2))
        err=float(np.linalg.norm(trap-g['true_EN_m']))
        coordqc.append({'well':g['well'],'interval_id':g['interval_id'],'length_m':g['length_m'],
                        'observed_pose_integral_coordinate_difference_m':err,
                        'use':'QC only, never prediction input or output'})
    ids=a.load(strict.OUT/'internal/井号脱敏映射.json')
    strict.table(a.OUT/'坐标姿态一致性复核_脱敏.csv',a.public(coordqc,ids))
    bh=[]
    for r in logs:
        if r['duplicate_of']:continue
        if re.search(a.STRAIGHT+'|'+a.BENT,r['engineering_summary']) or r.get('configuration_during')=='verified_straight':
            bh.append({k:r.get(k) for k in ['well','record_id','date','source_file','sheet','row','start_MD_m','end_MD_m',
                'engineering_summary','configuration_before','configuration_during','configuration_after','evidence_id',
                'transition_notes','surface_rpm','operation_class','reason_codes']})
    strict.dump(a.OUT/'internal/直弯螺杆及有效范围核查.json',bh)
    manifest=a.load(strict.OUT/'internal/来源文件指纹.json')
    unchanged=[]
    for r in manifest:
        passed=strict.sha(strict.ROOT/r['path'])==r['sha256']
        assert passed,r['path']
        unchanged.append({'path':r['path'],'passed':passed})
    strict.dump(a.OUT/'internal/全部原始来源未改动核查.json',unchanged)
    audit={'status':'passed','algorithm_cases':results,'raw_natural_records_reopened':checked,
        'raw_cells_checked':cells,'all_original_source_files_unchanged':len(unchanged),
        'fast_TI_vs_original_matrix_max_error':formula_error,
        'heldout_label_mutation_prediction_change_m':max_label_mutation_error,
        'integration_1_25m_vs_0_15625m_max_endpoint_change_m':max_step_error,
        'max_observed_pose_integral_coordinate_difference_m':max(r['observed_pose_integral_coordinate_difference_m'] for r in coordqc),
        'validation_segments':len(segments),'training_edges':len(edges),
        'no_validation_segment_overlaps_unknown_or_intervention':True,
        'outer_well_isolation_and_train_only_scaling_recomputed':True,
        'user_confirmed_attitudes_match_raw_source':True,
        'prediction_uses_only_initial_pose_and_independent_profiles':True,
        'LLM_requests':0}
    strict.dump(a.OUT/'独立核查.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='algorithm_cases'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
