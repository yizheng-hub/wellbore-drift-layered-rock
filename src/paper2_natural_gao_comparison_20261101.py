"""Same-cohort nested well-wise comparison of a Gao-derived regional model.

Reads the latest screened natural sections, not the old three-interval labels.
No external model calls. Source data, Paper 1, Word and previous runs stay intact.
"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import warnings

import numpy as np

import paper2_classical_adaptation_20261023 as legacy
import paper2_strict_natural_cohort_20261023 as strict
from paper2_gao_orthotropic_core import formation_parameters

ROOT = strict.ROOT
SCREEN = ROOT / 'intermediate/frozen/natural_interval_screening_20261031'
OUT = ROOT / 'output/knowledge_discovery/natural_gao_comparison_20261101'
H_GRID = [-0.5, -0.2, 0.2, 0.4, 0.6]
BETA_GRID = [-0.5, 0.5]
MODEL_NAMES = {
    'geometry': 'Initial-tangent reference',
    'gao_calibrated': 'Calibrated Gao structure',
    'prescribed_rpm': 'Gao + prescribed RPM modulation',
    'llm_candidate_pool': 'Gao + expanded candidate pool',
}


def dump(path, obj):
    strict.dump(path, obj)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_table(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig', newline='')))


def protocol():
    return {
        'date': '2026-11-01',
        'response': 'EN displacement of each screened, same-layer continuous natural section',
        'data': 'frozen 20261031 primary cohort; no additive motor-speed interpretation',
        'minimum_section_m': 30,
        'inclination_deg': [0, 3],
        'attitude': 'upper-interface orientation proxy between consecutive known interfaces; no extrapolation',
        'gao_source': 'Gao and Liu (1990), Eq.12, transverse-isotropic special case with isotropic bit',
        'gao_source_url': 'https://www.syxb-cps.com.cn/CN/10.7623/syxb199002011',
        'G': 'h*c/(1-h*c^2)*(n-c*t), c=n dot t; dimensionless formation response',
        'curvature_mapping': 'dt/ds = a*(W/100 kN)*M(z;beta)*G; dr/ds=t',
        'calibrated_reference': 'M=1; h chosen in inner training wells; nonnegative shared a fitted to training curvature',
        'h_grid': H_GRID,
        'beta_grid_for_nonconstant_modulations': BETA_GRID,
        'rpm_standardization': 'equal-well, within-well length-weighted training mean and RMS deviation; scale >=1 rpm; clip z to [-2,2]',
        'prescribed_modulation': 'exp(beta*z)',
        'additional_assistant_proposals': ['exp(beta*tanh(z))', '1+beta*tanh(z)'],
        'proposal_origin': 'current-session language-model assistant, theory/semantics-based proposals; no current-run labels or scores fed back into generation',
        'proposal_version': 'two frozen local proposals; not the historical Gemini API batch',
        'parameter_count': 'one fitted nonnegative gain; finite h setting; at most one RPM modulation coefficient',
        'fit_loss': 'equal-well, length-weighted squared 3D tangent-plane curvature residual',
        'selection_loss': 'mean endpoint vector error within each validation well, then equal average over training validation wells',
        'outer_validation': 'leave one of four physical wells out; all its sections held together',
        'inner_validation': 'leave one of the three outer-training wells out; fit on two wells',
        'selection_tie_m': 1e-9,
        'tie_rule': 'prefer identity, then smaller |beta|, smaller |h|, signed h, candidate order',
        'heldout_inputs': 'one initial tangent, section length, bedding proxy, depth-assigned WOB and surface RPM only',
        'heldout_forbidden': 'internal measured poses and endpoint coordinates do not enter integration',
        'integrator': 'normalized RK4, max step 1.25 m; final OOF predictions checked against 0.15625 m',
        'main_aggregation': 'equal physical wells; RMSE=sqrt(equal-well average of within-well MSE)',
        'other_aggregation': 'pooled sections reported separately',
        'angular_error': 'shortest circular difference in degrees; omit if either radius <0.01 m; count omissions',
        'no_score_based_exclusions': True,
        'external_API_requests': 0,
        'original_data_modified': False,
        'word_modified': False,
        'status_of_evidence': 'exploratory nested leave-well-out evaluation on previously studied wells, not new external wells',
    }


def candidates():
    result = []
    for shape in ['identity', 'exp_z', 'exp_tanh_z', 'one_plus_tanh_z']:
        for h in H_GRID:
            for beta in ([0.] if shape == 'identity' else BETA_GRID):
                result.append({'candidate_id': f'C{len(result)+1:02d}', 'shape': shape,
                               'h': h, 'beta': beta,
                               'origin': 'classical' if shape == 'identity' else
                               'prescribed' if shape == 'exp_z' else 'current_session_LLM_proposal'})
    return result


def modulation(shape, beta, z):
    if shape == 'identity': return 1.
    if shape == 'exp_z': return math.exp(beta*z)
    if shape == 'exp_tanh_z': return math.exp(beta*math.tanh(z))
    if shape == 'one_plus_tanh_z': return 1.+beta*math.tanh(z)
    raise ValueError(shape)


def verify_sources():
    original = load(strict.OUT/'internal/来源文件指纹.json')
    checked = []
    for r in original:
        if r['role'] not in {'raw_drilling_log', 'raw_trajectory'}: continue
        actual = strict.sha(ROOT/r['path'])
        assert actual == r['sha256'], f"Raw source changed; rescreen first: {r['path']}"
        checked.append({'path': r['path'], 'sha256': actual, 'role': r['role']})
    attitudes, _ = legacy.attitude()
    files = [SCREEN/'筛选协议.json', SCREEN/'筛选复算汇总.json',
             SCREEN/'internal/primary_产状匹配可用段.csv',
             SCREEN/'internal/primary_工况区间.csv',
             SCREEN/'internal/primary_逐条日志账本.json',
             SCREEN/'internal/井号脱敏映射.json', attitudes,
             Path(__file__), Path(legacy.__file__), Path(strict.__file__),
             ROOT/'src/paper2_gao_orthotropic_core.py']
    checked += [{'path': strict.rel(p), 'sha256': strict.sha(p), 'role': 'selected_input_or_code'} for p in files]
    dump(OUT/'internal/输入与实现来源.json', checked)
    return len([r for r in checked if r['role'] in {'raw_drilling_log','raw_trajectory'}])


def prepare_data():
    logs = load(SCREEN/'internal/primary_逐条日志账本.json')
    ids = load(SCREEN/'internal/井号脱敏映射.json')
    atoms = legacy.csv(SCREEN/'internal/primary_工况区间.csv')
    intervals = legacy.csv(SCREEN/'internal/primary_产状匹配可用段.csv')
    for row in atoms + intervals:
        row['record_ids'] = json.loads(row['record_ids'])
    old_out = legacy.OUT
    legacy.OUT = OUT
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            segments, edges = legacy.model_data(logs, atoms, intervals, ids)
    finally:
        legacy.OUT = old_out
    expected = load(SCREEN/'筛选复算汇总.json')['primary']['attitude_matched_usable']
    assert len(segments) == expected['segments'] == 19
    assert len({s['well'] for s in segments}) == expected['wells'] == 4
    assert abs(sum(s['length_m'] for s in segments)-expected['length_m']) < 1e-6
    bad = [r for r in atoms if r['operation_class'] != 'natural_inferred']
    overlap = sum(max(0., min(s['end_MD_m'],a['end_MD_m'])-max(s['start_MD_m'],a['start_MD_m']))
                  for s in segments for a in bad if s['well']==a['well'])
    assert overlap < 1e-6
    for s in segments:
        assert abs(sum(p['hi']-p['lo'] for p in s['profiles'])-s['length_m']) < 1e-6
        assert math.isclose(np.linalg.norm(s['initial_tangent']),1.,abs_tol=1e-12)
        assert np.linalg.norm(s['true_EN_m']) <= s['length_m']*math.sin(math.radians(3))+0.5
        assert all(p['hi'] > p['lo'] and p['wob'] > 1 and p['rpm'] >= 30 for p in s['profiles'])
    dump(OUT/'数据构建汇总.json', {'wells':4,'sections':19,
        'length_m':sum(s['length_m'] for s in segments),'curvature_observations':len(edges),
        'unknown_or_intervention_overlap_m':overlap,'screened_cohort_preserved':True})
    return segments, edges, logs, ids


def fit(edges, wells, candidate):
    rr = [r for r in edges if r['well'] in wells]
    totals=Counter()
    for r in rr: totals[r['well']] += r['ds']
    weights=[r['ds']/totals[r['well']]/len(wells) for r in rr]
    mu=sum(w*r['rpm'] for w,r in zip(weights,rr))
    sigma=max(1.,math.sqrt(sum(w*(r['rpm']-mu)**2 for w,r in zip(weights,rr))))
    numerator=denominator=0.
    for w,r in zip(weights,rr):
        t=np.asarray(r['t']); n=np.asarray(r['normal'])
        g=legacy.force_vector(t,n,candidate['h'])
        z=max(-2.,min(2.,(r['rpm']-mu)/sigma))
        f=r['wob']/100*modulation(candidate['shape'],candidate['beta'],z)
        xi=f*float(g@np.asarray(r['ei'])); xa=f*float(g@np.asarray(r['ea']))
        numerator += w*(xi*r['ki']+xa*r['ka'])
        denominator += w*(xi*xi+xa*xa)
    gain=max(0.,numerator/denominator) if denominator > 1e-24 else 0.
    return {**candidate,'gain_per_m':gain,'rpm_train_mean':mu,'rpm_train_scale':sigma,
            'training_wells':sorted(wells),'training_edges':len(rr)}


def integrate(initial_tangent, profiles, normal, model, step=1.25):
    """No endpoint or internal measured tangent is accepted by this function."""
    tx,ty,tz=map(float,initial_tangent)
    if model['shape']=='geometry' or model.get('gain_per_m',0.)==0:
        length=sum(p['hi']-p['lo'] for p in profiles)
        return np.array([tx*length,ty*length])
    nx,ny,nz=normal; h=model['h']; ex=ey=0.
    def normalize(x,y,z):
        norm=math.sqrt(x*x+y*y+z*z)
        return x/norm,y/norm,z/norm
    def rhs(x,y,z,gain):
        c=nx*x+ny*y+nz*z
        factor=gain*h*c/(1.-h*c*c)
        return factor*(nx-c*x),factor*(ny-c*y),factor*(nz-c*z)
    for p in profiles:
        length=p['hi']-p['lo']; count=max(1,math.ceil(length/step)); ds=length/count
        z=max(-2.,min(2.,(p['rpm']-model['rpm_train_mean'])/model['rpm_train_scale']))
        gain=model['gain_per_m']*(p['wob']/100)*modulation(model['shape'],model['beta'],z)
        for _ in range(count):
            a=rhs(tx,ty,tz,gain)
            v2=normalize(tx+.5*ds*a[0],ty+.5*ds*a[1],tz+.5*ds*a[2])
            b=rhs(*v2,gain)
            v3=normalize(tx+.5*ds*b[0],ty+.5*ds*b[1],tz+.5*ds*b[2])
            c=rhs(*v3,gain)
            v4=normalize(tx+ds*c[0],ty+ds*c[1],tz+ds*c[2])
            d=rhs(*v4,gain)
            ex += ds*(tx+2*v2[0]+2*v3[0]+v4[0])/6
            ey += ds*(ty+2*v2[1]+2*v3[1]+v4[1])/6
            tx,ty,tz=normalize(tx+ds*(a[0]+2*b[0]+2*c[0]+d[0])/6,
                               ty+ds*(a[1]+2*b[1]+2*c[1]+d[1])/6,
                               tz+ds*(a[2]+2*b[2]+2*c[2]+d[2])/6)
    return np.array([ex,ey])


def predict(s, model, step=1.25):
    return integrate(s['initial_tangent'],s['profiles'],s['normal'],model,step)


def summarize(rows):
    result=[]; perwell=[]
    for kind in MODEL_NAMES:
        rr=[r for r in rows if r['model']==kind]
        for well in sorted({r['well'] for r in rr}):
            r=[v for v in rr if v['well']==well]
            perwell.append({'well':well,'model':kind,**legacy.metrics(r)})
        pw=[p for p in perwell if p['model']==kind]
        pooled=legacy.metrics(rr)
        result.append({'model':kind,'model_name':MODEL_NAMES[kind],'aggregation':'pooled_sections',**pooled})
        result.append({'model':kind,'model_name':MODEL_NAMES[kind],'aggregation':'equal_physical_well',
            'well_count':len(pw),'segment_count':len(rr),
            'distance_MAE_m':float(np.mean([p['distance_MAE_m'] for p in pw])),
            'distance_RMSE_m':float(np.sqrt(np.mean([p['distance_RMSE_m']**2 for p in pw]))),
            'azimuth_MAE_deg':float(np.mean([p['azimuth_MAE_deg'] for p in pw if p['angle_valid_count']])),
            'vector_MAE_m':float(np.mean([p['vector_MAE_m'] for p in pw])),
            'vector_RMSE_m':float(np.sqrt(np.mean([p['vector_RMSE_m']**2 for p in pw]))),
            'angle_valid_count':sum(p['angle_valid_count'] for p in pw)})
    return result,perwell


def validate(segments, edges, ids, pool):
    wells=sorted({s['well'] for s in segments}); predictions=[]; fits=[]; trials=[]; cached={}
    def get_fit(train,c):
        key=(tuple(sorted(train)),c['candidate_id'])
        if key not in cached: cached[key]=fit(edges,train,c)
        return cached[key]
    groups={
        'gao_calibrated':[c for c in pool if c['shape']=='identity'],
        'prescribed_rpm':[c for c in pool if c['shape'] in {'identity','exp_z'}],
        'llm_candidate_pool':pool,
    }
    for held in wells:
        train=set(wells)-{held}; test=[s for s in segments if s['well']==held]
        local=[]
        for c in pool:
            losses=[]
            for inner_held in sorted(train):
                train2=train-{inner_held}; m=get_fit(train2,c)
                ss=[s for s in segments if s['well']==inner_held]
                errors=[float(np.linalg.norm(predict(s,m)-s['true_EN_m'])) for s in ss]
                losses.append(float(np.mean(errors)))
            row={**c,'outer_held_out_well':held,'outer_training_wells':sorted(train),
                 'inner_validation_wells':sorted(train),'inner_equal_well_vector_MAE_m':float(np.mean(losses)),
                 'inner_well_losses_m':losses}
            local.append(row);trials.append(row)
        selected=[]
        for kind,cc in groups.items():
            allowed={c['candidate_id'] for c in cc}
            rr=[r for r in local if r['candidate_id'] in allowed]
            minimum=min(r['inner_equal_well_vector_MAE_m'] for r in rr)
            tied=[r for r in rr if r['inner_equal_well_vector_MAE_m'] <= minimum+1e-9]
            best=min(tied,key=lambda r:(r['shape']!='identity',abs(r['beta']),abs(r['h']),r['h'],r['candidate_id']))
            c=next(c for c in cc if c['candidate_id']==best['candidate_id'])
            selected.append({'model':kind,'outer_held_out_well':held,
                             **get_fit(train,c),'inner_selection_loss_m':best['inner_equal_well_vector_MAE_m']})
        # Save selected training-only results before evaluating the outer well.
        dump(OUT/'internal'/f'{ids[held]}_测试前冻结选择.json',selected)
        for s in test:
            model={'shape':'geometry'}
            predictions.append(legacy.prediction_row(s,{'kind':'geometry'},predict(s,model)))
        for m in selected:
            assert held not in m['training_wells']
            fits.append(m)
            for s in test:
                r=legacy.prediction_row(s,{'kind':m['model']},predict(s,m))
                r['selected_candidate']=m['candidate_id']
                predictions.append(r)
        print(f'Completed outer fold {ids[held]}: {len(test)} sections; '+
              ', '.join(f"{m['model']}={m['candidate_id']}" for m in selected),flush=True)
    strict.table(OUT/'internal/逐段留出预测.csv',predictions)
    dump(OUT/'internal/各折参数与公式.json',fits)
    dump(OUT/'internal/训练内部候选选择.json',trials)
    strict.table(OUT/'逐段留出预测_脱敏.csv',legacy.public(predictions,ids))
    summary,perwell=summarize(predictions)
    strict.table(OUT/'模型比较指标.csv',summary)
    strict.table(OUT/'逐井验证指标_脱敏.csv',legacy.public(perwell,ids))
    publicfits=[]
    for m in fits:
        publicfits.append({**{k:v for k,v in m.items() if k not in {'training_wells','outer_held_out_well'}},
                           'test_well_code':ids[m['outer_held_out_well']],
                           'training_well_codes':[ids[w] for w in m['training_wells']]})
    dump(OUT/'各折公式与参数_脱敏.json',publicfits)
    return predictions,fits,summary,perwell


def audits(segments,edges,logs,ids,predictions,fits,pool):
    results=[]
    def check(name, value):
        assert value, name
        results.append({'case':name,'passed':True})
    rng=np.random.default_rng(20261101); theory_error=0.
    for _ in range(100):
        i,a,d,p=rng.uniform(0,3),rng.uniform(0,360),rng.uniform(0,30),rng.uniform(0,360)
        h=float(rng.choice(H_GRID)); original=formation_parameters(i,a,d,p,h,h)
        _,n,_=__import__('paper2_gao_orthotropic_core').frames(i,a,d,p)
        fast=legacy.force_vector(legacy.tangent(i,a),n,h)
        theory_error=max(theory_error,float(np.max(np.abs(fast-original['force_parameter_world_vector']))))
    check('TI_response_matches_original_orthotropic_matrix',theory_error<1e-12)
    check('all_candidate_modulations_strictly_positive',all(modulation(c['shape'],c['beta'],z)>0
          for c in pool for z in np.linspace(-2,2,101)))
    scheme_error=0.; step_error=0.; mutation_error=0.; fit_error=0.
    for m in fits:
        recalculated=fit(edges,set(m['training_wells']),m)
        fit_error=max(fit_error,*[abs(recalculated[k]-m[k]) for k in ['gain_per_m','rpm_train_mean','rpm_train_scale']])
        for s in segments:
            if s['well']!=m['outer_held_out_well']: continue
            p=predict(s,m); fine=predict(s,m,.15625)
            step_error=max(step_error,float(np.linalg.norm(p-fine)))
            altered=copy.deepcopy(s);altered['true_EN_m']=[1e9,-1e9]
            mutation_error=max(mutation_error,float(np.linalg.norm(predict(altered,m)-p)))
            if m['shape'] in {'identity','exp_z'}:
                old={'kind':'C0','h':m['h'],'gamma':m['beta'],'gain_inc_per_m':m['gain_per_m'],
                     'gain_decreasing_az_per_m':m['gain_per_m'],'rpm_train_mean':m['rpm_train_mean'],
                     'rpm_train_scale':m['rpm_train_scale']}
                scheme_error=max(scheme_error,float(np.linalg.norm(legacy.predict(s,old)-p)))
    check('closed_form_nonnegative_gain_recomputed',fit_error<1e-12)
    check('shared_gain_RK4_matches_existing_vector_implementation',scheme_error<1e-8)
    check('RK4_step_refinement_endpoint_change_below_1cm',step_error<.01)
    check('test_endpoint_mutation_does_not_change_prediction',mutation_error==0)
    # Verify that changing a held-out well cannot affect its training selection.
    isolation_error=0.
    for m in fits:
        altered=copy.deepcopy(edges)
        for e in altered:
            if e['well']==m['outer_held_out_well']: e.update(ki=999.,ka=-999.,rpm=999.)
        again=fit(altered,set(m['training_wells']),m)
        isolation_error=max(isolation_error,*[abs(again[k]-m[k]) for k in ['gain_per_m','rpm_train_mean','rpm_train_scale']])
    check('heldout_curvature_and_RPM_do_not_affect_fit_or_scaling',isolation_error<1e-12)
    oldout=legacy.OUT;legacy.OUT=OUT
    try:
        from paper2_classical_adaptation_audit_20261023 import raw_cell_audit
        used={p['record_id'] for s in segments for p in s['profiles']}
        checked,cells=raw_cell_audit([r for r in logs if r['record_id'] in used])
    finally: legacy.OUT=oldout
    nodes,_=legacy.raw_nodes(segments); qc=[]
    for s in segments:
        seq=nodes[(s['source_file'],s['sheet'])];lo,hi=s['start_MD_m'],s['end_MD_m']
        cuts=sorted({lo,hi}|{r['MD'] for r in seq if lo<r['MD']<hi})
        states=[legacy.interpolate_node(seq,md) for md in cuts]
        integral=sum(((a['t']+b['t'])[:2]/2*(b['MD']-a['MD']) for a,b in zip(states,states[1:])),np.zeros(2))
        qc.append({'well':s['well'],'interval_id':s['interval_id'],
                   'pose_integral_vs_coordinate_difference_m':float(np.linalg.norm(integral-s['true_EN_m'])),
                   'purpose':'label QC only; not prediction input'})
    strict.table(OUT/'坐标姿态一致性_脱敏.csv',legacy.public(qc,ids))
    check('predictions_cover_same_19_sections_for_every_model',all(
        {r['interval_id'] for r in predictions if r['model']==m}=={s['interval_id'] for s in segments}
        for m in MODEL_NAMES))
    return {'status':'passed','checks':results,'theory_equivalence_max_abs_error':theory_error,
            'gain_recompute_max_abs_error':fit_error,'vector_RK4_equivalence_max_error_m':scheme_error,
            'integration_refinement_max_change_m':step_error,'endpoint_mutation_change_m':mutation_error,
            'heldout_input_mutation_fit_change':isolation_error,'raw_used_log_records_reopened':checked,
            'raw_log_cells_checked':cells,'coordinate_pose_max_difference_m':max(r['pose_integral_vs_coordinate_difference_m'] for r in qc)}


def main():
    sys.stdout.reconfigure(encoding='utf-8'); started=time.time()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'internal').mkdir(exist_ok=True)
    pool=candidates()
    dump(OUT/'冻结实验协议.json',protocol())
    dump(OUT/'训练前冻结候选.json',pool)
    dump(OUT/'执行状态.json',{'status':'running','external_API_requests':0})
    source_count=verify_sources()
    print(f'Raw source fingerprints verified: {source_count}; frozen candidates: {len(pool)}',flush=True)
    segments,edges,logs,ids=prepare_data()
    predictions,fits,summary,perwell=validate(segments,edges,ids,pool)
    audit=audits(segments,edges,logs,ids,predictions,fits,pool)
    dump(OUT/'独立核查.json',audit)
    # Fit an all-data descriptive formula for each family; these are not OOF models.
    allfits=[]
    trials=load(OUT/'internal/训练内部候选选择.json')
    for kind,shapes in [('gao_calibrated',{'identity'}),('prescribed_rpm',{'identity','exp_z'}),
                        ('llm_candidate_pool',{'identity','exp_z','exp_tanh_z','one_plus_tanh_z'})]:
        # Recompute leave-one-well-out candidate loss on all wells for deployment
        # selection. Never use these full-data choices to change the OOF summary.
        scores=[]
        wells={s['well'] for s in segments}
        for c in [v for v in pool if v['shape'] in shapes]:
            losses=[]
            for held in sorted(wells):
                m=fit(edges,wells-{held},c)
                losses.append(float(np.mean([np.linalg.norm(predict(s,m)-s['true_EN_m'])
                                              for s in segments if s['well']==held])))
            scores.append((float(np.mean(losses)),c))
        minimum=min(x[0] for x in scores)
        tied=[(v,c) for v,c in scores if v <= minimum+1e-9]
        loss,c=min(tied,key=lambda x:(x[1]['shape']!='identity',abs(x[1]['beta']),abs(x[1]['h']),x[1]['h'],x[1]['candidate_id']))
        m=fit(edges,wells,c)
        m.pop('training_wells');m.update(model=kind,training_well_codes=sorted(ids[w] for w in wells),
                                      full_data_selection_loss_m=loss,use='descriptive full-cohort formula; not used to claim cross-validated accuracy')
        allfits.append(m)
    dump(OUT/'全样本描述性公式_非留出成绩.json',allfits)
    dump(OUT/'执行状态.json',{'status':'completed','wells':4,'sections':19,
        'length_m':sum(s['length_m'] for s in segments),'curvature_observations':len(edges),
        'candidate_count':len(pool),'outer_folds':4,'inner_folds_per_outer':3,
        'OOF_predictions':len(predictions),'external_API_requests':0,'audit':audit['status'],
        'elapsed_seconds':time.time()-started,'word_modified':False})
    print(json.dumps([r for r in summary if r['aggregation']=='equal_physical_well'],ensure_ascii=False,indent=2),flush=True)
    print('AUDIT',json.dumps(audit,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
