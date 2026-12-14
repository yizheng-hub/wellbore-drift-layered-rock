"""Three fixed shrinkage strengths; choose by inner held-well circular loss.

Same single-eta curvature fit and screened sections. No endpoint refitting,
no test-well selection, no new geological/engineering inputs or API calls.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import paper2_natural_effective_eta_20261101 as eta

base=eta.base
ROOT=base.ROOT
OUT=ROOT/'output/knowledge_discovery/natural_eta_shrinkage_20261101'
GAMMAS=(0.,.5,1.)
NAMES={'gao_curvature':'Calibrated Gao reference','gamma0':'Zero response / initial tangent',
       'gamma05':'Fixed half response','gamma1':'Original single eta',
       'nested_gamma':'Training-selected shrinkage'}


def dump(name,obj):base.dump(OUT/name,obj)
def table(name,rows):base.strict.table(OUT/name,rows)


def cosine_loss(y,p):
    """Angles of EN vectors; predicted near-zero vectors cannot evade loss."""
    ry,rp=map(float,[np.linalg.norm(y),np.linalg.norm(p)])
    if ry<.01:return None
    if rp<.01:return 2.
    return float(1-np.clip(np.dot(y,p)/(ry*rp),-1.,1.))


def choose(scores):
    minimum=min(r['cosine_loss'] for r in scores)
    # Ties preserve the unshrunk candidate; frozen before new validation.
    return max(r['gamma'] for r in scores if r['cosine_loss']<=minimum+1e-12)


def select_gamma(edges,segments,training,ids):
    """Fit on two wells, validate on the third, equally average three wells."""
    fold_rows=[];prediction_rows=[]
    for validation in sorted(training):
        fit_wells=training-{validation}
        fitted=eta.curvature_fit(edges,fit_wells)
        assert set(fitted['training_wells'])==fit_wells and validation not in fit_wells
        tests=[s for s in segments if s['well']==validation]
        for gamma in GAMMAS:
            rr=[];losses=[];invalid_pred=invalid_true=0
            for s in tests:
                p=eta.predict(s,gamma*fitted['eta_per_m']);y=np.array(s['true_EN_m'])
                loss=cosine_loss(y,p)
                if loss is None:invalid_true+=1
                else:losses.append(loss)
                invalid_pred+=int(np.linalg.norm(p)<.01)
                row=base.legacy.prediction_row(s,{'kind':'inner_gamma'},p)
                row.update({'gamma':gamma,'curvature_eta_per_m':fitted['eta_per_m'],
                    'eta_used_per_m':gamma*fitted['eta_per_m'],'cosine_loss':loss,
                    'inner_training_well_codes':sorted(ids[w] for w in fit_wells),
                    'inner_validation_well_code':ids[validation]})
                rr.append(row);prediction_rows.append(row)
            assert losses,'No defined true directions in an inner validation well.'
            fold_rows.append({'inner_validation_well_code':ids[validation],
                'inner_training_well_codes':sorted(ids[w] for w in fit_wells),
                'gamma':gamma,'curvature_eta_per_m':fitted['eta_per_m'],
                'eta_used_per_m':gamma*fitted['eta_per_m'],'cosine_loss':float(np.mean(losses)),
                'undefined_true_directions':invalid_true,'near_zero_predictions_penalized':invalid_pred,
                **base.legacy.metrics(rr)})
    scores=[{'gamma':gamma,'cosine_loss':float(np.mean([r['cosine_loss'] for r in fold_rows if r['gamma']==gamma])),
             'inner_well_count':len(training)} for gamma in GAMMAS]
    return choose(scores),scores,fold_rows,prediction_rows


def summarize(predictions):
    summary=[];perwell=[]
    for model,name in NAMES.items():
        rr=[r for r in predictions if r['model']==model];pw=[]
        for w in sorted({r['well'] for r in rr}):
            zz=[r for r in rr if r['well']==w]
            row={'well':w,'model':model,**base.legacy.metrics(zz),
                 'angular_cosine_loss':float(np.mean([r['cosine_loss'] for r in zz if r['cosine_loss'] is not None]))}
            perwell.append(row);pw.append(row)
        pooled={**base.legacy.metrics(rr),'angular_cosine_loss':float(np.mean([r['cosine_loss'] for r in rr if r['cosine_loss'] is not None]))}
        summary.append({'model':model,'model_name':name,'aggregation':'pooled_sections',**pooled})
        summary.append({'model':model,'model_name':name,'aggregation':'equal_physical_well','well_count':len(pw),
            'segment_count':len(rr),'distance_MAE_m':float(np.mean([r['distance_MAE_m'] for r in pw])),
            'distance_RMSE_m':float(np.sqrt(np.mean([r['distance_RMSE_m']**2 for r in pw]))),
            'azimuth_MAE_deg':float(np.mean([r['azimuth_MAE_deg'] for r in pw if r['angle_valid_count']])),
            'vector_MAE_m':float(np.mean([r['vector_MAE_m'] for r in pw])),
            'vector_RMSE_m':float(np.sqrt(np.mean([r['vector_RMSE_m']**2 for r in pw]))),
            'angle_valid_count':sum(r['angle_valid_count'] for r in pw),
            'angular_cosine_loss':float(np.mean([r['angular_cosine_loss'] for r in pw]))})
    return summary,perwell


def independent_metrics(predictions,summary):
    worst=0.
    for row in summary:
        if row['aggregation']!='equal_physical_well':continue
        rr=[r for r in predictions if r['model']==row['model']];perwell=[]
        for w in sorted({r['well'] for r in rr}):
            dr=[];dv=[];angles=[];cosines=[]
            for r in rr:
                if r['well']!=w:continue
                y=np.array([r['true_E_m'],r['true_N_m']]);p=np.array([r['pred_E_m'],r['pred_N_m']])
                dr.append(np.linalg.norm(p)-np.linalg.norm(y));dv.append(np.linalg.norm(p-y))
                if np.linalg.norm(y)>=.01:
                    if np.linalg.norm(p)>=.01:
                        d=math.atan2(p[0],p[1])-math.atan2(y[0],y[1])
                        angles.append(abs(math.degrees(math.atan2(math.sin(d),math.cos(d)))))
                        cosines.append(1-math.cos(d))
                    else:cosines.append(2.)
            perwell.append([np.mean(np.abs(dr)),np.mean(np.square(dr)),np.mean(angles),np.mean(dv),np.mean(np.square(dv)),np.mean(cosines)])
        a=np.mean(perwell,axis=0);a[1]=math.sqrt(a[1]);a[4]=math.sqrt(a[4])
        keys=['distance_MAE_m','distance_RMSE_m','azimuth_MAE_deg','vector_MAE_m','vector_RMSE_m','angular_cosine_loss']
        worst=max(worst,max(abs(float(v)-row[k]) for k,v in zip(keys,a)))
    assert worst<1e-9
    return worst


def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(parents=True,exist_ok=True)
    protocol={'date':'2026-11-01','main_candidate':'single eta curvature calibration, user-confirmed; no endpoint coefficient refit',
        'data':'same frozen 20261031 primary 4 wells /19 natural sections /5454.41918367347m',
        'formula':'dt/ds=gamma*eta_kappa*(W/100kN)*c*(n-c*t), dr/ds=t',
        'eta_fit':'signed one-variable least squares; equal wells and within-well length weights; same original estimator',
        'gamma_candidates':list(GAMMAS),'outer':'same four leave-one-physical-well-out folds',
        'inner':'hold one of three outer-training wells out, fit eta on the other two; no outer held-out well used',
        'selection_loss':'1-cos(predicted endpoint azimuth - true endpoint azimuth), section mean within each inner held-out well, then equal mean across three inner wells',
        'selection_implementation':'1-dot(unit_pred_EN,unit_true_EN); no ordinary angular subtraction',
        'near_zero_rule':'true radius<0.01m excluded from direction only for all candidates; predicted radius<0.01m incurs maximal cosine loss2; no candidate-specific omission during selection',
        'tie':'within1e-12 cosine loss prefer gamma1, then0.5, then0 (preserve original response if tied)',
        'distance_tradeoff':'report distance and vector errors; no unrequested distance threshold or secondary selection criterion',
        'fixed_controls':['gamma0 initial-tangent reference','gamma0.5 fixed half response','gamma1 retained original eta','frozen calibrated Gao reference'],
        'refit':'after inner selection, refit eta on all three outer-training wells and apply selected gamma',
        'inputs':'one initial tangent, fixed upper-interface proxy, WOB profiles; no internal test poses or endpoint coordinates in integrator',
        'numerics':'same max1.25m normalized RK4; step0.15625m and independent analytic-evolution quadrature checks',
        'metrics':'same equal-well and pooled distance MAE/RMSE, circular azimuth MAE, vector MAE/RMSE; cosine loss also reported',
        'unchanged':['all19sections','true labels','geology proxy','WOB inputs','raw data','Paper1','Word','previous experiment protocols/results'],
        'external_API_requests':0,'scope':'planned follow-up on repeatedly studied wells; no claim of new external-well validation'}
    dump('冻结实验协议.json',protocol);dump('执行状态.json',{'status':'running'})
    oldout=base.OUT;base.OUT=OUT
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            source_count=base.verify_sources();segments,edges,logs,ids=base.prepare_data()
    finally:base.OUT=oldout
    previous=base.read_table(eta.OUT/'逐段预测_脱敏.csv')
    refs={(r['interval_id'],r['model']):r for r in previous}
    manifest=base.load(OUT/'internal/输入与实现来源.json')
    preserved={path:base.strict.sha(path) for path in [eta.OUT/'逐段预测_脱敏.csv',eta.OUT/'冻结实验协议.json',eta.OUT/'各折有效系数_脱敏.json']}
    for path in [Path(__file__),Path(eta.__file__),*preserved]:
        manifest.append({'path':base.strict.rel(path),'sha256':base.strict.sha(path),'role':'implementation_or_retained_reference'})
    dump('internal/输入与实现来源.json',manifest)
    fits=[];scores_all=[];inner=[];inner_predictions=[];predictions=[];ranges=[];checks=[];mutations=[]
    wells=set(s['well'] for s in segments)
    print(f'Frozen input: {len(wells)} wells, {len(segments)} sections, {len(edges)} curvature observations; {source_count} raw files verified.',flush=True)
    for held in sorted(wells):
        training=wells-{held};gamma,scores,folds,inner_preds=select_gamma(edges,segments,training,ids)
        model=eta.curvature_fit(edges,training)
        selected={'test_well_code':ids[held],'training_well_codes':sorted(ids[w] for w in training),
            'gamma':gamma,'curvature_eta_per_m':model['eta_per_m'],'eta_used_per_m':gamma*model['eta_per_m'],
            'selected_inner_cosine_loss':next(r['cosine_loss'] for r in scores if r['gamma']==gamma),
            'training_curvature_observations':model['training_edges']}
        dump(f'internal/{ids[held]}_外层测试前冻结选择.json',selected);fits.append(selected)
        for rr,dest in [(scores,scores_all),(folds,inner),(inner_preds,inner_predictions)]:
            dest.extend({'outer_test_well_code':ids[held],**r} for r in rr)
        assert all(ids[held] not in r['inner_training_well_codes'] and ids[held]!=r['inner_validation_well_code'] for r in folds)
        # Fresh selector invocation after changing held-out labels and curvature.
        mutated_s=copy.deepcopy(segments);mutated_e=copy.deepcopy(edges)
        for s in mutated_s:
            if s['well']==held:s['true_EN_m']=[1000.,-2000.]
        for e in mutated_e:
            if e['well']==held:e['ki']=999.;e['ka']=-777.;e['wob']=999.
        g2,sc2,_,_=select_gamma(mutated_e,mutated_s,training,ids)
        m2=eta.curvature_fit(mutated_e,training)
        selection_change=max(abs(a['cosine_loss']-b['cosine_loss']) for a,b in zip(scores,sc2))
        assert g2==gamma and selection_change<1e-14 and m2['eta_per_m']==model['eta_per_m']
        mutations.append({'test_well_code':ids[held],'gamma_unchanged':True,'inner_score_max_change':selection_change,
                          'curvature_eta_change':abs(m2['eta_per_m']-model['eta_per_m'])})
        for s in segments:
            if s['well']!=held:continue
            code=s['interval_id'].replace(held,ids[held]);y=np.array(s['true_EN_m'])
            ref=refs[code,'gao_curvature']
            assert np.allclose(y,[float(ref['true_E_m']),float(ref['true_N_m'])],atol=1e-12,rtol=0)
            p=np.array([float(ref['pred_E_m']),float(ref['pred_N_m'])])
            predictions.append({**base.legacy.prediction_row(s,{'kind':'gao_curvature'},p),'cosine_loss':cosine_loss(y,p)})
            candidates={}
            for g,kind in [(0.,'gamma0'),(.5,'gamma05'),(1.,'gamma1')]:
                p,diag=eta.predict(s,g*model['eta_per_m'],diagnostics=True)
                fine=eta.predict(s,g*model['eta_per_m'],step=.15625)
                independent=eta.closed_form_quadrature(s,g*model['eta_per_m'])
                step_change=float(np.linalg.norm(p-fine));analytic_change=float(np.linalg.norm(p-independent))
                assert step_change<1e-7 and analytic_change<1e-7
                reference_change=None
                if g in (0.,1.):
                    old=refs[code,'geometry' if g==0. else 'eta_curvature']
                    reference_change=float(np.linalg.norm(p-[float(old['pred_E_m']),float(old['pred_N_m'])]))
                    assert reference_change<1e-9
                relabel=copy.deepcopy(s);relabel['true_EN_m']=[-999.,999.]
                assert np.array_equal(p,eta.predict(relabel,g*model['eta_per_m']))
                row={**base.legacy.prediction_row(s,{'kind':kind},p),'gamma':g,
                     'curvature_eta_per_m':model['eta_per_m'],'eta_used_per_m':g*model['eta_per_m'],
                     'cosine_loss':cosine_loss(y,p)}
                predictions.append(row);candidates[g]=row
                checks.append({'well':held,'interval_id':s['interval_id'],'gamma':g,'fine_step_change_m':step_change,
                    'independent_quadrature_change_m':analytic_change,'original_reference_change_m':reference_change})
                ranges.append({'well':held,'interval_id':s['interval_id'],'gamma':g,**diag})
            predictions.append({**candidates[gamma],'model':'nested_gamma'})
        print(f"Held out {ids[held]}: gamma={gamma:g}; eta_kappa={model['eta_per_m']:.9g}; inner cosine loss={selected['selected_inner_cosine_loss']:.6f}",flush=True)
    summary,perwell=summarize(predictions)
    independent_error=independent_metrics(predictions,summary)
    table('模型比较指标.csv',summary);table('逐井指标_脱敏.csv',base.legacy.public(perwell,ids))
    table('逐段留出预测_脱敏.csv',base.legacy.public(predictions,ids))
    table('各折收缩选择_脱敏.csv',fits);dump('各折收缩选择_脱敏.json',fits)
    table('内层候选汇总_脱敏.csv',scores_all);table('内层逐井验证_脱敏.csv',inner)
    table('内层逐段验证预测_脱敏.csv',base.legacy.public(inner_predictions,ids))
    table('积分核查_脱敏.csv',base.legacy.public(checks,ids))
    table('预测轨迹范围_脱敏.csv',base.legacy.public(ranges,ids))
    assert len(predictions)==19*len(NAMES)
    assert all(sum(r['model']==m for r in predictions)==19 for m in NAMES)
    assert all(base.strict.sha(p)==digest for p,digest in preserved.items())
    assert cosine_loss(np.array([1.,0.]),np.zeros(2))==2.
    a,b=np.deg2rad([359.,1.])
    assert abs(cosine_loss(np.array([math.sin(a),math.cos(a)]),np.array([math.sin(b),math.cos(b)]))-(1-math.cos(math.radians(2))))<1e-14
    assert choose([{'gamma':g,'cosine_loss':1.} for g in GAMMAS])==1.
    for path in OUT.glob('*脱敏.*'):
        assert not any(w in path.read_text(encoding='utf-8-sig') for w in wells),path
    verification={'status':'passed','raw_files_verified':source_count,'same_sections':19,'same_wells':4,
        'same_length_m':sum(s['length_m'] for s in segments),'same_curvature_observations':len(edges),
        'outer_test_label_and_curvature_mutation':mutations,
        'independent_metric_recompute_max_error':independent_error,
        'step_refinement_max_change_m':max(r['fine_step_change_m'] for r in checks),
        'independent_quadrature_max_change_m':max(r['independent_quadrature_change_m'] for r in checks),
        'gamma0_and_gamma1_reproduce_retained_references':True,'test_label_mutation_prediction_unchanged':True,
        'angle_wrap_and_near_zero_prediction_penalty_tests':True,'tie_preserves_gamma1':True,
        'retained_protocol_and_results_unchanged':True,'public_identity_scan_passed':True,
        'angular_valid_counts':{r['model']:r['angle_valid_count'] for r in summary if r['aggregation']=='equal_physical_well'}}
    dump('独立核查.json',verification)
    print('Equal-well results:',flush=True)
    for r in summary:
        if r['aggregation']=='equal_physical_well':print(r,flush=True)
    dump('执行状态.json',{'status':'completed','outer_folds':4,'inner_validation_wells_per_outer_fold':3,
        'gamma_candidates':list(GAMMAS),'new_model':'nested_gamma','old_results_overwritten':False,'word_modified':False})


if __name__=='__main__':main()
