"""Normal-plus-strike effective curvature; bounded theory-based comparisons.

Coefficients fit curvature only. All structural/regularization selection is
inside the three training wells. Original data and results stay read-only.
"""
from __future__ import annotations

from collections import Counter
import copy
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import paper2_natural_effective_eta_20261101 as eta
import paper2_natural_eta_shrinkage_20261101 as shrink

base=eta.base
ROOT=base.ROOT
OUT=ROOT/'output/knowledge_discovery/natural_two_direction_20261101'
RIDGES=(0.,.1,1.,10.,None)  # None: strike coefficient fixed to zero.
FAMILIES={'length_ls':('length','ls'),'length_huber':('length','huber'),
          'section_ls':('section','ls'),'section_huber':('section','huber')}


def dump(name,obj):base.dump(OUT/name,obj)
def table(name,rows):base.strict.table(OUT/name,rows)
def strike(phi):
    p=math.radians(float(phi));return np.array([math.cos(p),-math.sin(p),0.])


def fields(t,n,s,wob):
    cn=float(t@n);cs=float(t@s);w=wob/100.
    return np.column_stack([w*cn*(n-cn*t),w*cs*(s-cs*t)])


def weighted_median(values,weights):
    order=np.argsort(values);v=np.asarray(values)[order];w=np.asarray(weights)[order]
    return float(v[np.searchsorted(np.cumsum(w),.5*np.sum(w))])


def design(edges,segments,wells,weighting):
    ss={s['interval_id']:s for s in segments if s['well'] in wells}
    rr=[e for e in edges if e['well'] in wells];lengths=Counter();counts=Counter()
    for e in rr:lengths[e['well']]+=e['ds']
    for s in ss.values():counts[s['well']]+=1
    x=[];y=[];weights=[]
    for e in rr:
        section=ss[e['interval_id']];t=np.asarray(e['t']);n=np.asarray(e['normal'])
        s=strike(section['down_dip_azimuth_deg'])
        assert abs(n@s)<1e-12
        x.append(fields(t,n,s,e['wob']))
        y.append(e['ki']*np.asarray(e['ei'])+e['ka']*np.asarray(e['ea']))
        denominator=lengths[e['well']] if weighting=='length' else counts[e['well']]*section['length_m']
        weights.append(e['ds']/denominator/len(wells))
    weights=np.array(weights)
    assert abs(weights.sum()-1)<1e-9
    for w in wells:assert abs(sum(q for q,e in zip(weights,rr) if e['well']==w)-1/len(wells))<1e-9
    return np.array(x),np.array(y),weights


def fit(edges,segments,wells,family,ridge):
    weighting,loss=FAMILIES[family];X,y,w=design(edges,segments,wells,weighting)
    scale=np.sqrt(np.einsum('i,ijk,ijk->k',w,X,X))
    assert np.all(scale>1e-12)
    Z=X/scale;columns=1 if ridge is None else 2;Z=Z[:,:,:columns]
    penalty=np.zeros((columns,columns))
    if columns==2:penalty[1,1]=ridge
    def solve(weights):
        gram=np.einsum('i,ijk,ijl->kl',weights,Z,Z)+penalty
        rhs=np.einsum('i,ijk,ij->k',weights,Z,y)
        return np.linalg.solve(gram,rhs)
    coefficient=solve(w);iterations=0;delta=None;converged=True
    if loss=='huber':
        # Scale from a single-normal LS residual on this training set only.
        f=X[:,:,0];single=float(np.einsum('i,ij,ij',w,f,y)/np.einsum('i,ij,ij',w,f,f))
        residual=np.linalg.norm(y-single*f,axis=1)
        sigma=weighted_median(residual,w)
        delta=1.345*max(sigma,1e-12)
        converged=False
        for iterations in range(1,301):
            r=np.linalg.norm(y-np.einsum('ijk,k->ij',Z,coefficient),axis=1)
            huber=np.minimum(1.,delta/np.maximum(r,1e-30))
            nxt=solve(w*huber)
            if np.linalg.norm(nxt-coefficient)<=1e-12+1e-8*np.linalg.norm(coefficient):
                coefficient=nxt;converged=True;break
            coefficient=nxt
        assert converged,'Huber IRLS failed to converge; do not silently use last iterate.'
    physical=np.zeros(2);physical[:columns]=coefficient/scale[:columns]
    gram=np.einsum('i,ijk,ijl->kl',w,X/scale,X/scale)
    return {'eta_n_per_m':float(physical[0]),'eta_s_per_m':float(physical[1]),
        'family':family,'ridge':ridge,'training_wells':sorted(wells),'training_edges':len(w),
        'feature_RMS':scale.tolist(),'normalized_design_Gram_condition':float(np.linalg.cond(gram)),
        'huber_delta_per_m':delta,'huber_iterations':iterations,'converged':converged}


def integrate(initial_tangent,profiles,normal,axis,eta_n,eta_s,step=1.25,diagnostics=False):
    if eta_s==0.:
        return eta.integrate(initial_tangent,profiles,normal,eta_n,step,diagnostics)
    tx,ty,tz=map(float,initial_tangent);nx,ny,nz=map(float,normal);sx,sy,sz=map(float,axis)
    ex=ey=0.;max_i=math.degrees(math.acos(np.clip(tz,-1,1)))
    def unit(x,y,z):
        length=math.sqrt(x*x+y*y+z*z);return x/length,y/length,z/length
    def rhs(x,y,z,ratio):
        cn=nx*x+ny*y+nz*z;cs=sx*x+sy*y+sz*z
        gn=ratio*eta_n*cn;gs=ratio*eta_s*cs
        return gn*(nx-cn*x)+gs*(sx-cs*x),gn*(ny-cn*y)+gs*(sy-cs*y),gn*(nz-cn*z)+gs*(sz-cs*z)
    for p in profiles:
        length=p['hi']-p['lo'];count=max(1,math.ceil(length/step));ds=length/count;ratio=p['wob']/100.
        for _ in range(count):
            a=rhs(tx,ty,tz,ratio)
            v2=unit(tx+.5*ds*a[0],ty+.5*ds*a[1],tz+.5*ds*a[2]);b=rhs(*v2,ratio)
            v3=unit(tx+.5*ds*b[0],ty+.5*ds*b[1],tz+.5*ds*b[2]);c=rhs(*v3,ratio)
            v4=unit(tx+ds*c[0],ty+ds*c[1],tz+ds*c[2]);d=rhs(*v4,ratio)
            ex+=ds*(tx+2*v2[0]+2*v3[0]+v4[0])/6;ey+=ds*(ty+2*v2[1]+2*v3[1]+v4[1])/6
            tx,ty,tz=unit(tx+ds*(a[0]+2*b[0]+2*c[0]+d[0])/6,
                          ty+ds*(a[1]+2*b[1]+2*c[1]+d[1])/6,
                          tz+ds*(a[2]+2*b[2]+2*c[2]+d[2])/6)
            if diagnostics:max_i=max(max_i,math.degrees(math.acos(np.clip(tz,-1,1))))
    pred=np.array([ex,ey])
    if diagnostics:return pred,{'predicted_max_inclination_deg':max_i,'final_tangent':[tx,ty,tz]}
    return pred


def predict(s,model,step=1.25,diagnostics=False):
    return integrate(s['initial_tangent'],s['profiles'],s['normal'],strike(s['down_dip_azimuth_deg']),
                     model['eta_n_per_m'],model['eta_s_per_m'],step,diagnostics)


def quadrature(s,model):
    # Independent solution: t(u)=exp(Bu)t0 / ||exp(Bu)t0||, u=integral(W/W0 ds).
    from scipy.integrate import quad
    n=np.asarray(s['normal']);axis=strike(s['down_dip_azimuth_deg']);third=np.cross(n,axis)
    frame=np.column_stack([n,axis,third]);coeff=frame.T@np.asarray(s['initial_tangent'])
    eigen=np.array([model['eta_n_per_m'],model['eta_s_per_m'],0.]);accumulated=0.;position=np.zeros(2)
    for p in s['profiles']:
        ratio=p['wob']/100.;length=p['hi']-p['lo']
        def component(ds,j):
            exponents=eigen*(accumulated+ratio*ds);exponents-=max(exponents)
            a=coeff*np.exp(exponents);return float((frame@a)[j]/np.linalg.norm(a))
        for j in range(2):position[j]+=quad(component,0.,length,args=(j,),epsabs=1e-9,epsrel=1e-9)[0]
        accumulated+=ratio*length
    return position


def select(edges,segments,training,ids,families):
    trials=[];fit_cache={};candidate_order=[(family,ridge) for family in families for ridge in RIDGES]
    for family,ridge in candidate_order:
        losses=[];nearzero=0
        for validation in sorted(training):
            fit_wells=training-{validation};key=(tuple(sorted(fit_wells)),family,ridge)
            if key not in fit_cache:fit_cache[key]=fit(edges,segments,fit_wells,family,ridge)
            model=fit_cache[key];scores=[]
            for s in segments:
                if s['well']!=validation:continue
                p=predict(s,model);v=shrink.cosine_loss(np.array(s['true_EN_m']),p)
                if v is not None:scores.append(v)
                nearzero+=int(np.linalg.norm(p)<.01)
            assert scores
            losses.append(float(np.mean(scores)))
        trials.append({'family':family,'ridge':ridge,'inner_cosine_loss':float(np.mean(losses)),
                       'inner_well_codes':sorted(ids[w] for w in training),'near_zero_predictions_penalized':nearzero})
    best=min(r['inner_cosine_loss'] for r in trials)
    # Tie: suppress strike, then stronger shrinkage, then earlier simpler family.
    tied=[r for r in trials if r['inner_cosine_loss']<=best+1e-12]
    chosen=min(tied,key=lambda r:(0 if r['ridge'] is None else 1,
                      -(r['ridge'] or 0),families.index(r['family'])))
    fitted=fit(edges,segments,training,chosen['family'],chosen['ridge'])
    return fitted,trials


def summarize(predictions,names):
    # Reuse the verified metric/aggregation functions, with local model metadata.
    original=shrink.NAMES
    try:shrink.NAMES=names;return shrink.summarize(predictions)
    finally:shrink.NAMES=original


def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(parents=True,exist_ok=True)
    protocol={'date':'2026-11-01','response':'same 4 wells,19 screened natural sections,5454.41918367347m',
        'formula':'dt/ds=(W/100kN)*[eta_n*cn*(n-cn*t)+eta_s*cs*(s-cs*t)],dr/ds=t;cn=n dot t;cs=s dot t',
        'strike':'s=(cos(phi),-sin(phi),0), phi=down-dip azimuth; END coordinates',
        'theory':'effective curvature candidate inspired by orthotropic geological axes, not the exact Gao force equation or measured anisotropy',
        'fit':'signed coefficients, no intercept; normal/strike fields scaled by training RMS without centering; squared curvature loss',
        'regularization':'only standardized strike coefficient penalized; ridge grid0,0.1,1,10; null ridge means eta_s fixed0',
        'outer':'same leave-one-physical-well-out; all its sections held together',
        'inner':'3 outer-training wells, fit2 validate1; equal-well mean endpoint cosine loss1-cos(delta theta)',
        'tie':'1e-12; prefer no strike, then stronger ridge, then earlier family',
        'near_zero':'same0.01m; true undefined direction excluded consistently, predicted undefined direction penalty2 for selection',
        'primary_stage':['length_ls unpenalized fixed comparison','length_ls with training-only ridge selection'],
        'conditional_followups_frozen_before_new_results':{
            'length_huber':'if directional goal not met, vector-Huber curvature fit, delta=1.345*training weighted median single-normal-LS residual norm, same ridge grid',
            'section_ls':'if goal not met, weight curvature equally by well then section, length-weighted within section; same ridge grid',
            'section_huber':'if goal not met, combine frozen section weighting and vector-Huber fit; same ridge grid'},
        'diagnostic_progress_criterion':'both equal-well angular MAE and cosine loss below retained single eta; report all distance/vector tradeoffs',
        'no_guaranteed_improvement':'all attempted families retained; no performance-based exclusions, relabelling or per-test coefficient choice',
        'heldout_inputs':'initial tangent, existing upper-interface normal/strike, WOB profile; no internal measured test poses or endpoint labels',
        'numerical_checks':'RK4 max1.25m; final0.15625m and normalized matrix-exponential trajectory with independent quadrature',
        'unchanged':['source data','Paper1','Word','previous results','same labels/sections'],'external_API_requests':0,
        'evidence_scope':'sequential exploration on repeatedly studied four wells; not new external-well validation'}
    dump('冻结实验协议.json',protocol);dump('执行状态.json',{'status':'running','stage':'two geological directions'})
    old=base.OUT;base.OUT=OUT
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            count=base.verify_sources();segments,edges,logs,ids=base.prepare_data()
    finally:base.OUT=old
    previous=base.read_table(eta.OUT/'逐段预测_脱敏.csv');refs={(r['interval_id'],r['model']):r for r in previous}
    manifest=base.load(OUT/'internal/输入与实现来源.json')
    for p in [Path(__file__),Path(eta.__file__),Path(shrink.__file__),eta.OUT/'逐段预测_脱敏.csv']:
        manifest.append({'path':base.strict.rel(p),'sha256':base.strict.sha(p),'role':'current_implementation_or_reference'})
    dump('internal/输入与实现来源.json',manifest)
    wells={s['well'] for s in segments};predictions=[];fits=[];trials=[];checks=[];ranges=[]
    names={'geometry':'Initial tangent','gao_curvature':'Calibrated Gao','single_eta':'Retained single eta'}
    for s in segments:
        code=s['interval_id'].replace(s['well'],ids[s['well']]);y=np.array(s['true_EN_m'])
        for original,model_name in [('geometry','geometry'),('gao_curvature','gao_curvature'),('eta_curvature','single_eta')]:
            r=refs[code,original];assert np.allclose(y,[float(r['true_E_m']),float(r['true_N_m'])],atol=1e-12,rtol=0)
            p=np.array([float(r['pred_E_m']),float(r['pred_N_m'])])
            predictions.append({**base.legacy.prediction_row(s,{'kind':model_name},p),'cosine_loss':shrink.cosine_loss(y,p)})
    def evaluate(kind,family,selected):
        names[kind]=kind
        for held in sorted(wells):
            training=wells-{held}
            if selected:
                model,search=select(edges,segments,training,ids,[family])
                trials.extend({'model':kind,'outer_test_well_code':ids[held],**r} for r in search)
            else:model=fit(edges,segments,training,family,0.)
            fitted={k:v for k,v in model.items() if k!='training_wells'}
            fitted.update(model=kind,test_well_code=ids[held],training_well_codes=sorted(ids[w] for w in training))
            fits.append(fitted);dump(f'internal/{kind}_{ids[held]}_测试前冻结系数.json',fitted)
            # The null-strike length-LS model must reproduce the original fit.
            if family=='length_ls':
                m0=fit(edges,segments,training,family,None);oldfit=eta.curvature_fit(edges,training)
                assert abs(m0['eta_n_per_m']-oldfit['eta_per_m'])<1e-12 and m0['eta_s_per_m']==0.
            for s in segments:
                if s['well']!=held:continue
                p,diag=predict(s,model,diagnostics=True);fine=predict(s,model,.15625);other=quadrature(s,model)
                step_change=float(np.linalg.norm(p-fine));analytic_change=float(np.linalg.norm(p-other))
                assert step_change<1e-5 and analytic_change<1e-5
                q=base.legacy.prediction_row(s,{'kind':kind},p)
                q.update(eta_n_per_m=model['eta_n_per_m'],eta_s_per_m=model['eta_s_per_m'],ridge=model['ridge'],
                         cosine_loss=shrink.cosine_loss(np.array(s['true_EN_m']),p))
                predictions.append(q);ranges.append({'well':held,'interval_id':s['interval_id'],'model':kind,**diag})
                checks.append({'well':held,'interval_id':s['interval_id'],'model':kind,
                               'fine_step_change_m':step_change,'independent_quadrature_change_m':analytic_change})
            print(f'{kind} held {ids[held]}: eta_n={model["eta_n_per_m"]:.7g}, eta_s={model["eta_s_per_m"]:.7g}, ridge={model["ridge"]}',flush=True)
        summary,perwell=summarize(predictions,names)
        table('模型比较指标.csv',summary);table('逐井指标_脱敏.csv',base.legacy.public(perwell,ids))
        table('逐段留出预测_脱敏.csv',base.legacy.public(predictions,ids));dump('各折系数_脱敏.json',fits)
        table('内层候选成绩_脱敏.csv',trials)
        result=next(r for r in summary if r['model']==kind and r['aggregation']=='equal_physical_well')
        print('RESULT',kind,result,flush=True)
        return result
    fixed=evaluate('two_direction_unpenalized','length_ls',False)
    result=evaluate('two_direction_nested','length_ls',True)
    baseline=next(r for r in summarize(predictions,names)[0] if r['model']=='single_eta' and r['aggregation']=='equal_physical_well')
    def progress(r):return r['azimuth_MAE_deg']<baseline['azimuth_MAE_deg'] and r['angular_cosine_loss']<baseline['angular_cosine_loss']
    attempted=[]
    if not progress(result):
        for family in ['length_huber','section_ls','section_huber']:
            result=evaluate(family+'_nested',family,True);attempted.append(family)
            if progress(result):break
    summary,perwell=summarize(predictions,names)
    independent_error=shrink.independent_metrics(predictions,summary)
    table('积分核查_脱敏.csv',base.legacy.public(checks,ids));table('预测轨迹范围_脱敏.csv',base.legacy.public(ranges,ids))
    # Independent invariance / test-label separation checks on new two-axis integrator.
    s=segments[0];m={'eta_n_per_m':.001,'eta_s_per_m':-.002};p=predict(s,m)
    flip=integrate(s['initial_tangent'],s['profiles'],[-v for v in s['normal']],-strike(s['down_dip_azimuth_deg']),.001,-.002)
    assert np.linalg.norm(p-flip)<1e-10
    mutated=copy.deepcopy(s);mutated['true_EN_m']=[999.,-999.];assert np.array_equal(p,predict(mutated,m))
    mutation_checks=[]
    for held in sorted(wells):
        training=wells-{held};ee=copy.deepcopy(edges);ss=copy.deepcopy(segments)
        for e in ee:
            if e['well']==held:e['ki']=999.;e['ka']=-999.
        for q in ss:
            if q['well']==held:q['true_EN_m']=[9999.,-9999.]
        original_model,original_search=select(edges,segments,training,ids,['length_ls'])
        changed_model,changed_search=select(ee,ss,training,ids,['length_ls'])
        assert original_model==changed_model and original_search==changed_search
        mutation_checks.append({'test_well_code':ids[held],'selected_model_unchanged':True,'inner_scores_unchanged':True})
    for path in OUT.glob('*脱敏.*'):assert not any(w in path.read_text(encoding='utf-8-sig') for w in wells),path
    dump('独立核查.json',{'status':'passed','raw_files_verified':count,'same_wells':4,'same_sections':19,
        'same_length_m':sum(s['length_m'] for s in segments),'same_curvature_observations':len(edges),
        'null_strike_reproduces_single_eta':True,'normal_and_strike_axis_sign_invariance':True,
        'test_label_mutation_prediction_unchanged':True,'outer_data_mutation_selection':mutation_checks,
        'independent_metric_max_error':independent_error,
        'max_fine_step_difference_m':max(r['fine_step_change_m'] for r in checks),
        'max_independent_quadrature_difference_m':max(r['independent_quadrature_change_m'] for r in checks),
        'angular_valid_counts':{r['model']:r['angle_valid_count'] for r in summary if r['aggregation']=='equal_physical_well'},
        'public_identity_scan':True})
    dump('执行状态.json',{'status':'completed','conditional_followups_executed':attempted,
        'last_nested_model':result['model'],'last_nested_angular_progress':progress(result),
        'selection_uses_training_wells_only':True,'word_modified':False,'old_results_modified':False})


if __name__=='__main__':main()
