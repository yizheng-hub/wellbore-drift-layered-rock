"""Single signed effective-response coefficient, same natural-section cohort.

Model: dt/ds = eta * (W/W0) * c * (n-c*t), dr/ds=t, c=n dot t.
This is a near-alignment approximation, not a measured anisotropy parameter.
"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/natural_effective_eta_20261101'
REFERENCE=ROOT/'output/knowledge_discovery/natural_endpoint_calibration_20261101'
sys.path.insert(0,str(REFERENCE/'_deps'))
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import expit
import paper2_natural_gao_comparison_20261101 as base

NAMES={
    'geometry':'Initial-tangent reference',
    'gao_curvature':'Gao: curvature calibration',
    'gao_endpoint':'Gao: endpoint calibration with nested h selection',
    'eta_curvature':'Single eta: curvature calibration',
    'eta_endpoint':'Single eta: endpoint calibration',
}


def dump(name,value):base.dump(OUT/name,value)


def integrate(initial_tangent,profiles,normal,eta,step=1.25,diagnostics=False):
    """Initial pose and independent profiles only; no observed endpoints."""
    tx,ty,tz=map(float,initial_tangent);nx,ny,nz=normal
    ex=ey=0.;c2=(nx*tx+ny*ty+nz*tz)**2
    c2min=c2max=c2;incl_max=math.degrees(math.acos(max(-1.,min(1.,tz))))
    def norm(x,y,z):
        q=math.sqrt(x*x+y*y+z*z);return x/q,y/q,z/q
    def rhs(x,y,z,gain):
        c=nx*x+ny*y+nz*z;f=gain*c
        return f*(nx-c*x),f*(ny-c*y),f*(nz-c*z)
    if eta==0.:
        length=sum(p['hi']-p['lo'] for p in profiles);ex,ey=tx*length,ty*length
    else:
        for p in profiles:
            length=p['hi']-p['lo'];count=max(1,math.ceil(length/step));ds=length/count
            gain=eta*p['wob']/100.
            for _ in range(count):
                a=rhs(tx,ty,tz,gain)
                v2=norm(tx+.5*ds*a[0],ty+.5*ds*a[1],tz+.5*ds*a[2]);b=rhs(*v2,gain)
                v3=norm(tx+.5*ds*b[0],ty+.5*ds*b[1],tz+.5*ds*b[2]);c=rhs(*v3,gain)
                v4=norm(tx+ds*c[0],ty+ds*c[1],tz+ds*c[2]);d=rhs(*v4,gain)
                ex+=ds*(tx+2*v2[0]+2*v3[0]+v4[0])/6
                ey+=ds*(ty+2*v2[1]+2*v3[1]+v4[1])/6
                tx,ty,tz=norm(tx+ds*(a[0]+2*b[0]+2*c[0]+d[0])/6,
                              ty+ds*(a[1]+2*b[1]+2*c[1]+d[1])/6,
                              tz+ds*(a[2]+2*b[2]+2*c[2]+d[2])/6)
                if diagnostics:
                    z2=(nx*tx+ny*ty+nz*tz)**2;c2min=min(c2min,z2);c2max=max(c2max,z2)
                    incl_max=max(incl_max,math.degrees(math.acos(max(-1.,min(1.,tz)))))
    pred=np.array([ex,ey])
    if diagnostics:return pred,{'predicted_c_squared_min':c2min,'predicted_c_squared_max':c2max,
                                'predicted_max_inclination_deg':incl_max,'final_tangent':[tx,ty,tz]}
    return pred


def predict(s,eta,step=1.25,diagnostics=False):
    return integrate(s['initial_tangent'],s['profiles'],s['normal'],eta,step,diagnostics)


def curvature_fit(edges,wells):
    rr=[e for e in edges if e['well'] in wells];lengths=Counter()
    for e in rr:lengths[e['well']]+=e['ds']
    numerator=denominator=0.
    for e in rr:
        weight=e['ds']/lengths[e['well']]/len(wells)
        t=np.asarray(e['t']);n=np.asarray(e['normal']);c=float(t@n)
        x=(e['wob']/100.)*c*(n-c*t)
        observed=e['ki']*np.asarray(e['ei'])+e['ka']*np.asarray(e['ea'])
        numerator+=weight*float(x@observed);denominator+=weight*float(x@x)
    eta=numerator/denominator if denominator>1e-24 else 0.
    return {'eta_per_m':eta,'training_wells':sorted(wells),'training_edges':len(rr),
            'fit_target':'equal-well length-weighted tangent-plane curvature squared error'}


def endpoint_loss(training,eta):
    losses={}
    for s in training:
        losses.setdefault(s['well'],[]).append(float(np.linalg.norm(predict(s,eta)-s['true_EN_m'])))
    return float(np.mean([np.mean(v) for v in losses.values()]))


def endpoint_fit(edges,segments,wells):
    training=[s for s in segments if s['well'] in wells]
    assert {s['well'] for s in training}==set(wells)
    start=curvature_fit(edges,wells);initial=start['eta_per_m'];scores={};refinements=[]
    def objective(eta):
        eta=float(eta)
        if eta not in scores:scores[eta]=endpoint_loss(training,eta)
        return scores[eta]
    initial_loss=objective(initial);upper=max(.1,4*abs(initial))
    for _ in range(4):
        positive=np.geomspace(1e-8,upper,41)
        grid=sorted({0.,initial,*map(float,positive),*map(float,-positive)})
        vals=[objective(x) for x in grid]
        for j in range(1,len(grid)-1):
            if vals[j]<=vals[j-1] and vals[j]<=vals[j+1] and max(vals[j-1:j+2])-min(vals[j-1:j+2])>=1e-12:
                r=minimize_scalar(objective,bounds=(grid[j-1],grid[j+1]),method='bounded',
                                  options={'xatol':1e-10,'maxiter':150})
                assert r.success,r.message
                objective(r.x);refinements.append({'bracket':[grid[j-1],grid[j+1]],'eta':float(r.x),'loss_m':float(r.fun)})
        minimum=min(scores.values());tied=[x for x,v in scores.items() if v<=minimum+1e-10]
        best=min(tied,key=lambda x:(abs(x),x))
        if abs(best)<.95*upper:break
        upper*=4
    else:raise RuntimeError('Signed response reaches numerical search bound; do not publish as unconstrained optimum.')
    model={**start,'eta_per_m':best,'curvature_initial_eta_per_m':initial,
           'curvature_initial_endpoint_loss_m':initial_loss,'endpoint_training_loss_m':objective(best),
           'fit_target':'equal-well mean endpoint Euclidean error','upper_search_abs_eta_per_m':upper,
           'search_boundary_active':False,'objective_evaluations':len(scores)}
    assert model['endpoint_training_loss_m']<=initial_loss+1e-9
    return model,{'training_wells':sorted(wells),'initial_eta_per_m':initial,'selected_eta_per_m':best,
                  'initial_loss_m':initial_loss,'selected_loss_m':objective(best),'boundary_active':False,
                  'refinements':refinements,'evaluations':[{'eta_per_m':e,'loss_m':v} for e,v in sorted(scores.items())]}


def closed_form_quadrature(s,eta):
    """Independent check: c² follows a logistic equation in cumulative load."""
    t0=np.asarray(s['initial_tangent']);n=np.asarray(s['normal']);c0=float(t0@n);y0=c0*c0
    length=sum(p['hi']-p['lo'] for p in s['profiles'])
    if eta==0. or y0<1e-20 or 1-y0<1e-20:return t0[:2]*length
    q=(t0-c0*n)/math.sqrt(1-y0);logit=math.log(y0/(1-y0));sign=1. if c0>=0 else -1.
    pos=np.zeros(2);accumulated=0.
    for p in s['profiles']:
        length=p['hi']-p['lo'];ratio=p['wob']/100.
        def comp(ds,axis):
            y=float(expit(logit+2*eta*(accumulated+ratio*ds)))
            return sign*math.sqrt(y)*n[axis]+math.sqrt(max(0.,1-y))*q[axis]
        for axis in range(2):pos[axis]+=quad(comp,0.,length,args=(axis,),epsabs=1e-10,epsrel=1e-10)[0]
        accumulated+=ratio*length
    return pos


def summarize(rows):
    summary=[];perwell=[]
    for kind,name in NAMES.items():
        rr=[r for r in rows if r['model']==kind]
        for w in sorted({r['well'] for r in rr}):
            perwell.append({'well':w,'model':kind,**base.legacy.metrics([r for r in rr if r['well']==w])})
        pw=[r for r in perwell if r['model']==kind]
        summary.append({'model':kind,'model_name':name,'aggregation':'pooled_sections',**base.legacy.metrics(rr)})
        summary.append({'model':kind,'model_name':name,'aggregation':'equal_physical_well','well_count':len(pw),
            'segment_count':len(rr),'distance_MAE_m':float(np.mean([r['distance_MAE_m'] for r in pw])),
            'distance_RMSE_m':float(np.sqrt(np.mean([r['distance_RMSE_m']**2 for r in pw]))),
            'azimuth_MAE_deg':float(np.mean([r['azimuth_MAE_deg'] for r in pw if r['angle_valid_count']])),
            'vector_MAE_m':float(np.mean([r['vector_MAE_m'] for r in pw])),
            'vector_RMSE_m':float(np.sqrt(np.mean([r['vector_RMSE_m']**2 for r in pw]))),
            'angle_valid_count':sum(r['angle_valid_count'] for r in pw)})
    return summary,perwell


def reference_predictions(segments,ids):
    previous=base.read_table(REFERENCE/'逐段留出预测_脱敏.csv');result=[]
    mapping={'geometry':'geometry','curvature':'gao_curvature','endpoint_nested_h':'gao_endpoint'}
    for r in previous:
        if r['model'] not in mapping:continue
        s=next(s for s in segments if ids[s['well']]==r['well_code']
               and abs(s['start_MD_m']-float(r['start_MD_m']))<1e-6 and abs(s['end_MD_m']-float(r['end_MD_m']))<1e-6)
        assert np.allclose(s['true_EN_m'],[float(r['true_E_m']),float(r['true_N_m'])],atol=1e-12,rtol=0)
        result.append(base.legacy.prediction_row(s,{'kind':mapping[r['model']]},np.array([float(r['pred_E_m']),float(r['pred_N_m'])])))
    assert len(result)==57
    return result


def main():
    sys.stdout.reconfigure(encoding='utf-8');started=time.time()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'internal').mkdir(exist_ok=True)
    protocol={'date':'2026-11-01','formula':'dt/ds=eta*(W/100 kN)*c*(n-c*t), dr/ds=t, c=n dot t',
        'coefficient':'one shared signed eta, unit m^-1; no measured rock anisotropy claim',
        'approximation':'c^2 close to 1; eta approximately a*h/(1-h); not an exact parameter substitution',
        'same_data':'20261031 primary attitude-matched 4 wells / 19 sections / 5454.41918367347 m',
        'same_inputs':'one initial tangent, section length, interface attitude proxy, daily WOB midpoint/100 kN',
        'no_new_engineering_variable':True,'external_API_requests':0,
        'outer_splits':'same four leave-one-physical-well-out folds; all sections of test well held together',
        'inner_splits':'same three training-well holdouts recorded as diagnostics; no h or other hyperparameter selection for eta',
        'main_fit':'equal-well mean endpoint Euclidean error on current training wells only',
        'curvature_control':'equal-well length-weighted signed least squares with exactly the same simplified vector field',
        'zero_response':'eta=0 explicitly included; sign unrestricted; do not impose nonzero geology',
        'optimizer':{'library':'scipy.optimize.minimize_scalar','version':scipy.__version__,
            'coarse_grid':'0, curvature eta, and both signs of 41 log-spaced magnitudes from 1e-8 to B',
            'initial_B_per_m':'max(0.1,4*abs(training curvature eta))','expansion':'multiply B by 4 if |eta| >= 0.95B; at most 3 expansions',
            'xatol_per_m':1e-10,'maxiter':150,'tie':'smallest absolute eta within 1e-10 m training loss'},
        'integrator':'same normalized 3D RK4, max 1.25 m; fine 0.15625 m and independent closed-form quadrature check',
        'metrics':'same equal-well and pooled distance MAE/RMSE, circular angular MAE, vector MAE/RMSE; angle radius cutoff 0.01 m',
        'references':'frozen preceding curvature and endpoint-calibrated exact Gao pipeline, same data verified by source hash and labels',
        'approximation_audit':'relative vector-field error versus exact Gao at observed states and mapped old-coefficient endpoint differences',
        'no_performance_based_exclusions':True,'word_modified':False,'old_results_modified':False,
        'status_of_evidence':'follow-up exploration on previously studied wells, not new external wells'}
    dump('冻结实验协议.json',protocol);dump('执行状态.json',{'status':'running'})
    oldout=base.OUT;base.OUT=OUT
    try:
        source_count=base.verify_sources();segments,edges,logs,ids=base.prepare_data()
    finally:base.OUT=oldout
    manifest=base.load(OUT/'internal/输入与实现来源.json')
    for p in [Path(__file__),REFERENCE/'逐段留出预测_脱敏.csv',REFERENCE/'逐折系数与选式_脱敏.json']:
        manifest.append({'path':base.strict.rel(p),'sha256':base.strict.sha(p),'role':'implementation_or_verified_reference'})
    dump('internal/输入与实现来源.json',manifest)
    predictions=reference_predictions(segments,ids);fits=[];traces=[];inner=[];cache={};predicted_ranges=[]
    wells=sorted({s['well'] for s in segments})
    def fit(mode,train):
        key=(mode,tuple(sorted(train)))
        if key not in cache:
            if mode=='curvature':cache[key]=curvature_fit(edges,train)
            else:cache[key],trace=endpoint_fit(edges,segments,train);traces.append(trace)
        return cache[key]
    print(f'Frozen data: {len(wells)} wells / {len(segments)} sections; {source_count} raw files verified.',flush=True)
    for held in wells:
        training=set(wells)-{held}; selected=[]
        for mode in ['curvature','endpoint']:
            for inner_held in sorted(training):
                m=fit(mode,training-{inner_held});ss=[s for s in segments if s['well']==inner_held]
                inner.append({'outer_held_out_well':held,'inner_held_out_well':inner_held,'mode':mode,
                              'training_wells':m['training_wells'],'eta_per_m':m['eta_per_m'],
                              'inner_validation_vector_MAE_m':endpoint_loss(ss,m['eta_per_m']),
                              'use':'diagnostic only; eta has no h or structural hyperparameter to select'})
            m={**fit(mode,training),'model':'eta_'+mode,'outer_held_out_well':held}
            assert held not in m['training_wells'];fits.append(m);selected.append(m)
        dump(f'internal/{ids[held]}_测试前冻结系数.json',selected)
        for m in selected:
            for s in segments:
                if s['well']!=held:continue
                pred,diag=predict(s,m['eta_per_m'],diagnostics=True)
                r=base.legacy.prediction_row(s,{'kind':m['model']},pred);r['eta_per_m']=m['eta_per_m'];predictions.append(r)
                predicted_ranges.append({'well':held,'interval_id':s['interval_id'],'model':m['model'],**diag})
        print(f'Completed {ids[held]}: '+', '.join(f"{m['model']} eta={m['eta_per_m']:.8g}" for m in selected),flush=True)
    summary,perwell=summarize(predictions)
    dump('internal/各折系数.json',fits);dump('internal/一维优化轨迹.json',traces);dump('internal/内层逐井诊断.json',inner)
    base.strict.table(OUT/'internal/逐段预测.csv',predictions)
    base.strict.table(OUT/'逐段预测_脱敏.csv',base.legacy.public(predictions,ids))
    base.strict.table(OUT/'模型比较指标.csv',summary);base.strict.table(OUT/'逐井指标_脱敏.csv',base.legacy.public(perwell,ids))
    publicfits=[{**{k:v for k,v in m.items() if k not in {'training_wells','outer_held_out_well'}},
                 'test_well_code':ids[m['outer_held_out_well']],'training_well_codes':[ids[w] for w in m['training_wells']]} for m in fits]
    dump('各折有效系数_脱敏.json',publicfits)
    base.strict.table(OUT/'预测轨迹适用范围_脱敏.csv',base.legacy.public(predicted_ranges,ids))
    # Approximation error is a local vector-field diagnostic, not a bound on endpoint error.
    c2=[float(np.asarray(e['normal'])@np.asarray(e['t']))**2 for e in edges]
    approx=[]
    for h in base.H_GRID:
        errors=[abs(h)*(1-v)/(1-h) for v in c2]
        approx.append({'h':h,'observed_c_squared_min':min(c2),'observed_c_squared_max':max(c2),
                       'max_relative_field_error_vs_exact':max(errors),
                       'mean_relative_field_error_vs_exact':float(np.mean(errors)),
                       'definition':'norm(approx-exact)/norm(exact) with eta=a*h/(1-h), nonzero exact response'})
    base.strict.table(OUT/'近似向量场误差.csv',approx)
    previous=base.load(REFERENCE/'逐折系数与选式_脱敏.json');mapped=[]
    for m in previous:
        if m['model']!='curvature':continue
        eta=m['gain_per_m']*m['h']/(1-m['h'])
        for s in segments:
            if ids[s['well']]!=m['test_well_code']:continue
            exact=base.predict(s,m);simple=predict(s,eta)
            mapped.append({'well':s['well'],'interval_id':s['interval_id'],'h':m['h'],
                           'a_per_m':m['gain_per_m'],'mapped_eta_per_m':eta,
                           'exact_vs_mapped_endpoint_difference_m':float(np.linalg.norm(exact-simple))})
    base.strict.table(OUT/'原系数映射后的端点差_脱敏.csv',base.legacy.public(mapped,ids))
    audit=verify(segments,edges,ids,predictions,fits,traces)
    audit['observed_c_squared_range']=[min(c2),max(c2)]
    audit['max_mapped_old_coefficients_endpoint_difference_m']=max(r['exact_vs_mapped_endpoint_difference_m'] for r in mapped)
    dump('独立核查.json',audit)
    # A full-cohort descriptive coefficient is separate from all held-out scores.
    full_c=curvature_fit(edges,set(wells));full_e,full_trace=endpoint_fit(edges,segments,set(wells))
    dump('internal/全组描述性定标轨迹.json',full_trace)
    dump('全组描述性系数_非验证成绩.json',
         [{**{k:v for k,v in m.items() if k!='training_wells'},'training_well_codes':[ids[w] for w in wells],
           'use':'descriptive all-data fit; held-out metrics above use fold-specific coefficients'} for m in [full_c,full_e]])
    dump('执行状态.json',{'status':'completed','wells':4,'sections':19,'length_m':sum(s['length_m'] for s in segments),
         'outer_folds':4,'OOF_predictions':len(predictions),'signed_endpoint_training_fits':len(traces),
         'no_h_search':True,'external_API_requests':0,'word_modified':False,'audit':audit['status'],
         'elapsed_seconds':time.time()-started})
    print(json.dumps([r for r in summary if r['aggregation']=='equal_physical_well'],ensure_ascii=False,indent=2),flush=True)
    print('AUDIT',json.dumps(audit,ensure_ascii=False),flush=True)


def verify(segments,edges,ids,predictions,fits,traces):
    step_error=quad_error=mutation_error=fit_error=training_error=0.
    for m in fits:
        held=m['outer_held_out_well'];train=set(m['training_wells'])
        for s in segments:
            if s['well']!=held:continue
            pred=predict(s,m['eta_per_m']);fine=predict(s,m['eta_per_m'],.15625)
            independent=closed_form_quadrature(s,m['eta_per_m'])
            step_error=max(step_error,float(np.linalg.norm(pred-fine)))
            quad_error=max(quad_error,float(np.linalg.norm(pred-independent)))
            changed=copy.deepcopy(s);changed['true_EN_m']=[1e9,-1e9]
            mutation_error=max(mutation_error,float(np.linalg.norm(predict(changed,m['eta_per_m'])-pred)))
        changed_s=copy.deepcopy(segments);changed_e=copy.deepcopy(edges)
        for s in changed_s:
            if s['well']==held:s['true_EN_m']=[1e8,-1e8]
        for e in changed_e:
            if e['well']==held:e.update(ki=999.,ka=-999.,wob=999.)
        if m['model']=='eta_endpoint':
            again,_=endpoint_fit(changed_e,changed_s,train)
            training_error=max(training_error,abs(endpoint_loss([s for s in segments if s['well'] in train],m['eta_per_m'])-m['endpoint_training_loss_m']))
        else:again=curvature_fit(changed_e,train)
        fit_error=max(fit_error,abs(again['eta_per_m']-m['eta_per_m']))
    assert step_error<.01 and quad_error<.01 and mutation_error==0 and fit_error<1e-12 and training_error<1e-10
    assert all(t['selected_loss_m']<=t['initial_loss_m']+1e-9 for t in traces)
    # Preserve tangent geometry, normal-sign invariance and rotation covariance.
    t=base.legacy.tangent(1.2,33.);n=base.legacy.tangent(7.,205.)
    profiles=[{'lo':0.,'hi':160.,'wob':80.}]
    invariance=0.
    theta=math.radians(57);rotation=np.array([[math.cos(theta),math.sin(theta),0],[-math.sin(theta),math.cos(theta),0],[0,0,1.]])
    for eta in [-.003,0.,.003]:
        p=integrate(t,profiles,n,eta)
        invariance=max(invariance,float(np.linalg.norm(integrate(t,profiles,-n,eta)-p)),
                       float(np.linalg.norm(integrate(rotation@t,profiles,rotation@n,eta)-rotation[:2,:2]@p)))
    assert invariance<1e-10
    # Independent equal-well metric calculation from vectors.
    exported,_=summarize(predictions);metric_error=0.
    for kind in NAMES:
        rr=[r for r in predictions if r['model']==kind];well_losses=[]
        for w in sorted({r['well'] for r in rr}):
            losses=[]
            for r in [v for v in rr if v['well']==w]:
                y=np.array([r['true_E_m'],r['true_N_m']]);p=np.array([r['pred_E_m'],r['pred_N_m']])
                dr=float(np.linalg.norm(p)-np.linalg.norm(y));dv=float(np.linalg.norm(p-y))
                da=math.degrees(abs(math.atan2(math.sin(math.atan2(p[0],p[1])-math.atan2(y[0],y[1])),
                                               math.cos(math.atan2(p[0],p[1])-math.atan2(y[0],y[1])))))
                losses.append([abs(dr),dr*dr,da,dv*dv])
            well_losses.append(np.mean(losses,axis=0))
        values=np.mean(well_losses,axis=0);values[[1,3]]=np.sqrt(values[[1,3]])
        r=next(v for v in exported if v['model']==kind and v['aggregation']=='equal_physical_well')
        metric_error=max(metric_error,*[abs(float(a)-r[k]) for a,k in zip(values,['distance_MAE_m','distance_RMSE_m','azimuth_MAE_deg','vector_RMSE_m'])])
    assert metric_error<1e-9
    assert all({r['interval_id'] for r in predictions if r['model']==kind}=={s['interval_id'] for s in segments} for kind in NAMES)
    return {'status':'passed','step_refinement_max_endpoint_change_m':step_error,
            'independent_logistic_quadrature_max_endpoint_change_m':quad_error,
            'endpoint_mutation_prediction_change_m':mutation_error,'outer_data_mutation_fitted_eta_change':fit_error,
            'endpoint_training_loss_recompute_error_m':training_error,
            'normal_sign_and_rotation_max_error_m':invariance,'independent_metric_recompute_max_error':metric_error,
            'same_19_sections_for_every_model':True,'training_end_loss_no_worse_than_curvature_start':True,
            'no_active_optimization_boundary':all(not t['boundary_active'] for t in traces)}


if __name__=='__main__':main()
