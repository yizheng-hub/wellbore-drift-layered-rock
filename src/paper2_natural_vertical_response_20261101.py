"""One nonnegative effective vertical-restoring term, no new measured inputs.

The vertical term is a phenomenological candidate, not a measured BHA force.
It is not multiplied by WOB: the existing geological load normalization is
unchanged, while the independent vertical reference supplies a different field.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import paper2_natural_two_direction_20261101 as two

base=two.base;eta=two.eta;shrink=two.shrink;ROOT=two.ROOT
OUT=ROOT/'output/knowledge_discovery/natural_vertical_response_20261101'


def dump(name,obj):base.dump(OUT/name,obj)
def table(name,rows):base.strict.table(OUT/name,rows)


def fit(edges,segments,wells,dual,ridge):
    oldX,y,w=two.design(edges,segments,wells,'length');rr=[e for e in edges if e['well'] in wells]
    vertical=[]
    for e in rr:
        t=np.array(e['t']);d=np.array([0.,0.,1.]);c=t[2];vertical.append(c*(d-c*t))
    pieces=[oldX[:,:,0]]
    if dual:pieces.append(oldX[:,:,1])
    pieces.append(np.array(vertical));X=np.stack(pieces,axis=2)
    scale=np.sqrt(np.einsum('i,ijk,ijk->k',w,X,X));Z=X/scale
    if ridge is None:Z=Z[:,:,:1]
    G=np.einsum('i,ijk,ijl->kl',w,Z,Z);penalty=np.zeros_like(G)
    if ridge is not None:
        for j in range(1,Z.shape[2]):penalty[j,j]=ridge
    rhs=np.einsum('i,ijk,ij->k',w,Z,y);alpha=np.linalg.solve(G+penalty,rhs)
    active=False
    if ridge is not None and alpha[-1]<0.:
        # Exact active-set solution for the one nonnegative vertical coefficient.
        alpha[:-1]=np.linalg.solve((G+penalty)[:-1,:-1],rhs[:-1]);alpha[-1]=0.;active=True
    coef=np.zeros(X.shape[2]);coef[:len(alpha)]=alpha/scale[:len(alpha)]
    if ridge is None:coef=np.r_[float(alpha[0]/scale[0]),np.zeros(X.shape[2]-1)]
    return {'eta_n_per_m':float(coef[0]),'eta_s_per_m':float(coef[1]) if dual else 0.,
            'eta_v_per_m':float(coef[-1]),'vertical_nonnegative_bound_active':active,
            'dual_geology':dual,'ridge':ridge,'training_wells':sorted(wells),'training_edges':len(w),
            'design_RMS':scale.tolist(),'normalized_Gram_condition':float(np.linalg.cond(G)),
            'vertical_WOB_normalization':'none; independent effective reference term'}


def integrate(t0,profiles,n,axis,model,step=1.25,diagnostics=False):
    en,es,ev=(model[k] for k in ['eta_n_per_m','eta_s_per_m','eta_v_per_m'])
    if ev==0.:return two.integrate(t0,profiles,n,axis,en,es,step,diagnostics)
    tx,ty,tz=map(float,t0);nx,ny,nz=map(float,n);sx,sy,sz=map(float,axis)
    E=N=0.;max_i=math.degrees(math.acos(np.clip(tz,-1,1)))
    def unit(x,y,z):
        q=math.sqrt(x*x+y*y+z*z);return x/q,y/q,z/q
    def rhs(x,y,z,w):
        cn=nx*x+ny*y+nz*z;cs=sx*x+sy*y+sz*z;gn=en*w*cn;gs=es*w*cs;gv=ev*z
        return gn*(nx-cn*x)+gs*(sx-cs*x)-gv*z*x,gn*(ny-cn*y)+gs*(sy-cs*y)-gv*z*y,gn*(nz-cn*z)+gs*(sz-cs*z)+gv*(1-z*z)
    for p in profiles:
        L=p['hi']-p['lo'];count=max(1,math.ceil(L/step));ds=L/count;w=p['wob']/100.
        for _ in range(count):
            a=rhs(tx,ty,tz,w)
            v2=unit(tx+.5*ds*a[0],ty+.5*ds*a[1],tz+.5*ds*a[2]);b=rhs(*v2,w)
            v3=unit(tx+.5*ds*b[0],ty+.5*ds*b[1],tz+.5*ds*b[2]);c=rhs(*v3,w)
            v4=unit(tx+ds*c[0],ty+ds*c[1],tz+ds*c[2]);d=rhs(*v4,w)
            E+=ds*(tx+2*v2[0]+2*v3[0]+v4[0])/6;N+=ds*(ty+2*v2[1]+2*v3[1]+v4[1])/6
            tx,ty,tz=unit(tx+ds*(a[0]+2*b[0]+2*c[0]+d[0])/6,
                          ty+ds*(a[1]+2*b[1]+2*c[1]+d[1])/6,
                          tz+ds*(a[2]+2*b[2]+2*c[2]+d[2])/6)
            if diagnostics:max_i=max(max_i,math.degrees(math.acos(np.clip(tz,-1,1))))
    p=np.array([E,N])
    if diagnostics:return p,{'predicted_max_inclination_deg':max_i,'final_tangent':[tx,ty,tz]}
    return p


def predict(s,m,step=1.25,diagnostics=False):
    return integrate(s['initial_tangent'],s['profiles'],s['normal'],two.strike(s['down_dip_azimuth_deg']),m,step,diagnostics)


def quadrature(s,m):
    from scipy.integrate import quad
    n=np.array(s['normal']);axis=two.strike(s['down_dip_azimuth_deg']);d=np.array([0.,0.,1.]);t=np.array(s['initial_tangent']);pos=np.zeros(2)
    for p in s['profiles']:
        B=p['wob']/100*(m['eta_n_per_m']*np.outer(n,n)+m['eta_s_per_m']*np.outer(axis,axis))+m['eta_v_per_m']*np.outer(d,d)
        eigen,frame=np.linalg.eigh(B);coeff=frame.T@t;length=p['hi']-p['lo']
        def state(ds):
            e=eigen*ds;e-=max(e);a=coeff*np.exp(e);return frame@a/np.linalg.norm(a)
        for j in range(2):pos[j]+=quad(lambda ds:state(ds)[j],0.,length,epsabs=1e-9,epsrel=1e-9)[0]
        t=state(length)
    return pos


def select(edges,segments,wells,ids,dual,objective):
    trials=[]
    for ridge in two.RIDGES:
        losses=[]
        for held in sorted(wells):
            train=wells-{held};m=fit(edges,segments,train,dual,ridge)
            training_sections=[s for s in segments if s['well'] in train]
            counts={w:sum(s['well']==w for s in training_sections) for w in train}
            scale=two.weighted_median([np.linalg.norm(s['true_EN_m']) for s in training_sections],
                [1/len(train)/counts[s['well']] for s in training_sections])
            scale=max(.01,scale);scores=[]
            for s in segments:
                if s['well']!=held:continue
                p=predict(s,m);y=np.array(s['true_EN_m']);score=shrink.cosine_loss(y,p)
                if score is None:continue
                if objective=='joint':score+=float(np.linalg.norm(p-y))/scale
                scores.append(score)
            assert scores;losses.append(float(np.mean(scores)))
        trials.append({'ridge':ridge,'objective':objective,'inner_loss':float(np.mean(losses))})
    minimum=min(r['inner_loss'] for r in trials)
    chosen=min([r for r in trials if r['inner_loss']<=minimum+1e-12],key=lambda r:(r['ridge'] is not None,-(r['ridge'] or 0.)))
    return fit(edges,segments,wells,dual,chosen['ridge']),trials


def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(parents=True,exist_ok=True)
    protocol={'date':'2026-11-01','reason':'previous normal/strike fits improved position but not direction; test distinct vertical reference',
        'formula':'dt/ds=(W/100kN)[eta_n*cn*(n-cn*t)+eta_s*cs*(s-cs*t)]+eta_v*cd*(d-cd*t),dr/ds=t;d=(0,0,1)',
        'meaning':'effective vertical restoring candidate; not measured pendulum force or complete BHA mechanics',
        'vertical_constraint':'eta_v>=0; eta_n and eta_s signed; no more than3 fitted physical coefficients',
        'frozen_families':['normal_vertical','normal_strike_vertical'],
        'frozen_controls':'unpenalized fixed fit for each family',
        'frozen_selection_objectives':['endpoint cosine loss','cosine loss plus endpoint vector error / training equal-well weighted median true displacement'],
        'joint_weights':'fixed1 and1; training scale recomputed on each two-well fitting subset',
        'ridge':'only added standardized coefficients penalized;0,0.1,1,10; null fixes both added fields0',
        'fit':'equal-well within-well length-weighted curvature LS; no endpoint coefficient refit',
        'data':'same4wells/19sections/5454.41918367347m, same labels/inputs and outer/inner wells',
        'progress_rule':'both angularMAE and cosine loss lower than retained single eta and vectorRMSE no greater; no hiding tradeoffs',
        'stop':'after each frozen family completed, stop if any fixed or nested comparison meets progress rule; report all attempted outcomes',
        'near_zero':'same0.01m; predicted undefined direction penalized2 in selection',
        'numerics':'RK4 max1.25m, fine0.15625m; independent normalized matrix exponential with quadrature on each WOB interval',
        'external_API_requests':0,'word_modified':False,'old_results_modified':False,
        'evidence_scope':'further adaptive exploration on same four wells, not new external validation'}
    dump('冻结实验协议.json',protocol)
    old=base.OUT;base.OUT=OUT
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning);count=base.verify_sources();segments,edges,logs,ids=base.prepare_data()
    finally:base.OUT=old
    names={'geometry':'Initial tangent','gao_curvature':'Calibrated Gao','single_eta':'Original single eta'}
    refs={(r['interval_id'],r['model']):r for r in base.read_table(eta.OUT/'逐段预测_脱敏.csv')}
    preds=[];fits=[];scores=[];checks=[];ranges=[];executed=[]
    for s in segments:
        code=s['interval_id'].replace(s['well'],ids[s['well']]);y=np.array(s['true_EN_m'])
        for oldkind,newkind in [('geometry','geometry'),('gao_curvature','gao_curvature'),('eta_curvature','single_eta')]:
            r=refs[code,oldkind];p=np.array([float(r['pred_E_m']),float(r['pred_N_m'])]);assert np.allclose(y,[float(r['true_E_m']),float(r['true_N_m'])],rtol=0,atol=1e-12)
            preds.append({**base.legacy.prediction_row(s,{'kind':newkind},p),'cosine_loss':shrink.cosine_loss(y,p)})
    wells={s['well'] for s in segments};baseline=next(r for r in two.summarize(preds,names)[0] if r['model']=='single_eta' and r['aggregation']=='equal_physical_well')
    def progress(r):return r['azimuth_MAE_deg']<baseline['azimuth_MAE_deg'] and r['angular_cosine_loss']<baseline['angular_cosine_loss'] and r['vector_RMSE_m']<=baseline['vector_RMSE_m']
    for dual in [False,True]:
        family='normal_strike_vertical' if dual else 'normal_vertical';passed=[]
        for selection in ['fixed','cosine','joint']:
            kind=family+'_'+selection;names[kind]=kind;executed.append(kind)
            for held in sorted(wells):
                train=wells-{held}
                if selection=='fixed':m=fit(edges,segments,train,dual,0.);trials=[]
                else:m,trials=select(edges,segments,train,ids,dual,selection)
                public={k:v for k,v in m.items() if k!='training_wells'};public.update(model=kind,test_well_code=ids[held],training_well_codes=sorted(ids[w] for w in train));fits.append(public)
                dump(f'internal/{kind}_{ids[held]}_测试前冻结系数.json',public);scores.extend({'model':kind,'test_well_code':ids[held],**r} for r in trials)
                for s in segments:
                    if s['well']!=held:continue
                    p,diag=predict(s,m,diagnostics=True);fine=predict(s,m,.15625);other=quadrature(s,m)
                    a=float(np.linalg.norm(p-fine));b=float(np.linalg.norm(p-other));assert max(a,b)<1e-5
                    preds.append({**base.legacy.prediction_row(s,{'kind':kind},p),'cosine_loss':shrink.cosine_loss(np.array(s['true_EN_m']),p),
                        'eta_n_per_m':m['eta_n_per_m'],'eta_s_per_m':m['eta_s_per_m'],'eta_v_per_m':m['eta_v_per_m']})
                    checks.append({'well':held,'interval_id':s['interval_id'],'model':kind,'fine_step_difference_m':a,'independent_quadrature_difference_m':b})
                    ranges.append({'well':held,'interval_id':s['interval_id'],'model':kind,**diag})
                print(kind,ids[held],{k:m[k] for k in ['ridge','eta_n_per_m','eta_s_per_m','eta_v_per_m']},flush=True)
            summary,pw=two.summarize(preds,names)
            table('模型比较指标.csv',summary);table('逐井指标_脱敏.csv',base.legacy.public(pw,ids));table('逐段留出预测_脱敏.csv',base.legacy.public(preds,ids));dump('各折系数_脱敏.json',fits);table('内层候选成绩_脱敏.csv',scores)
            result=next(r for r in summary if r['model']==kind and r['aggregation']=='equal_physical_well');print('RESULT',result,flush=True)
            if progress(result):passed.append(kind)
        if passed:break
    metric_error=shrink.independent_metrics(preds,summary)
    table('积分核查_脱敏.csv',base.legacy.public(checks,ids));table('预测轨迹范围_脱敏.csv',base.legacy.public(ranges,ids))
    mutation=[]
    for held in sorted(wells):
        train=wells-{held};ss=copy.deepcopy(segments);ee=copy.deepcopy(edges)
        for s in ss:
            if s['well']==held:s['true_EN_m']=[9999.,-9999.]
        for e in ee:
            if e['well']==held:e['ki']=999.;e['ka']=-999.
        for objective in ['cosine','joint']:
            m,a=select(edges,segments,train,ids,dual,objective);changed,b=select(ee,ss,train,ids,dual,objective)
            assert m==changed and a==b
        mutation.append({'test_well_code':ids[held],'selected_models_and_inner_losses_unchanged':True})
    for path in OUT.glob('*脱敏.*'):assert not any(w in path.read_text(encoding='utf-8-sig') for w in wells),path
    dump('独立核查.json',{'status':'passed','raw_files_verified':count,'same_wells':4,'same_sections':19,
        'independent_metric_max_error':metric_error,'outer_data_mutation':mutation,
        'max_fine_step_difference_m':max(r['fine_step_difference_m'] for r in checks),
        'max_independent_quadrature_difference_m':max(r['independent_quadrature_difference_m'] for r in checks),
        'all_vertical_coefficients_nonnegative':all(m['eta_v_per_m']>=0 for m in fits),
        'angular_valid_counts':{r['model']:r['angle_valid_count'] for r in summary if r['aggregation']=='equal_physical_well'}})
    dump('执行状态.json',{'status':'completed','executed_models':executed,'models_meeting_progress_rule':passed,
                          'word_modified':False,'old_results_modified':False})


if __name__=='__main__':main()
