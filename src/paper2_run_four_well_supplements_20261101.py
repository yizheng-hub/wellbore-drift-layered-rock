"""Frozen four-well supplementary experiments. No changes to the main study.

Complete responses retain operations; natural-section tests use each actual
section length. New fits and selections use natural training wells only.
"""
from __future__ import annotations

from collections import Counter,defaultdict
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/four_well_supplementary_experiments_20261101'
SRC=ROOT/'output/knowledge_discovery/four_well_three_interval_restore_20261101'
ASSETS=ROOT/'output/knowledge_discovery/four_well_three_interval_figures_20261101'
sys.path.insert(0,str(ASSETS/'_deps'))
import numpy as np
from scipy.stats import spearmanr
import paper2_four_well_supplementary_diagnosis_20261101 as diag

experiment=diag.experiment;ref=diag.ref;base=diag.base
WELLS=experiment.WELLS
SEG=diag.SEG


def dump(name,x):base.dump(OUT/name,x)
def table(name,x):base.strict.table(OUT/name,x)
def read(path):return base.read_table(path)
def load(path):return diag.load(path)


def freeze():
    dump('冻结补充实验协议.json',{
        'cohort':'same4physical wells,19natural calibration sections5454.41918367347m',
        'main_task':'complete actual net displacement in WH-T,WH-S,T-S,available wells4/3/3',
        'supplementary_task':'19natural sections at their original lengths, not30m windows',
        'training_size':{'sizes':[2,3],'models':['gao_natural','normal_strike_natural'],
            'fixed_structure_reason':'normal-strike structure frozen for conditional sample-size diagnosis',
            'combinations':'all combinations of outer3training wells; never includes held-out physical well',
            'Gao_h':'reselect within each training subset using leave-training-well-out natural endpoint errors',
            'aggregation':'average errors/MSE over training combinations within held-out well, then equal held-out wells',
            'WOB_imputation':'recompute from the current training subset, never reuse omitted-well statistics'},
        'input_sensitivity':{'dip_offsets_deg':[-1.,-.5,0.,.5,1.],
            'down_dip_azimuth_offsets_deg':[-10.,-5.,0.,5.,10.],
            'observed_WOB_relative_offsets':[-.2,-.1,0.,.1,.2],
            'models':['gao_natural','training_selected'],'parameters':'frozen outer-fold values, no refit or selection',
            'geology':'perturb known intervals only; dip clipped to[0,90], azimuth wrapped to[0,360); update normal AND strike',
            'WOB':'perturb observed daily WOB only; imputed training medians remain unchanged',
            'interpretation':'prespecified stress scenarios, not instrument precision or confidence intervals'},
        'response_surface':{'model':'frozen full-four-well normal-strike regional display formula',
            'inclination_and_WOB':'equal-well length-weighted medians of natural training curvature observations',
            'geometry':'relative azimuth[-180,180],dip between observed min/max; original observations overlaid',
            'curvature':'inclination component and sin(I)*azimuth-rate component, in m^-1',
            'status':'conditional mathematical response, not new empirical validation'},
        'layer_statistics':'drift per km and initial-tangent residual per km; pooled/perwell Spearman descriptive, no p values',
        'uncertainty_units':'physical wells, not overlapping intervals or training combinations',
        'candidate_provenance':'current predefined Gao-inspired candidates; no old Gemini pool reused',
        'no_score_based_exclusion':True,'no_external_API':True,'manuscripts_and_paper1_read_only':True})


def model_for(code,kind,fits,chosen):
    if kind=='training_selected':return copy.deepcopy(next(r['coefficients'] for r in chosen if r['test_well_code']==code))
    return copy.deepcopy(next(r for r in fits if r['test_well_code']==code and r['kind']==kind))


def response_rows(code,snap,labels,kind,extra=None):
    rows=[]
    for lab in labels:
        seg=lab['segment']
        if seg=='0_to_T':p=np.array(snap['T']['EN_m'])
        elif seg=='0_to_S':p=np.array(snap['S']['EN_m'])
        else:p=np.array(snap['S']['EN_m'])-np.array(snap['T']['EN_m'])
        y=np.array([float(lab['true_E_m']),float(lab['true_N_m'])])
        rows.append({'well_code':code,'model':kind,'segment':seg,'true_E_m':float(y[0]),'true_N_m':float(y[1]),
            'pred_E_m':float(p[0]),'pred_N_m':float(p[1]),**diag.errors(y,p),
            'cosine_loss':ref.shrink.cosine_loss(y,p),**(extra or {})})
    return rows


def metrics(rows):
    return ref.metrics([{**r,'well':r['well_code']} for r in rows])


def training_size(edges,sections,ids,inputs,labels):
    fits=[];preds=[];cache={};trials=[];numeric=[]
    def fit(kind,training):
        key=kind,tuple(sorted(training))
        if key in cache:return copy.deepcopy(cache[key])
        if kind=='normal_strike_natural':m=experiment.fit(kind,edges,sections,training)
        else:
            local=[]
            for c in [r for r in base.candidates() if r['shape']=='identity']:
                errors=[]
                for inner in sorted(training):
                    mm=base.fit(edges,training-{inner},c)
                    ss=[s for s in sections if s['well']==inner]
                    errors.append(float(np.mean([np.linalg.norm(base.predict(s,mm)-s['true_EN_m']) for s in ss])))
                local.append({**c,'loss':float(np.mean(errors))})
            minimum=min(r['loss'] for r in local)
            best=min([r for r in local if r['loss']<=minimum+1e-9],key=lambda r:(abs(r['h']),r['h'],r['candidate_id']))
            m={'kind':kind,**base.fit(edges,training,best)}
            trials.append({'training_well_codes':sorted(ids[w] for w in training),'candidates':local,'chosen_h':best['h']})
        cache[key]=copy.deepcopy(m)
        return m
    for held in sorted(WELLS):
        code=ids[held];others=sorted(WELLS-{held});labs=[r for r in labels if r['well_code']==code]
        for ntrain in [2,3]:
            for combo in itertools.combinations(others,ntrain):
                train=set(combo);assert held not in train
                ee=[e for e in edges if e['well'] in train];L=Counter()
                for e in ee:L[e['well']]+=e['ds']
                fill=ref.two.weighted_median([e['wob'] for e in ee],[e['ds']/L[e['well']]/ntrain for e in ee])
                pp=copy.deepcopy(inputs[code]['profiles'])
                for p in pp:
                    if p['wob_imputed']:p['wob']=fill
                case='-'.join(ids[w] for w in combo)
                for kind in ['gao_natural','normal_strike_natural']:
                    m=fit(kind,train);snap=ref.path_predict(pp,inputs[code]['targets_MD'],m)
                    fits.append({'test_well_code':code,'training_wells':ntrain,'case_id':case,'model':kind,
                        'training_well_codes':[ids[w] for w in combo],'WOB_fill_kN':fill,
                        'coefficients':{k:v for k,v in m.items() if k not in ['training_wells','loss']}})
                    preds.extend(response_rows(code,snap,labs,kind,{'training_wells':ntrain,'case_id':case}))
                print(f'Training size {code}: {ntrain} wells, {case}',flush=True)
        # Fine-step check on the smallest training pair with the largest response coefficient.
        candidates=[r for r in fits if r['test_well_code']==code and r['training_wells']==2]
        worst=max(candidates,key=lambda r:max(abs(float(r['coefficients'].get(k,0.))) for k in ['eta_n_per_m','eta_s_per_m','gain_per_m']))
        m=worst['coefficients'];pp=copy.deepcopy(inputs[code]['profiles'])
        for p in pp:
            if p['wob_imputed']:p['wob']=worst['WOB_fill_kN']
        a=ref.path_predict(pp,inputs[code]['targets_MD'],m);b=ref.path_predict(pp,inputs[code]['targets_MD'],m,.3125)
        delta=max(float(np.linalg.norm(np.array(a[k]['EN_m'])-b[k]['EN_m'])) for k in a);assert delta<1e-4
        numeric.append({'test_well_code':code,'model':worst['model'],'max_fine_step_difference_m':delta})
    pw=[];summary=[]
    for kind in ['gao_natural','normal_strike_natural']:
        for size in [2,3]:
            for seg in SEG:
                rr=[r for r in preds if r['model']==kind and r['training_wells']==size and r['segment']==seg]
                for code in sorted({r['well_code'] for r in rr}):
                    mm=metrics([r for r in rr if r['well_code']==code])
                    pw.append({'well_code':code,'model':kind,'training_wells':size,'segment':seg,**mm})
                qq=[r for r in pw if r['model']==kind and r['training_wells']==size and r['segment']==seg]
                summary.append({'model':kind,'training_wells':size,'segment':seg,'test_wells':len(qq),
                    'distance_MAE_m':float(np.mean([r['distance_MAE_m'] for r in qq])),
                    'distance_RMSE_m':float(np.sqrt(np.mean([r['distance_RMSE_m']**2 for r in qq]))),
                    'vector_RMSE_m':float(np.sqrt(np.mean([r['vector_RMSE_m']**2 for r in qq]))),
                    'angular_cosine_loss':float(np.mean([r['angular_cosine_loss'] for r in qq]))})
    # Subset identities remain excluded for all fit and h-selection calls.
    table('训练规模逐井逐组合预测_脱敏.csv',preds);table('训练规模逐测试井汇总_脱敏.csv',pw)
    table('训练规模等井权指标.csv',summary);dump('训练规模系数与选择_脱敏.json',fits)
    dump('训练规模高德利内部选参_脱敏.json',trials);dump('训练规模积分核查.json',numeric)
    return summary


def perturb(profiles,field,delta):
    pp=copy.deepcopy(profiles);clipped=known=0.
    for p in pp:
        L=p['hi']-p['lo']
        if field in ['dip','azimuth'] and p['normal'] is not None:
            known+=L;dip=math.degrees(math.acos(np.clip(p['normal'][2],-1,1)));phi=float(p['phi'])
            if field=='dip':
                new=max(0.,min(90.,dip+delta));clipped+=L*int(new!=dip+delta);dip=new
            else:phi=(phi+delta)%360
            d,a=map(math.radians,[dip,phi])
            p['normal']=[-math.sin(d)*math.sin(a),-math.sin(d)*math.cos(a),math.cos(d)]
            p['phi']=phi
            assert abs(np.linalg.norm(p['normal'])-1)<1e-12
        elif field=='WOB' and not p['wob_imputed']:p['wob']*=1+delta
    return pp,clipped/known if known else 0.


def input_sensitivity(ids,inputs,labels,fits,chosen):
    unique_labels={(r['well_code'],r['segment']):r for r in labels}
    scenarios=[('base','base',0.)]
    for field,ds in [('dip',[-1.,-.5,.5,1.]),('azimuth',[-10.,-5.,5.,10.]),('WOB',[-.2,-.1,.1,.2])]:
        scenarios.extend((f'{field}_{d:+g}',field,d) for d in ds)
    preds=[];meta=[];zero_checks=[]
    for held in sorted(WELLS):
        code=ids[held];labs=[r for r in unique_labels.values() if r['well_code']==code]
        for key,field,delta in scenarios:
            pp,clip=perturb(inputs[code]['profiles'],field,delta)
            meta.append({'well_code':code,'scenario':key,'field':field,'delta':delta,'known_geology_clipped_fraction':clip})
            for kind in ['gao_natural','training_selected']:
                m=model_for(code,kind,fits,chosen);snap=ref.path_predict(pp,inputs[code]['targets_MD'],m)
                pred=response_rows(code,snap,labs,kind,{'scenario':key,'field':field,'delta':delta})
                preds.extend(pred)
                if key=='base':
                    for r in pred:
                        q=next(q for q in labels if q['well_code']==code and q['segment']==r['segment'] and q['model']==kind)
                        diff=math.hypot(float(q['pred_E_m'])-r['pred_E_m'],float(q['pred_N_m'])-r['pred_N_m'])
                        assert diff<1e-8;zero_checks.append(diff)
        print(f'Input sensitivity {code}:13 scenarios x2 models completed.',flush=True)
    summary=[]
    for key,field,delta in scenarios:
        for kind in ['gao_natural','training_selected']:
            for seg in SEG:
                rr=[r for r in preds if r['scenario']==key and r['model']==kind and r['segment']==seg]
                summary.append({'scenario':key,'field':field,'delta':delta,'model':kind,'segment':seg,**metrics(rr)})
    table('输入敏感性逐井预测_脱敏.csv',preds);table('输入敏感性汇总.csv',summary)
    table('输入敏感性情景与裁切_脱敏.csv',meta)
    dump('输入敏感性零扰动复现.json',{'status':'passed','cases':len(zero_checks),'max_EN_difference_m':max(zero_checks)})
    return summary


def correlations(points):
    results=[]
    for metric in ['drift_m_per_km','geometric_residual_m_per_km']:
        groups=[('all4',points)]
        groups.extend((c,[r for r in points if r['well_code']==c]) for c in sorted({r['well_code'] for r in points}))
        groups.extend(('exclude_'+c,[r for r in points if r['well_code']!=c]) for c in sorted({r['well_code'] for r in points}))
        for label,rr in groups:
            valid=len(rr)>=3 and len({r['dip_deg'] for r in rr})>1 and len({r[metric] for r in rr})>1
            rho=float(spearmanr([r['dip_deg'] for r in rr],[r[metric] for r in rr]).statistic) if valid else None
            results.append({'scope':label,'metric':metric,'sections':len(rr),'wells':len({r['well_code'] for r in rr}),
                'Spearman_rho':rho,'inference':'descriptive; no p value, related sections retained as clusters'})
    table('倾角关系描述相关与删井敏感性_脱敏.csv',results)
    return results


def response_surface(edges,ids):
    final=load(ASSETS/'formula/Final_regional_formula.json')['coefficients'];ncoef=final['eta_n_per_m'];scoef=final['eta_s_per_m']
    L=Counter()
    for e in edges:L[e['well']]+=e['ds']
    weights=[e['ds']/L[e['well']]/4 for e in edges]
    I=[math.degrees(math.acos(np.clip(e['t'][2],-1,1))) for e in edges]
    W=[e['wob'] for e in edges]
    inc=ref.two.weighted_median(I,weights);wob=ref.two.weighted_median(W,weights)
    obs=[]
    for e,i in zip(edges,I):
        n=np.array(e['normal']);dip=math.degrees(math.acos(np.clip(n[2],-1,1)))
        phi=math.degrees(math.atan2(-n[0],-n[1]))%360
        A=math.degrees(math.atan2(e['t'][0],e['t'][1]))%360
        obs.append({'well_code':ids[e['well']],'dip_deg':dip,'relative_azimuth_deg':(A-phi+180)%360-180,
            'inclination_deg':i,'WOB_kN':e['wob'],'ds_m':e['ds']})
    dd=np.linspace(min(r['dip_deg'] for r in obs),max(r['dip_deg'] for r in obs),71)
    aa=np.linspace(-180,180,145);grid=[]
    ir=math.radians(inc)
    for d in dd:
        dr=math.radians(float(d));n=np.array([0.,-math.sin(dr),math.cos(dr)]);s=np.array([1.,0.,0.])
        for a in aa:
            ar=math.radians(float(a));t=np.array([math.sin(ir)*math.sin(ar),math.sin(ir)*math.cos(ar),math.cos(ir)])
            cn=float(n@t);cs=float(s@t);k=wob/100*(ncoef*cn*(n-cn*t)+scoef*cs*(s-cs*t))
            ei=np.array([math.cos(ir)*math.sin(ar),math.cos(ir)*math.cos(ar),-math.sin(ir)])
            ea=np.array([math.cos(ar),-math.sin(ar),0.])
            grid.append({'dip_deg':float(d),'relative_azimuth_deg':float(a),'inclination_curvature_per_m':float(k@ei),
                'turning_curvature_per_m':float(k@ea)})
    table('物理响应面网格.csv',grid);table('响应面真实几何支持_脱敏.csv',obs)
    dump('物理响应面条件.json',{'inclination_deg':inc,'WOB_kN':wob,'phi_deg':0.,
        'dip_range_deg':[float(dd[0]),float(dd[-1])],'relative_azimuth_range_deg':[-180,180],
        'eta_n_per_m':ncoef,'eta_s_per_m':scoef,'positive_turn':'increasing azimuth',
        'turning_curvature':'sin(I)*dA/dell, not raw dA/dell','status':'conditional model response, not new empirical validation'})


def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(parents=True,exist_ok=True);freeze()
    sections=load(SRC/'internal/验证自然段与独立输入.json');edges=load(SRC/'internal/训练曲率观测.json')
    ids=load(base.SCREEN/'internal/井号脱敏映射.json')
    assert len(sections)==19 and {s['well'] for s in sections}==WELLS
    assert abs(sum(s['length_m'] for s in sections)-5454.41918367347)<1e-6
    fits=load(SRC/'各折自然段定标系数_脱敏.json');chosen=load(SRC/'训练内结构选择与系数_脱敏.json')
    inputs={ids[w]:load(SRC/f'internal/{ids[w]}_完整区间独立输入.json') for w in WELLS}
    labels=read(SRC/'含训练内选择的逐井预测_脱敏.csv')
    all_labels=labels
    unique={}
    for r in labels:unique[r['well_code'],r['segment']]=r
    labels=list(unique.values())
    assert len(labels)==10
    diag.OUT=OUT
    natural=diag.natural_validation(sections,ids);diag.complete_error_budget();diag.stable_coefficients();diag.layer_support(sections,ids)
    points=base.legacy.csv(OUT/'地层描述统计输入_脱敏.csv');corr=correlations(points)
    train=training_size(edges,sections,ids,inputs,labels)
    # Use the full frozen prediction file so the zero-input check matches each model.
    sensitivity=input_sensitivity(ids,inputs,all_labels,fits,chosen)
    response_surface(edges,ids)
    # Training size3 must reproduce the frozen fixed-structure and Gao predictions.
    size_rows=read(OUT/'训练规模逐井逐组合预测_脱敏.csv');worst=0.
    for r in size_rows:
        if int(r['training_wells'])!=3:continue
        q=next(q for q in all_labels if q['well_code']==r['well_code'] and q['segment']==r['segment'] and q['model']==r['model'])
        diff=math.hypot(float(q['pred_E_m'])-float(r['pred_E_m']),float(q['pred_N_m'])-float(r['pred_N_m']))
        worst=max(worst,diff)
    assert worst<1e-8
    table('主实验全部候选预测_脱敏.csv',all_labels)
    # Verify source identities of the frozen numerical inputs and this implementation.
    paths=[SRC/'internal/训练曲率观测.json',SRC/'internal/验证自然段与独立输入.json',
        SRC/'含训练内选择的逐井预测_脱敏.csv',SRC/'各折自然段定标系数_脱敏.json',
        SRC/'训练内结构选择与系数_脱敏.json',Path(__file__)]
    dump('输入来源.json',[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths])
    for p in OUT.glob('*脱敏.*'):
        assert not any(w in p.read_text(encoding='utf-8-sig') for w in WELLS),p
    dump('计算核查.json',{'status':'passed','natural_sections':19,'physical_wells':4,'complete_responses':10,
        'training_size3_baseline_max_difference_m':worst,'training_sizes':[2,3],
        'training_combinations_are_not_independent_wells':True,'input_scenarios':13,
        'main_cohort_or_formula_modified':False,'p_values_or_significance_claims':False,'no_API_calls':True})
    dump('执行状态.json',{'status':'experiments_completed_pending_figures','natural_validation':True,'ablation':True,
        'coefficients':True,'error_decomposition':True,'training_size':True,'input_sensitivity':True,
        'response_surface':True,'layer_and_engineering_context':True,'word_manuscripts_modified':False})
    print('SUPPLEMENTS COMPLETE',flush=True)
    for r in train:print('TRAIN_SIZE',r,flush=True)
    for r in corr:
        if r['scope']=='all4':print('DESCRIPTIVE_CORR',r,flush=True)


if __name__=='__main__':main()
