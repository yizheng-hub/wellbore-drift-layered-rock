"""Supplementary evidence for the fixed four-well study, no new model tuning.

Reuse frozen outer-fold coefficients for natural-section endpoint validation;
decompose complete-interval errors and audit coefficient/stratum support.
"""
from __future__ import annotations

from collections import Counter,defaultdict
import csv
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/four_well_supplementary_diagnosis_20261101'
SRC=ROOT/'output/knowledge_discovery/four_well_three_interval_restore_20261101'
sys.path.insert(0,str(ROOT/'output/knowledge_discovery/four_well_three_interval_figures_20261101/_deps'))
import numpy as np
import paper2_restore_four_wells_three_intervals_20261101 as experiment

ref=experiment.ref
base=experiment.base
KINDS=['geometry','gao_natural','eta_natural','normal_strike_natural','normal_vertical_natural','training_selected']
NAMES={'geometry':'自然段入口切线参照','gao_natural':'高德利结构','eta_natural':'单η',
    'normal_strike_natural':'固定法向＋走向','normal_vertical_natural':'固定法向＋竖直','training_selected':'训练内选式流程'}
SEG={'0_to_T':'井口至三叠系底','0_to_S':'井口至志留系底','T_to_S':'三叠系底至志留系底'}


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(name,x):base.dump(OUT/name,x)
def table(name,x):base.strict.table(OUT/name,x)


def errors(target,pred):
    R=float(np.linalg.norm(target));Rh=float(np.linalg.norm(pred))
    theta=math.degrees(math.atan2(target[0],target[1]))%360 if R>=.01 else None
    ph=math.degrees(math.atan2(pred[0],pred[1]))%360 if Rh>=.01 else None
    err=abs((ph-theta+180)%360-180) if theta is not None and ph is not None else None
    return {'true_distance_m':R,'pred_distance_m':Rh,'distance_error_m':Rh-R,
        'vector_error_m':float(np.linalg.norm(target-pred)),'angular_abs_error_deg':err}


def natural_validation(sections,ids):
    fits=load(SRC/'各折自然段定标系数_脱敏.json')
    selected=load(SRC/'训练内结构选择与系数_脱敏.json')
    rows=[]
    for s in sections:
        code=ids[s['well']];target=np.array(s['true_EN_m'])
        for kind in KINDS:
            m=None
            if kind=='geometry':p=np.array(s['initial_tangent'])[:2]*s['length_m']
            else:
                if kind=='training_selected':
                    q=next(r for r in selected if r['test_well_code']==code)
                    m=q['coefficients'];p=experiment.natural_predict(s,m)
                else:
                    m=next(r for r in fits if r['test_well_code']==code and r['kind']==kind)
                    if kind=='gao_natural':p=base.predict(s,m)
                    else:p=experiment.natural_predict(s,m)
            rows.append({'well':s['well'],'well_code':code,'interval_id':s['interval_id'],
                'model':kind,'start_MD_m':s['start_MD_m'],'end_MD_m':s['end_MD_m'],'length_m':s['length_m'],
                'true_E_m':float(target[0]),'true_N_m':float(target[1]),'pred_E_m':float(p[0]),'pred_N_m':float(p[1]),
                **errors(target,p)})
    pw=[];summary=[]
    for kind in KINDS:
        for well in sorted(experiment.WELLS):
            rr=[r for r in rows if r['model']==kind and r['well']==well]
            pw.append({'well':well,'model':kind,**base.legacy.metrics(rr)})
        rr=[r for r in pw if r['model']==kind]
        summary.append({'model':kind,'aggregation':'equal_physical_wells','well_count':4,'natural_sections':19,
            'distance_MAE_m':float(np.mean([r['distance_MAE_m'] for r in rr])),
            'distance_RMSE_m':float(np.sqrt(np.mean([r['distance_RMSE_m']**2 for r in rr]))),
            'azimuth_MAE_deg':float(np.mean([r['azimuth_MAE_deg'] for r in rr])),
            'vector_RMSE_m':float(np.sqrt(np.mean([r['vector_RMSE_m']**2 for r in rr]))),
            'angle_defined_sections':sum(r['angle_valid_count'] for r in rr)})
    table('自然段直接验证指标_等井权.csv',summary)
    table('自然段逐井指标_脱敏.csv',base.legacy.public(pw,ids))
    table('自然段直接验证逐段预测_脱敏.csv',base.legacy.public(rows,ids))
    # Earlier fixed-structure natural endpoint results provide an independent baseline.
    expected={'geometry':4.687616365652954,'gao_natural':4.614417572108503,
        'eta_natural':3.7200868608241198,'normal_strike_natural':3.1658689357567447,
        'normal_vertical_natural':3.543448937721628}
    for r in summary:
        if r['model'] in expected:
            assert abs(r['vector_RMSE_m']-expected[r['model']])<2e-5,(r,expected[r['model']])
    return summary


def complete_error_budget():
    source=base.read_table(SRC/'含训练内选择的逐井预测_脱敏.csv')
    rows=[]
    for r in source:
        if r['model'] not in ['gao_natural','training_selected']:continue
        E,N,Eh,Nh=map(float,[r['true_E_m'],r['true_N_m'],r['pred_E_m'],r['pred_N_m']])
        R,Rh=math.hypot(E,N),math.hypot(Eh,Nh)
        radial=(Rh-R)**2;directional=max(0.,2*(R*Rh-E*Eh-N*Nh));vector=(E-Eh)**2+(N-Nh)**2
        assert abs(radial+directional-vector)<1e-7
        rows.append({'well_code':r['well_code'],'segment':r['segment'],'model':r['model'],
            'radial_squared_error_m2':radial,'direction_interaction_m2':directional,'vector_squared_error_m2':vector,
            'Gao_direction_undefined':not bool(r['angular_abs_error_deg']) if r['model']=='gao_natural' else False})
    summary=[]
    for seg in SEG:
        for kind in ['gao_natural','training_selected']:
            rr=[r for r in rows if r['segment']==seg and r['model']==kind]
            total=sum(r['vector_squared_error_m2'] for r in rr)
            for r in rr:r['within_interval_vector_SSE_share']=r['vector_squared_error_m2']/total
            radial=sum(r['radial_squared_error_m2'] for r in rr)/len(rr)
            directional=sum(r['direction_interaction_m2'] for r in rr)/len(rr)
            summary.append({'segment':seg,'model':kind,'well_count':len(rr),'radial_MSE_m2':radial,
                'direction_interaction_MSE_m2':directional,'vector_RMSE_m':math.sqrt(radial+directional),
                'radial_fraction':radial/(radial+directional),'direction_fraction':directional/(radial+directional)})
    table('完整三段逐井误差分解_脱敏.csv',rows);table('完整三段误差分解汇总.csv',summary)
    return rows,summary


def stable_coefficients():
    fits=load(SRC/'各折自然段定标系数_脱敏.json')
    rr=[r for r in fits if r['kind']=='normal_strike_natural']
    out=[{'held_out_well':r['test_well_code'],'eta_n_per_m':r['eta_n_per_m'],'eta_s_per_m':r['eta_s_per_m']} for r in rr]
    table('固定法向走向系数稳定性_脱敏.csv',out)
    stats={k:{'minimum':min(r[k] for r in out),'maximum':max(r[k] for r in out),
              'positive_folds':sum(r[k]>0 for r in out),'negative_folds':sum(r[k]<0 for r in out)}
           for k in ['eta_n_per_m','eta_s_per_m']}
    dump('固定结构系数稳定性.json',stats)
    return stats


def layer_support(sections,ids):
    groups=defaultdict(list)
    for s in sections:groups[s['surface_top']].append(s)
    rows=[];points=[]
    for layer,ss in sorted(groups.items()):
        rows.append({'surface_top':layer,'natural_sections':len(ss),'physical_wells':len({s['well'] for s in ss}),
            'length_m':sum(s['length_m'] for s in ss),'dip_min_deg':min(s['dip_deg'] for s in ss),
            'dip_max_deg':max(s['dip_deg'] for s in ss)})
        for s in ss:
            target=np.array(s['true_EN_m']);g=np.array(s['initial_tangent'])[:2]*s['length_m']
            points.append({'well_code':ids[s['well']],'surface_top':layer,'length_m':s['length_m'],
                'dip_deg':s['dip_deg'],'drift_m_per_km':float(np.linalg.norm(target))/s['length_m']*1000,
                'geometric_residual_m_per_km':float(np.linalg.norm(target-g))/s['length_m']*1000})
    table('地层统计可用性.csv',rows);table('地层描述统计输入_脱敏.csv',points)
    return rows


def report(natural,budget,stability,layers):
    lines=['# 四井三段研究的补充实验可行性与首轮结果','',
        '本轮保持原4井、19个自然定标段及完整三段主验证。没有改动论文、主协议、井组、已有指标或全数据展示公式；没有新增API调用。','',
        '## 当前章节缺少的证据','',
        '工作目录主稿和副本Results仍为10井旧稿。当前4井三段结果须先统一替换；旧的层位比例、10井成绩和工程拟合公式不能直接保留。',
        '现有主对比给出完整三段迁移性能，但还需要分别说明自然段公式是否有效、额外方向项是否有贡献、结论是否受单井影响，以及适用条件。','',
        '## 本轮补算 自然段直接留井验证','',
        '沿用冻结的各折系数和训练内选式，不重新训练或选参；每口测试井的自然段始终整井隔离。按各自然段真实长度积分，不裁成30m窗口。自然段初始姿态作为已知边界，完整三段仍从竖直井口一次积分，两个任务分别报告。',
        '主指标采用井间等权：先计算各井均值/MSE，再在4井间平均；19段不当作19口独立井。','',
        '| 模型 | 距离MAE/m | 距离RMSE/m | 方位MAE/° | 向量RMSE/m |','|---|---:|---:|---:|---:|']
    for r in natural:lines.append(f"| {NAMES[r['model']]} | {r['distance_MAE_m']:.3f} | {r['distance_RMSE_m']:.3f} | {r['azimuth_MAE_deg']:.2f} | {r['vector_RMSE_m']:.3f} |")
    lines+=['','这一项是补充的自然条件验证，不替换完整三段主表，也不把不同长度任务的误差作为提升百分比互比。','',
        '## 本轮补算 完整三段误差来源','',
        '向量平方误差严格分解为：','',
        '    ||dhat−d||² = (Rhat−R)² + 2(Rhat R−dhat·d)',
        '    = (Rhat−R)² + 2 Rhat R [1−cos(Δθ)]  （方向可定义时）','',
        '第一项表示幅度误差，第二项表示方向交互造成的误差。零预测向量的第二项在代数上为0，不表示其方向预测正确；其方向仍无定义。','',
        '| 区间 | W02占本研究向量平方误差 | 径向项占比 | 方向交互项占比 |','|---|---:|---:|---:|']
    rows,summary=budget
    for seg in SEG:
        r=next(r for r in rows if r['segment']==seg and r['model']=='training_selected' and r['well_code']=='W02')
        q=next(r for r in summary if r['segment']==seg and r['model']=='training_selected')
        lines.append(f"| {SEG[seg]} | {100*r['within_interval_vector_SSE_share']:.2f}% | {100*q['radial_fraction']:.2f}% | {100*q['direction_fraction']:.2f}% |")
    lines+=['','主结果保留全部原定井。误差贡献用于解释总体指标，不用于按成绩删井。下部还需结合有记录的作业比例和状态不明比例进行逐井解释，不把全部反向偏差归因于单一因素。','',
        '## 可直接补充 固定结构的系数与消融','',
        f"固定法向—走向式的法向系数在4折中均为正，范围{stability['eta_n_per_m']['minimum']:.7f}—{stability['eta_n_per_m']['maximum']:.7f}m⁻¹；走向系数在4折中均为负，范围{stability['eta_s_per_m']['minimum']:.7f}—{stability['eta_s_per_m']['maximum']:.7f}m⁻¹。",
        '这些折共享训练井，符号一致属于当前井组内的稳定性描述，不能当作4次独立机制复现。不同结构的同名系数不直接混合比较。',
        '单η、法向—走向、法向—竖直及训练内选式的完整三段成绩已有，可新增正式消融表和候选选择频率图，无须重新跑模型。',
        '区域平均漂移率参照的完整三段留井预测也已存在，可作为补充基准，说明物理表达式相对简单区域规律的作用。','',
        '## 推荐新增且需要独立执行的实验','',
        '1. 固定结构的训练规模敏感性：在每个外层留井训练集内，比较全部两井组合与三井定标；固定同一测试井和三段，先在同一测试井内汇总训练组合，再跨井汇总。用于判断增加定标井是否稳定系数，不把组合当作新增独立井。',
        '2. 产状与负荷输入敏感性：固定各折系数，对倾角、倾向和WOB施加预先规定的少量扰动；高德利与本研究使用相同扰动。角度扰动、WOB比例必须标为假设情景，不写成仪器实测误差或置信区间。',
        '3. 物理响应面：在实际变量支持范围内，绘制相对方位、倾角及负荷变化时的曲率方向和强度。该图解释公式行为，不是新增实测验证；响应面应标记真实样本分布，避免把外推区域当成发现。',
        '4. 地层与工程条件分析：当前19段覆盖7类上界面，每类由2—3井支持。可按井、层位展示单位进尺漂移及扣除几何延续后的残差，不宜对原始位移距离与倾角直接做不控制段长的相关分析。','',
        '## 地层统计的资料支持','',
        '| 上界面 | 自然段数 | 物理井数 | 支持进尺/m |','|---|---:|---:|---:|']
    for r in layers:lines.append(f"| {r['surface_top']} | {r['natural_sections']} | {r['physical_wells']} | {r['length_m']:.2f} |")
    lines+=['','层位统计属于现有4井自然段的描述证据；完整三段为含作业影响的实际位移，二者分别展示。','',
        '## 建议章节组织','',
        '- 3.1 数据支持与三段位移特征。',
        '- 3.2 与高德利结构的完整三段比较。',
        '- 3.3 自然段直接验证及公式项消融。',
        '- 3.4 区域公式、系数稳定性与响应规律。',
        '- 3.5 逐井误差来源、工程条件和敏感性。','',
        '如正文仍以大模型辅助发现作为主线，还需核对当前三个候选的生成、审查和采纳记录。旧10井Gemini候选未在本4井协议中验证，不能移用其成绩作为当前增益证据。',
        '优先级：先纳入本轮自然段验证、现有消融和误差分解，再执行训练规模与输入敏感性；层位关系作为描述性补充。']
    (OUT/'补充实验可行性与首轮结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(parents=True,exist_ok=True)
    sections=load(SRC/'internal/验证自然段与独立输入.json')
    ids=load(base.SCREEN/'internal/井号脱敏映射.json')
    assert len(sections)==19 and {s['well'] for s in sections}==experiment.WELLS
    natural=natural_validation(sections,ids)
    budget=complete_error_budget();stability=stable_coefficients();layers=layer_support(sections,ids)
    report(natural,budget,stability,layers)
    dump('执行状态.json',{'status':'completed','new_fit_or_selection':False,'natural_sections':19,'physical_wells':4,
        'original_three_interval_protocol_modified':False,'manuscript_modified':False,'external_API_requests':0,
        'error_decomposition_identity_checked':True,'future_sensitivity_experiments_executed':False})
    for r in natural:print(r,flush=True)


if __name__=='__main__':main()
