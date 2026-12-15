"""Paper-1-style scientific figures for the completed four-well supplements."""
from __future__ import annotations

from collections import Counter,defaultdict
import csv
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/four_well_supplementary_experiments_20261101'
SRC=ROOT/'output/knowledge_discovery/four_well_three_interval_restore_20261101'
DEPS=ROOT/'output/knowledge_discovery/four_well_three_interval_figures_20261101/_deps'
sys.path.insert(0,str(DEPS));os.environ['MPLCONFIGDIR']=str(OUT/'_mplconfig')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm

COL={'gao_natural':'#437AB4','eta_natural':'#9076B1','normal_strike_natural':'#CD7465',
     'normal_vertical_natural':'#D8A34F','training_selected':'#CD7465','geometry':'#777777'}
NAME={'gao_natural':'Gao benchmark','eta_natural':'Normal only','normal_strike_natural':'Normal + strike',
      'normal_vertical_natural':'Normal + vertical','training_selected':'Training-selected procedure','geometry':'Initial tangent'}
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from publication_wells import CORE, core_text
IDS=list(CORE);WCOL=dict(zip(IDS,['#437AB4','#CD7465','#CD7465','#D8A34F']))
MARK=dict(zip(IDS,['o','s','^','D']))
SEG=['0_to_T','0_to_S','T_to_S'];SLABEL={'0_to_T':'WH–T','0_to_S':'WH–S','T_to_S':'T–S'}
STYLE={'font.family':'Times New Roman','font.size':10.5,'axes.labelsize':10.5,'axes.titlesize':10.8,
       'axes.titleweight':'bold','xtick.labelsize':9.5,'ytick.labelsize':9.5,'legend.fontsize':9,
       'axes.linewidth':.6,'grid.linewidth':.4,'grid.alpha':.45,'grid.color':'#D7D7D7',
       'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','savefig.facecolor':'white'}
plt.rcParams.update(STYLE)


def read(name,folder=OUT):
    with (folder/name).open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(core_text(line) for line in stream))
    result=[]
    for r in rows:
        q={}
        for k,v in r.items():
            if v=='':q[k]=None
            else:
                try:q[k]=float(v)
                except (ValueError,TypeError):q[k]=v
        result.append(q)
    return result
def load(name):return json.loads(core_text((OUT/name).read_text(encoding='utf-8-sig')))
def finish(fig,name):
    p=OUT/'figures';p.mkdir(exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(p/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def axis(ax):
    ax.grid(True);ax.set_axisbelow(True)
    for sp in ax.spines.values():sp.set_color('#555555');sp.set_linewidth(.6)
def well_legend(fig,y=.01):
    fig.legend(handles=[Line2D([],[],ls='',marker=MARK[c],mfc=WCOL[c],mec='black',mew=.4,label=c) for c in IDS],
        loc='lower center',bbox_to_anchor=(.5,y),ncol=4,frameon=False)


def fig1():
    rr=read('自然段直接验证逐段预测_脱敏.csv');selected=[r for r in rr if r['model']=='training_selected']
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.4))
    keys=[('true_E_m','pred_E_m','Eastward displacement','E'),('true_N_m','pred_N_m','Northward displacement','N'),
          ('true_distance_m','pred_distance_m','Displacement magnitude','R')]
    for ax,(truth,pred,title,label),letter in zip(axs.flat,keys,'abc'):
        error=np.array([r[pred]-r[truth] for r in selected]);weights=np.array([1/4/sum(x['well_code']==r['well_code'] for x in selected) for r in selected])
        mae=float(weights@abs(error));rmse=float(np.sqrt(weights@(error**2)))
        lo=min(min(r[truth],r[pred]) for r in selected);hi=max(max(r[truth],r[pred]) for r in selected);pad=max(.12,.08*(hi-lo))
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],ls='--',color='#555555',lw=.8,label='Identity',zorder=1)
        for code in IDS:
            ss=[r for r in selected if r['well_code']==code]
            ax.scatter([r[truth] for r in ss],[r[pred] for r in ss],c=WCOL[code],marker=MARK[code],s=27,ec='black',lw=.35,zorder=3)
        ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel=f'Observed {label} (m)',ylabel=f'OOF predicted {label} (m)')
        ax.set_title(f'({letter}) {title}\nMAE = {mae:.3f} m; RMSE = {rmse:.3f} m')
        axis(ax)
    ax=axs[1,1]
    for model in ['gao_natural','normal_strike_natural','training_selected']:
        ss=sorted([r for r in rr if r['model']==model and r['angular_abs_error_deg'] is not None],key=lambda r:r['angular_abs_error_deg'])
        w=np.array([1/4/sum(t['well_code']==r['well_code'] for t in ss) for r in ss])
        ax.step([0]+[r['angular_abs_error_deg'] for r in ss]+[180],[0]+list(np.cumsum(w))+[1],where='post',color=COL[model],lw=1.2,label=NAME[model])
    for v,ls in [(30,':'),(45,'--')]:ax.axvline(v,color='#777777',lw=.7,ls=ls)
    ax.set(xlim=(0,180),ylim=(0,1.02),xlabel='Absolute direction error (deg)',ylabel='Equal-well cumulative fraction')
    ax.set_title('(d) Direction-error distribution');axis(ax);ax.legend(frameon=False,fontsize=7.5,loc='lower right')
    fig.subplots_adjust(left=.10,right=.98,bottom=.15,top=.90,hspace=.53,wspace=.35);well_legend(fig,.005)
    finish(fig,'FigS1_natural_section_validation')


def fig2():
    kinds=['gao_natural','eta_natural','normal_strike_natural','normal_vertical_natural','training_selected']
    full=read('主实验全部候选预测_脱敏.csv');natural=read('自然段逐井指标_脱敏.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.4))
    for ax,task,letter in zip(axs.flat,['natural',*SEG],'abcd'):
        if task=='natural':rr=natural;key='vector_RMSE_m';title='Natural sections'
        else:rr=[r for r in full if r['segment']==task];key='vector_error_m';title=SLABEL[task]
        vals=[]
        for i,model in enumerate(kinds):
            ss=[r for r in rr if r['model']==model];vv=[r[key] for r in ss];vals+=vv
            rms=math.sqrt(float(np.mean(np.array(vv)**2)))
            for q in ss:
                c=q['well_code'];offset=(IDS.index(c)-1.5)*.09
                ax.scatter(q[key],i+offset,c=COL[model],marker=MARK[c],s=22,ec='black',lw=.35,zorder=3)
            ax.plot([rms,rms],[i-.22,i+.22],color='black',lw=1.4,zorder=4)
        ax.set(yticks=range(5),yticklabels=[NAME[k].replace('Gao-derived reference','Gao reference').replace('Discovery procedure','Selected procedure') for k in kinds],
            ylim=(4.55,-.55),xlim=(-.015*max(vals),max(vals)*1.09),xlabel='Equal-well vector RMSE (m)' if task=='natural' else 'Endpoint vector error (m)')
        ax.set_title(f'({letter}) {title}');axis(ax);ax.tick_params(axis='y',labelsize=8.5)
    fig.subplots_adjust(left=.23,right=.98,bottom=.13,top=.93,hspace=.42,wspace=.64)
    fig.legend(handles=[Line2D([],[],ls='',marker=MARK[c],mfc='white',mec='black',label=c) for c in IDS],loc='lower center',bbox_to_anchor=(.52,.005),ncol=4,frameon=False)
    finish(fig,'FigS2_component_ablation')


def fig3():
    rr=read('固定法向走向系数稳定性_脱敏.csv')
    final=json.loads((ROOT/'output/knowledge_discovery/four_well_three_interval_figures_20261101/formula/Final_regional_formula.json').read_text(encoding='utf-8'))['coefficients']
    chosen=json.loads((SRC/'训练内结构选择与系数_脱敏.json').read_text(encoding='utf-8'))
    fig,axs=plt.subplots(1,3,figsize=(7.2,3.0))
    for ax,key,title,letter in zip(axs[:2],['eta_n_per_m','eta_s_per_m'],['Normal coefficient','Strike coefficient'],'ab'):
        for i,code in enumerate(IDS):
            r=next(r for r in rr if r['held_out_well']==code)
            ax.scatter(i+1,1e3*r[key],c=WCOL[code],marker=MARK[code],s=37,ec='black',lw=.4,zorder=3)
        ax.axhline(1e3*final[key],color='black',ls='--',lw=.8,label='All-four-well refit')
        ax.set(xticks=[1,2,3,4],xticklabels=IDS,xlabel='Held-out well',ylabel=r'Coefficient ($10^{-3}$ m$^{-1}$)')
        ax.set_title(f'({letter}) {title}');axis(ax);ax.tick_params(axis='x',labelsize=8)
    ax=axs[2];count=Counter(r['selected_structure'] for r in chosen)
    ax.bar([0,1],[count['normal_strike_natural'],count['normal_vertical_natural']],color=[COL['normal_strike_natural'],COL['normal_vertical_natural']],ec='black',lw=.5,width=.6)
    ax.set(xticks=[0,1],xticklabels=['Normal\n+ strike','Normal\n+ vertical'],yticks=range(5),ylim=(0,4.4),ylabel='Number of outer folds')
    for x,n in enumerate([3,1]):ax.text(x,n+.1,str(n),ha='center')
    ax.set_title('(c) Selected structures');axis(ax)
    fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.86,wspace=.50)
    finish(fig,'FigS3_coefficient_and_structure_stability')


def fig4():
    rr=read('完整三段误差分解汇总.csv');ww=read('完整三段逐井误差分解_脱敏.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.65),gridspec_kw={'width_ratios':[1.25,1]})
    ax=axs[0]
    for j,m in enumerate(['gao_natural','training_selected']):
        x=np.arange(3)+(j-.5)*.34
        ss=[next(r for r in rr if r['model']==m and r['segment']==seg) for seg in SEG]
        radial=np.array([r['radial_fraction'] for r in ss])*100;direction=100-radial
        ax.bar(x,radial,width=.30,color='#437AB4',ec='black',lw=.4,hatch='' if j==0 else '//')
        ax.bar(x,direction,bottom=radial,width=.30,color='#CD7465',ec='black',lw=.4,hatch='' if j==0 else '//')
        for xx,q in zip(x,ss):ax.text(xx,103,f"{q['vector_RMSE_m']:.1f}",ha='center',fontsize=8,rotation=90)
    ax.set(xticks=range(3),xticklabels=[SLABEL[s] for s in SEG],ylim=(0,146),yticks=(0,25,50,75,100),ylabel='Share of vector MSE (%)')
    ax.set_title('(a) Distance and direction error budget');axis(ax)
    ax.text(.5,-.20,'Within each interval: Gao benchmark left; selected model right',ha='center',transform=ax.transAxes,fontsize=8.5)
    ax.legend(handles=[Patch(fc='#437AB4',label='Radial term'),Patch(fc='#CD7465',label='Direction interaction')],loc='upper center',bbox_to_anchor=(.5,.995),ncol=2,frameon=False,fontsize=8.3,handlelength=1.3,columnspacing=1.1)
    ax=axs[1];mat=np.full((4,3),np.nan)
    for i,code in enumerate(IDS):
        for j,seg in enumerate(SEG):
            q=next((r for r in ww if r['model']=='training_selected' and r['well_code']==code and r['segment']==seg),None)
            if q:mat[i,j]=100*q['within_interval_vector_SSE_share']
    im=ax.imshow(np.ma.masked_invalid(mat),vmin=0,vmax=100,cmap=__import__('matplotlib').colors.LinearSegmentedColormap.from_list('share',['#FFFCF8','#AACDE5','#437AB4']),aspect='auto')
    for i in range(4):
        for j in range(3):ax.text(j,i,'NA' if np.isnan(mat[i,j]) else f'{mat[i,j]:.1f}%',ha='center',va='center',fontsize=9,color='white' if mat[i,j]>60 else 'black')
    ax.set(yticks=range(4),yticklabels=IDS,xticks=range(3),xticklabels=[SLABEL[s] for s in SEG])
    ax.set_title('(b) Well contribution to procedure SSE')
    fig.subplots_adjust(left=.09,right=.96,top=.86,bottom=.235,wspace=.44)
    finish(fig,'FigS4_error_budget_and_well_influence')


def fig5():
    rr=read('训练规模等井权指标.csv');pw=read('训练规模逐测试井汇总_脱敏.csv')
    fig,axs=plt.subplots(1,3,figsize=(7.2,3.0))
    for ax,seg,letter in zip(axs,SEG,'abc'):
        for model in ['gao_natural','normal_strike_natural']:
            codes=IDS if seg=='0_to_T' else IDS[:3]
            for code in codes:
                vals=[next(r['vector_RMSE_m'] for r in pw if r['well_code']==code and r['model']==model and r['segment']==seg and r['training_wells']==n) for n in [2,3]]
                ax.plot([2,3],vals,color=COL[model],alpha=.23,lw=.7)
            vals=[next(r['vector_RMSE_m'] for r in rr if r['model']==model and r['segment']==seg and r['training_wells']==n) for n in [2,3]]
            ax.plot([2,3],vals,color=COL[model],marker='o' if model=='gao_natural' else 'D',ms=4,lw=1.5,label=NAME[model])
        ax.set(xticks=[2,3],xlim=(1.85,3.15),xlabel='Natural training wells',ylabel='Vector RMSE (m)')
        ax.set_title(f'({letter}) {SLABEL[seg]}');axis(ax)
    axs[0].legend(frameon=False,fontsize=8,loc='upper right')
    fig.subplots_adjust(left=.09,right=.98,top=.84,bottom=.22,wspace=.48)
    finish(fig,'FigS5_training_well_sensitivity')


def fig6():
    rr=read('输入敏感性汇总.csv')
    fig,axs=plt.subplots(3,3,figsize=(7.2,6.2))
    fields=[('dip',[-1.,-.5,0.,.5,1.],'Dip offset (deg)'),('azimuth',[-10.,-5.,0.,5.,10.],'Dip-azimuth offset (deg)'),
            ('WOB',[-.2,-.1,0.,.1,.2],'Observed WOB change (%)')]
    for row,(field,ds,label) in enumerate(fields):
        for col,seg in enumerate(SEG):
            ax=axs[row,col]
            for model in ['gao_natural','training_selected']:
                vals=[]
                for d in ds:
                    q=next(r for r in rr if r['model']==model and r['segment']==seg and
                        (r['scenario']=='base' if d==0 else r['field']==field and r['delta']==d))
                    vals.append(q['vector_RMSE_m'])
                xx=[d*100 for d in ds] if field=='WOB' else ds
                ax.plot(xx,vals,color=COL[model],marker='o' if model=='gao_natural' else 's',ms=3,lw=1.,label=NAME[model])
            ax.set_xlabel(label);ax.set_ylabel('Vector RMSE (m)')
            ax.set_title(f'({"abcdefghi"[row*3+col]}) {SLABEL[seg]}');axis(ax)
    axs[0,0].legend(frameon=False,fontsize=7,loc='upper right')
    fig.subplots_adjust(left=.10,right=.98,bottom=.09,top=.94,hspace=.72,wspace=.48)
    finish(fig,'FigS6_input_sensitivity')


def fig7():
    rows=read('物理响应面网格.csv');obs=read('响应面真实几何支持_脱敏.csv');condition=load('物理响应面条件.json')
    dd=sorted({r['dip_deg'] for r in rows});aa=sorted({r['relative_azimuth_deg'] for r in rows})
    fig,axs=plt.subplots(1,3,figsize=(7.6,3.4))
    ax=axs[0]
    for code in IDS:
        rr=[r for r in obs if r['well_code']==code]
        ax.scatter([r['relative_azimuth_deg'] for r in rr],[r['dip_deg'] for r in rr],s=6,c=WCOL[code],marker=MARK[code],alpha=.65,linewidths=0,label=code)
    ax.set(xlim=(-180,180),ylim=(min(dd)-0.5,max(dd)+0.5),xlabel='Relative azimuth (deg)',ylabel='Bedding dip (deg)')
    ax.set_title('(a) Observed geometric support');axis(ax);ax.legend(frameon=False,fontsize=7.3,ncol=2,loc='upper left')
    for ax,key,title in zip(axs[1:],['inclination_curvature_per_m','turning_curvature_per_m'],['(b) Inclination curvature','(c) Turning curvature']):
        z=np.array([r[key]*1e4 for r in rows]).reshape(len(dd),len(aa));v=max(abs(z.min()),abs(z.max()))
        im=ax.pcolormesh(aa,dd,z,cmap=__import__('matplotlib').colors.LinearSegmentedColormap.from_list('curvature',['#437AB4','#AACDE5','#FFFCF8','#F0B397','#B53039']),norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),shading='auto',rasterized=True)
        ax.contour(aa,dd,z,levels=[0],colors='black',linewidths=.6)
        ax.scatter([r['relative_azimuth_deg'] for r in obs],[r['dip_deg'] for r in obs],s=2,c='black',alpha=.18,lw=0)
        ax.set(xlim=(-180,180),xlabel='Relative azimuth (deg)',ylabel='Bedding dip (deg)');ax.set_title(title)
        cs=ax.contour(aa,dd,z,levels=[-1,-.5,.5,1],colors="#3b333f",linewidths=.42)
        ax.clabel(cs,inline=True,fontsize=7.8,fmt="%g",inline_spacing=2)
    fig.suptitle(f"Conditional model response: I = {condition['inclination_deg']:.2f}°; WOB = {condition['WOB_kN']:.0f} kN",fontsize=10.5,y=.98)
    fig.subplots_adjust(left=.08,right=.97,top=.78,bottom=.19,wspace=.45)
    finish(fig,'FigS7_physical_response_and_support')


def fig8():
    rr=read('地层描述统计输入_脱敏.csv');corr=read('倾角关系描述相关与删井敏感性_脱敏.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.7))
    for ax,key,title,letter in zip(axs[0],['drift_m_per_km','geometric_residual_m_per_km'],['Drift intensity','Geometric-residual intensity'],'ab'):
        rho=next(r['Spearman_rho'] for r in corr if r['scope']=='all4' and r['metric']==key)
        for code in IDS:
            ss=[r for r in rr if r['well_code']==code]
            ax.scatter([r['dip_deg'] for r in ss],[r[key] for r in ss],c=WCOL[code],s=25,marker=MARK[code],ec='black',lw=.3)
        ax.set_xlabel('Bedding dip (deg)');ax.set_ylabel('Intensity (m/km)')
        ax.set_xlim(0,15);ax.set_xticks([0,5,10,15])
        ax.set_title(f'({letter}) {title}\nSpearman ρ = {rho:.2f}');axis(ax)
    ax=axs[1,0];layers=['Z (E)','Z (K)','Z (J)','Z (T)','Z (P)','Z (C)','Z (D)'];counts=[]
    for i,layer in enumerate(layers):
        vals=[];ss=[r for r in rr if r['surface_top']==layer]
        for code in sorted({r['well_code'] for r in ss}):
            v=float(np.median([r['drift_m_per_km'] for r in ss if r['well_code']==code]));vals.append(v)
            ax.scatter(i+(IDS.index(code)-1.5)*.09,v,c=WCOL[code],marker=MARK[code],s=23,ec='black',lw=.3,zorder=3)
        ax.vlines(i,min(vals),max(vals),color='#666666',lw=.7);ax.plot([i-.2,i+.2],[np.median(vals)]*2,c='black',lw=1.3)
        counts.append(len(vals))
    ax.set_xticks(range(7),[f'{k[3:-1]}\n(n={n})' for k,n in zip(layers,counts)])
    ax.set(xlabel='Source stratigraphic interval',ylabel='Drift intensity (m/km)');ax.set_title('(c) Observed well-level layer statistics');axis(ax)
    ax=axs[1,1];coverage=read('三段输入与工况覆盖_脱敏.csv',SRC)
    index={c:i for i,c in enumerate(IDS)};coverage.sort(key=lambda r:(index[r['well_code']],SEG.index(r['segment'])))
    y=np.arange(len(coverage));left=np.zeros(len(coverage))
    for key,color,label in [('natural_inferred_fraction','#CD7465','Natural inferred'),('intervention_fraction','#D8A34F','Intervention'),('unknown_fraction','#C4C8CC','Unknown')]:
        v=np.array([r[key] or 0. for r in coverage])*100
        ax.barh(y,v,left=left,color=color,height=.62,ec='white',lw=.25,label=label);left+=v
    ax.set_yticks(y,[r['well_code']+' '+SLABEL[r['segment']] for r in coverage],fontsize=7.5)
    ax.set(xlim=(0,100),ylim=(len(coverage)-.5,-.5),xlabel='Share of complete interval (%)')
    ax.set_title('(d) Actual operating-condition coverage');axis(ax)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,ncol=3,fontsize=7)
    fig.subplots_adjust(left=.11,right=.98,bottom=.16,top=.88,hspace=.55,wspace=.54)
    well_legend(fig,.005);finish(fig,'FigS8_geological_and_operating_context')


CAPTIONS=[
 ('FigS1_natural_section_validation',
  'Natural-section validation using frozen outer-fold models. Panels (a–c) show observed and training-selected predictions for the eastward, northward and magnitude responses of 19 natural sections from four held-out wells. Dashed lines denote identity. Panel (d) shows equal-well-weighted direction-error ECDFs. The 30° and 45° lines are visual guides. Metrics give each physical well equal weight. Natural sections retain their original lengths and use their observed initial tangent; complete-interval forecasts remain separate.',
  '采用冻结外层模型进行自然段补充验证。（a—c）展示4井19个自然段的东、北及距离实测值与发现流程预测值，虚线为恒等线。（d）为等井权方位误差经验分布，30°和45°线仅为视觉参考。自然段保持原始长度并使用各段已知起始姿态，完整三段预测另行评价。'),
 ('FigS2_component_ablation',
  'Component ablation on natural sections and the three complete responses. Points represent held-out physical wells; marker shape identifies the well. Black bars indicate equal-well vector RMSE. For natural sections, each point is that well’s section-level vector RMSE; for complete intervals it is the single endpoint vector error. All models use the same wells within a panel. The fixed normal–strike candidate and the training-selected procedure are reported separately.',
  '自然段与完整三段的公式项消融。点代表留出物理井，形状表示井代号，黑色短线表示等井权向量RMSE。自然段中的点为该井段级向量RMSE；完整区间中的点为单个末端向量误差。同一面板保持相同井组，固定法向—走向结构与训练内选式流程分别报告。'),
 ('FigS3_coefficient_and_structure_stability',
  'Coefficient and structural stability. Panels (a,b) show the normal and strike coefficients of the fixed normal–strike structure when each well is held out; dashed lines show the full-four-well display refit. Panel (c) gives structures selected in the four outer folds. Overlapping training sets mean that these four folds are not independent replications of a physical mechanism.',
  '系数与结构稳定性。（a、b）展示固定法向—走向结构在各留井折中的系数，虚线为全4井展示式系数；（c）展示4个外层折的结构选择。各折训练井有重叠，不能视为4次独立物理机理复现。'),
 ('FigS4_error_budget_and_well_influence',
  'Complete-interval error budget and well influence. Panel (a) partitions vector MSE into squared radial error and the direction interaction, 2(Rhat R−dhat·d); labels above bars give total vector RMSE in metres. Within each interval the Gao bar is left and the discovery-procedure bar is right. Panel (b) shows each well’s share of the procedure’s interval SSE. NA denotes an unavailable response. A zero prediction has undefined azimuth; its zero interaction term is an algebraic consequence, not correct direction.',
  '完整三段误差分解与单井贡献。（a）将向量MSE分解为幅度平方误差和方向交互项，柱顶数值为总向量RMSE（m）；每组左为高德利，右为发现流程。（b）展示各井占该区间总向量平方误差的比例。NA为标签缺失。零预测的方位无定义，其方向交互项为0是代数结果，不表示方向正确。'),
 ('FigS5_training_well_sensitivity',
  'Sensitivity to the number of natural-calibration wells. For each held-out physical well, every two-well subset of the other three wells is compared with their full three-well fit. Thin lines give held-out-well results after averaging MSE over training combinations; bold lines give equal-well aggregate RMSE. Gao h selection and WOB imputation are recomputed inside each training subset. Training combinations are not counted as additional independent wells. The normal–strike structure is fixed in this conditional analysis.',
  '自然定标井数量敏感性。同一留出井下，比较其余3井的全部两井组合与完整三井定标。细线为先在各训练组合间平均MSE后的逐测试井结果，粗线为等井权RMSE。高德利h选参和WOB填补均在当前训练子集内重新计算；组合不计作新增独立井。该分析固定法向—走向结构。'),
 ('FigS6_input_sensitivity',
  'Prespecified input sensitivity at fixed outer-fold coefficients. Known bedding dips are shifted by −1°, −0.5°, 0°, +0.5° and +1°; dip azimuths by −10°, −5°, 0°, +5° and +10°; observed WOB by −20%, −10%, 0%, +10% and +20%. Normals and strike directions are updated together, dip is clipped to [0°,90°], and imputed WOB is unchanged. The same scenarios are applied to both models without coefficient refitting. These are hypothetical stress scenarios rather than measurement-precision estimates.',
  '固定外层折系数后的预定输入敏感性：倾角偏移±0.5°和±1°，倾向偏移±5°和±10°，实测WOB变化±10%和±20%，均包含零扰动。同步更新法向和走向；倾角限制在0°—90°，填补WOB不变。两个模型采用相同扰动，不重新拟合系数。这些为假设情景，不是测量精度估计。'),
 ('FigS7_physical_response_and_support',
  'Conditional response of the final regional normal–strike formula. Panel (a) gives observed relative geometry; repeated curvature observations are not independent wells. Panels (b,c) show inclination curvature and turning curvature, sin(I)dA/dell, at the stated weighted-median inclination and WOB. Positive turning increases azimuth. Black points mark observed geometric support, while inclination and WOB vary across those observations. The surfaces illustrate the fitted mathematical response, including unsupported geometry, and are not additional field validation.',
  '最终区域法向—走向公式的条件响应。（a）展示真实相对几何分布，重复曲率观测不等于独立井；（b、c）在标注的加权中位井斜和WOB下展示增斜曲率与转向曲率sin(I)dA/dℓ，转向正值为方位增加。黑点表示已有几何支持，但这些观测的井斜和WOB并不固定。响应面为拟合数学式行为，含未被样本覆盖的几何范围，不是新增现场验证。'),
 ('FigS8_geological_and_operating_context',
  'Geological and operating context. Panels (a,b) relate bedding dip to drift intensity and initial-tangent-residual intensity per kilometre on the 19 natural sections; pooled Spearman coefficients are descriptive. Panel (c) gives well-level layer statistics: points are within-well medians, vertical lines are observed between-well ranges, and black bars are medians across the available wells, not confidence intervals. Source layer codes are retained and n counts physical wells. Panel (d) gives recorded natural, intervention and unknown fractions for the ten available complete responses. These overlapping responses are not ten independent wells.',
  '地层与作业条件分析。（a、b）展示19个自然段的倾角与单位进尺漂移、初始切线残差的关系，合并Spearman系数仅作描述。（c）点为井内层段中位数，竖线为井间实测范围，黑线为可用井中位数，均非置信区间；保留源层位代码，n为物理井数。（d）展示10个可用完整响应中的自然、干预与未知进尺比例，重叠响应不等于10口独立井。')]


def write_metadata():
    funcs=[fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8]
    captions=[]
    for i,(name,en,cn) in enumerate(CAPTIONS,1):captions.extend([f'## Figure S{i}',name,'',en,'',cn,''])
    (OUT/'补充图图注_英文及中文.md').write_text('\n'.join(captions)+'\n',encoding='utf-8')
    # One reproducible notebook cell per figure; styling is directly editable.
    cells=[]
    def cell(kind,source):
        d={'cell_type':kind,'id':f'cell{len(cells):03d}','metadata':{},'source':source}
        if kind=='code':d.update(execution_count=None,outputs=[])
        cells.append(d)
    cell('markdown','# Four-well supplementary figures\nPaper-1-style plotting; one code cell per figure. No raw data are uploaded.')
    cell('code',"from pathlib import Path\nimport sys\nproject = Path(r'"+str(ROOT)+"')\nsys.path.insert(0, str(project/'src'))\nimport paper2_plot_four_well_supplements_20261101 as plots\nimport matplotlib.pyplot as plt\nfrom IPython.display import display, Image\n# Edit palette and typography here before regenerating figures.\nplt.rcParams.update(plots.STYLE)\nplots.COL")
    for i,(f,(name,en,cn)) in enumerate(zip(funcs,CAPTIONS),1):
        cell('markdown',f'## Figure S{i}\n{en}\n\n{cn}')
        cell('code',f"plots.{f.__name__}()\ndisplay(Image(filename=str(plots.OUT/'figures/{name}.png'), width=1000))")
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'}},'cells':cells}
    notebook=ROOT/'notebooks/Paper2_supplementary_figures.ipynb'
    notebook.parent.mkdir(parents=True,exist_ok=True)
    notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'绘图风格说明.md').write_text('参考论文1投稿原稿Fig.1、Fig.2、Fig.3和Fig.6：白底、Times New Roman、细轴线、浅网格、蓝青橙紫配色、多面板加粗标题、逐井散点和敏感性曲线。\n\n本研究样本较少，使用真实散点，不复制27,516样本的六边形密度图；黑色短线、范围线和重复训练组合的含义均另行标注，未加入显著性星号。\n\n所有图导出600dpi PNG、PDF和SVG，源数据为本目录CSV；Notebook每图一格。论文1原图仅作内部风格参考，不进入交付包。\n',encoding='utf-8')


def run():
    sys.stdout.reconfigure(encoding='utf-8')
    for f in [fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8]:f();print('PLOTTED',f.__name__,flush=True)
    write_metadata()


if __name__=='__main__':run()
