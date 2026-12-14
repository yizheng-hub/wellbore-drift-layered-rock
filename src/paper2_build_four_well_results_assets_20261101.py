"""Publication figures, three-line Word tables and the full-data display formula.

All plotted metrics come from frozen out-of-well predictions. The regional
display formula is refitted separately and is never assigned those OOF scores.
"""
from __future__ import annotations

from collections import Counter
import csv
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/four_well_three_interval_figures_20261101'
SRC=ROOT/'output/knowledge_discovery/four_well_three_interval_restore_20261101'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(OUT/'_deps'))
sys.path.insert(0,str(ROOT/'src'))
os.environ['MPLCONFIGDIR']=str(OUT/'_mplconfig')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree
from latex2mathml.converter import convert as mathml
import paper2_restore_four_wells_three_intervals_20261101 as experiment

SEG=['0_to_T','0_to_S','T_to_S']
SLABEL={'0_to_T':'WH–T','0_to_S':'WH–S','T_to_S':'T–S'}
LONG={'0_to_T':'Wellhead to Triassic base','0_to_S':'Wellhead to Silurian base','T_to_S':'Triassic to Silurian base'}
IDS=['W01','W02','W06','W51']
MODELS=['gao_natural','training_selected','normal_strike_natural']
MLABEL={'gao_natural':'Gao-derived reference','training_selected':'Training-selected procedure','normal_strike_natural':'Fixed normal–strike structure'}
COLORS={'gao_natural':'#4D637A','training_selected':'#16817A','normal_strike_natural':'#C28645'}
MPL_STYLE={'font.family':'Times New Roman','font.size':11,'axes.labelsize':11,'axes.titlesize':11,
    'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.linewidth':.7,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','mathtext.fontset':'stix','savefig.facecolor':'white'}
plt.rcParams.update(MPL_STYLE)


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def table_csv(name,rows):
    p=OUT/'tables'/name;p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def datasets():
    rows=read(SRC/'含训练内选择的逐井预测_脱敏.csv')
    numeric=['true_E_m','true_N_m','pred_E_m','pred_N_m','true_distance_m','pred_distance_m',
        'true_azimuth_deg','pred_azimuth_deg','distance_error_m','angular_abs_error_deg','vector_error_m','cosine_loss']
    for r in rows:
        for k in numeric:r[k]=float(r[k]) if r[k] else None
    summary=read(SRC/'固定4井三段最终对比.csv')
    for r in summary:
        for k in list(r):
            if k not in ['scope','segment','model']:r[k]=float(r[k]) if r[k] else None
    sections=load(SRC/'internal/验证自然段与独立输入.json')
    ids=load(experiment.base.SCREEN/'internal/井号脱敏映射.json')
    support=[];labels=read(SRC/'完整三段标签_脱敏.csv')
    for code in IDS:
        ss=[s for s in sections if ids[s['well']]==code]
        ll=[r for r in labels if r['well_code']==code]
        T=float(next(r['end_MD_m'] for r in ll if r['segment']=='0_to_T'))
        S=next((float(r['end_MD_m']) for r in ll if r['segment']=='0_to_S'),None)
        support.append({'well_code':code,'natural_sections':len(ss),'natural_length_m':sum(s['length_m'] for s in ss),
            'T_base_MD_m':T,'S_base_MD_m':S,'full_responses':len(ll)})
    table_csv('Table1_well_support.csv',support)
    return rows,summary,sections,ids,support


def choose_and_refit(sections,ids):
    edges=load(SRC/'internal/训练曲率观测.json')
    chosen,trials=experiment.select(edges,sections,experiment.WELLS)
    fitted=experiment.fit(chosen,edges,sections,experiment.WELLS)
    assert chosen=='normal_strike_natural'
    selected=load(SRC/'训练内结构选择与系数_脱敏.json')
    folds=[]
    for r in selected:
        q=r['coefficients']
        folds.append({'held_out_well':r['test_well_code'],'selected_structure':r['selected_structure'],
            'eta_n_per_m':q['eta_n_per_m'],'eta_s_per_m':q.get('eta_s_per_m',0.),'eta_v_per_m':q.get('eta_v_per_m',0.)})
    table_csv('Table4_cross_validated_coefficients.csv',folds)
    final={k:v for k,v in fitted.items() if k!='training_wells'}
    payload={'role':'full-four-well refit for regional formula display; not the source of validation metrics',
        'selected_structure':chosen,'training_well_codes':IDS,'natural_sections':19,'natural_length_m':5454.41918367347,
        'curvature_observations':len(edges),'coefficients':final,
        'full_training_leave_well_out_selection':trials,
        'selection_target':'natural-section endpoint vector error; no complete-interval labels used',
        'W0_kN':100.,'coordinate_order':['E','N','down'],'azimuth':'clockwise from source-defined north',
        'final_formula':'dt/dell=(W/W0)[eta_n*c_n*(n-c_n*t)+eta_s*c_s*(s-c_s*t)], dr/dell=t',
        'n':'(-sin(delta)sin(phi), -sin(delta)cos(phi), cos(delta))',
        's':'(cos(phi), -sin(phi), 0)','phi':'down-dip azimuth',
        'missing_geology':'no geological source above first known interface; carry model tangent',
        'initial_condition':'r(0)=0, t(0)=(0,0,1)','reset_at_actual_T_or_S':False}
    dump('formula/Final_regional_formula.json',payload)
    table_csv('Table5_full_data_formula_selection.csv',[{'candidate':r['candidate'],
        'natural_LOO_endpoint_error_m':r['inner_mean_natural_endpoint_error_m'],
        'selected':r['candidate']==chosen} for r in trials])
    return payload,folds


def savefig(fig,name):
    p=OUT/'figures';p.mkdir(exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(p/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)


def figure1(sections,ids,support):
    fig=plt.figure(figsize=(8.3,3.75))
    gs=fig.add_gridspec(1,2,width_ratios=[3.5,1.35],wspace=.25)
    ax=fig.add_subplot(gs[0]);bx=fig.add_subplot(gs[1])
    for i,code in enumerate(IDS):
        q=next(r for r in support if r['well_code']==code)
        end=q['S_base_MD_m'] or q['T_base_MD_m']
        ax.plot([0,end],[i,i],color='#D9DFE4',lw=13,zorder=0,solid_capstyle='butt')
        for s in sections:
            if ids[s['well']]!=code:continue
            ax.broken_barh([(s['start_MD_m'],s['length_m'])],(i-.14,.28),facecolors='#16817A',edgecolors='white',lw=.5,zorder=3)
        ax.scatter(q['T_base_MD_m'],i+.25,marker='v',s=40,c='#C28645',zorder=4)
        if q['S_base_MD_m'] is not None:ax.scatter(q['S_base_MD_m'],i+.25,marker='s',s=27,c='#4D637A',zorder=4)
    ax.set(yticks=range(4),yticklabels=IDS,xlim=(0,7100),ylim=(3.6,-.65),xlabel='Measured depth (m)')
    ax.set_xticks([0,1500,3000,4500,6000]);ax.grid(axis='x',lw=.5,color='#E6E9EC');ax.set_axisbelow(True)
    ax.set_title('(a) Retained natural sections and interval endpoints',loc='left',pad=13)
    ax.legend(handles=[Patch(fc='#16817A',label='Natural calibration section'),
        Line2D([],[],ls='',marker='v',color='#C28645',label='Triassic base'),
        Line2D([],[],ls='',marker='s',color='#4D637A',label='Silurian base')],
        loc='upper center',bbox_to_anchor=(.54,-.23),ncol=2,frameon=False,fontsize=9)
    for i,code in enumerate(IDS):
        for j,seg in enumerate(SEG):
            ok=code!='W51' or seg=='0_to_T'
            bx.add_patch(Rectangle((j-.43,i-.25),.86,.5,fc='#D9EAE6' if ok else '#F0F1F2',ec='white',lw=1))
            bx.text(j,i,'●' if ok else 'NA',ha='center',va='center',fontsize=11 if ok else 9,color='#16817A' if ok else '#7A8288')
    bx.set(xlim=(-.6,2.6),ylim=(3.6,-.65),xticks=range(3),xticklabels=['WH–T\n(n = 4)','WH–S\n(n = 3)','T–S\n(n = 3)'],yticks=[])
    bx.tick_params(axis='x',length=0,pad=10);bx.spines[['left','bottom']].set_visible(False)
    bx.set_title('(b) Complete responses',loc='left',pad=13)
    fig.subplots_adjust(bottom=.26,top=.85)
    savefig(fig,'Fig1_data_and_response_support')
    table_csv('Fig1_calibration_sections.csv',[{'well_code':ids[s['well']],'start_MD_m':s['start_MD_m'],
        'end_MD_m':s['end_MD_m'],'length_m':s['length_m']} for s in sections])


def figure2(summary):
    fig,axs=plt.subplots(1,3,figsize=(8.6,3.55))
    keys=['distance_MAE_m','distance_RMSE_m','vector_RMSE_m']
    titles=['(a) Distance MAE','(b) Distance RMSE','(c) Vector RMSE']
    plotrows=[]
    for ax,key,title in zip(axs,keys,titles):
        for j,model in enumerate(MODELS):
            vals=[next(r[key] for r in summary if r['scope']=='all_available' and r['segment']==seg and r['model']==model) for seg in SEG]
            x=np.arange(3)+(j-1)*.235
            bars=ax.bar(x,vals,width=.215,color=COLORS[model],edgecolor='#34404B',lw=.35,hatch=['','///','..'][j],zorder=3)
            for b,v in zip(bars,vals):
                ax.text(b.get_x()+b.get_width()/2,v+3,f'{v:.1f}',ha='center',va='bottom',fontsize=8.1,rotation=90)
            for seg,v in zip(SEG,vals):plotrows.append({'metric':key,'segment':seg,'model':model,'value':v})
        ax.set_xticks(range(3),['WH–T\n(n = 4)','WH–S\n(n = 3)','T–S\n(n = 3)'])
        ax.set_ylim(0,238 if key=='vector_RMSE_m' else 225)
        ax.set_ylabel('Error (m)');ax.set_title(title,loc='left',pad=12)
        ax.grid(axis='y',color='#E8EBED',lw=.55);ax.set_axisbelow(True)
    fig.legend(handles=[Patch(fc=COLORS[m],ec='#34404B',lw=.4,hatch=['','///','..'][i],label=MLABEL[m]) for i,m in enumerate(MODELS)],
        loc='upper center',bbox_to_anchor=(.51,1.015),ncol=3,frameon=False,fontsize=9.5)
    fig.subplots_adjust(top=.78,bottom=.19,wspace=.38)
    savefig(fig,'Fig2_complete_interval_error_comparison')
    table_csv('Fig2_metric_values.csv',plotrows)


def figure3(rows):
    fig,axs=plt.subplots(2,3,figsize=(8.6,5.5))
    plotted=[]
    for col,seg in enumerate(SEG):
        codes=IDS if seg=='0_to_T' else IDS[:3]
        for row,key in enumerate(['vector_error_m','angular_abs_error_deg']):
            ax=axs[row,col];vals=[]
            for i,code in enumerate(codes):
                pair=[]
                for j,model in enumerate(MODELS[:2]):
                    r=next(r for r in rows if r['model']==model and r['segment']==seg and r['well_code']==code)
                    value=r[key];plotted.append({'segment':seg,'well_code':code,'model':model,'metric':key,'value':value})
                    if value is None:
                        ax.text(.98,i-.1,'undefined',transform=ax.get_yaxis_transform(),ha='right',va='center',color=COLORS[model],fontsize=8.5,
                            bbox={'fc':'white','ec':'none','pad':.1})
                    else:
                        ax.scatter(value,i+(-.1 if j==0 else .1),c=COLORS[model],s=31,marker='o' if j==0 else 'D',zorder=3)
                        vals.append(value);pair.append((value,i+(-.1 if j==0 else .1)))
                if len(pair)==2:ax.plot([p[0] for p in pair],[p[1] for p in pair],color='#B5BEC4',lw=.9,zorder=1)
            ax.set_yticks(range(len(codes)),codes);ax.set_ylim(len(codes)-.55,-.55)
            ax.set_title(f'({"abcdef"[row*3+col]}) {SLABEL[seg]}',loc='left',pad=8)
            if row==0:ax.set_xlim(0,max(vals)*1.12+2);ax.set_xlabel('Endpoint vector error (m)')
            else:ax.set_xlim(0,185);ax.set_xticks([0,60,120,180]);ax.set_xlabel('Absolute azimuth error (°)')
            ax.grid(axis='x',color='#E8EBED',lw=.55);ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=COLORS[MODELS[0]],label=MLABEL[MODELS[0]]),
        Line2D([],[],ls='',marker='D',color=COLORS[MODELS[1]],label=MLABEL[MODELS[1]])],
        loc='upper center',bbox_to_anchor=(.51,1.0),ncol=2,frameon=False)
    fig.subplots_adjust(top=.87,bottom=.1,hspace=.55,wspace=.38)
    savefig(fig,'Fig3_wellwise_vector_and_direction_errors')
    table_csv('Fig3_wellwise_values.csv',plotted)


def formula_assets(payload):
    en=payload['coefficients']['eta_n_per_m'];es=payload['coefficients']['eta_s_per_m']
    eqs={
        'gao':r'\frac{d\mathbf{t}}{d\ell}=a\,w\frac{h c_n}{1-h c_n^2}(\mathbf{n}-c_n\mathbf{t}),\quad a\geq0',
        'general':r'\frac{d\mathbf{t}}{d\ell}=\eta_n w\mathbf{a}_n+z_s\eta_s w\mathbf{a}_s+z_v\eta_v\mathbf{a}_v',
        'fields':r'\mathbf{a}_j=c_j(\mathbf{e}_j-c_j\mathbf{t}),\quad c_j=\mathbf{e}_j^{\mathsf{T}}\mathbf{t}',
        'switch':r'(z_s,z_v)\in\{(0,0),(1,0),(0,1)\},\quad\eta_v\geq0',
        'final':r'\frac{d\mathbf{t}}{d\ell}=\frac{W}{W_0}\left(\widehat{\eta}_n\mathbf{a}_n+\widehat{\eta}_s\mathbf{a}_s\right)',
        'coefficients':rf'\widehat{{\eta}}_n={en*1e3:.8f}\times10^{{-3}}\,\mathrm{{m}}^{{-1}},\quad\widehat{{\eta}}_s={es*1e3:.8f}\times10^{{-3}}\,\mathrm{{m}}^{{-1}}',
        'normal':r'\mathbf{n}=(-\sin\delta\sin\phi,-\sin\delta\cos\phi,\cos\delta)^{\mathsf T}',
        'strike':r'\mathbf{s}=(\cos\phi,-\sin\phi,0)^{\mathsf T},\quad\mathbf{v}=(0,0,1)^{\mathsf T}',
        'boundary':r'\frac{d\mathbf{r}}{d\ell}=\mathbf{t},\quad\mathbf{r}(0)=\mathbf{0},\quad\mathbf{t}(0)=(0,0,1)^{\mathsf T}',
        'displacement':r'\widehat{\mathbf{d}}_{ab}=\Pi_{EN}\int_{\ell_a}^{\ell_b}\widehat{\mathbf{t}}(\ell)\,d\ell',
        'responses':r'(\ell_a,\ell_b)\in\{(0,\ell_T),(0,\ell_S),(\ell_T,\ell_S)\}',
        'distance':r'\widehat{R}=\sqrt{\widehat{E}^{2}+\widehat{N}^{2}},\quad\widehat{\theta}=\operatorname{atan2}(\widehat{E},\widehat{N})\bmod 2\pi'}
    dump('formula/Word_equation_sources.json',eqs)
    (OUT/'formula/Word_equations_LaTeX.txt').write_text('\n\n'.join(k+'\n'+v for k,v in eqs.items())+'\n',encoding='utf-8')
    fig=plt.figure(figsize=(8.6,2.2));ax=fig.add_axes([0,0,1,1]);ax.axis('off')
    ax.text(.5,.78,r'$\displaystyle\frac{d\mathbf{t}}{d\ell}=\frac{W}{W_0}\left[\eta_n c_n(\mathbf{n}-c_n\mathbf{t})+\eta_s c_s(\mathbf{s}-c_s\mathbf{t})\right]$'.replace(r'\displaystyle',''),ha='center',va='center',fontsize=18)
    ax.text(.5,.36,rf'$\eta_n={en:.8f}\ \mathrm{{m}}^{{-1}},\qquad \eta_s={es:.8f}\ \mathrm{{m}}^{{-1}},\qquad W_0=100\ \mathrm{{kN}}$',ha='center',va='center',fontsize=14)
    ax.text(.5,.06,'Full-data display formula; cross-validation scores describe the discovery procedure.',ha='center',fontsize=10,color='#5C666E')
    savefig(fig,'Final_regional_formula')
    return eqs


CAPTIONS={
 'Fig1':('Natural calibration support and complete-interval response availability. (a) Green bars show the retained same-layer natural sections. Triangles and squares mark the Triassic and Silurian bases. (b) Complete net-displacement labels are available for four wells for WH–T and three wells for WH–S and T–S. WH denotes the wellhead; T and S denote the corresponding formation bases.',
         '自然段定标资料与完整区间响应的可用性。（a）绿色条表示保留的同层自然段，三角形和方形分别标记三叠系底和志留系底。（b）井口至三叠系底有4井标签，另外两段各有3井标签。WH、T和S分别表示井口、三叠系底和志留系底。'),
 'Fig2':('Complete-interval errors from leave-one-well-out validation. The training-selected procedure selects a candidate structure using the training wells. The fixed normal–strike structure is evaluated separately. Bars show distance MAE, distance RMSE and vector RMSE on the same wells within each interval. All predictions are obtained without using the held-out interval endpoint or its internal measured poses.',
         '整井留出验证的完整区间误差。发现流程在训练井内部选择结构；固定法向—走向结构单独评价。同一区间内，各模型采用相同井组，展示距离MAE、距离RMSE及向量RMSE。预测未使用留出区间端点坐标或段内实测姿态。'),
 'Fig3':('Well-wise endpoint vector errors (a–c) and absolute circular azimuth errors (d–f). A missing Gao direction is marked undefined rather than assigned zero angular error. Connecting lines pair the two predictions for the same well. These are individual held-out errors, not uncertainty intervals.',
         '逐井末端向量误差（a—c）与圆周方位绝对误差（d—f）。高德利对照缺少可定义方向时标记为undefined，不记作0°误差。连线对应同一口井的两种预测。这些数值为逐井留出误差，不是不确定性区间。')}


def three_line(doc,headers,rows,widths,font=10):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Cm(w)
    pr=t._tbl.tblPr;b=OxmlElement('w:tblBorders')
    for name in ['top','left','bottom','right','insideH','insideV']:
        v=OxmlElement('w:'+name);v.set(qn('w:val'),'nil');b.append(v)
    pr.append(b)
    for i,h in enumerate(headers):t.rows[0].cells[i].text=h
    for row in rows:
        cc=t.add_row().cells
        for i,v in enumerate(row):cc[i].text=str(v)
    for ir,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        if ir==0:trpr.append(OxmlElement('w:tblHeader'))
        for ic,cell in enumerate(row.cells):
            cell.width=Cm(widths[ic]);cell.vertical_alignment=WD_ALIGN_VERTICAL.CENTER
            cp=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
            for side in ['left','right','top','bottom']:
                v=OxmlElement('w:'+side);v.set(qn('w:val'),'nil')
                if side=='top' and ir==0 or side=='bottom' and ir in [0,len(t.rows)-1]:
                    v.set(qn('w:val'),'single');v.set(qn('w:sz'),'10' if ir==0 and side=='top' or ir==len(t.rows)-1 else '5');v.set(qn('w:color'),'000000')
                borders.append(v)
            cp.append(borders)
            mar=OxmlElement('w:tcMar')
            for side in ['top','bottom','left','right']:
                x=OxmlElement('w:'+side);x.set(qn('w:w'),'65');x.set(qn('w:type'),'dxa');mar.append(x)
            cp.append(mar)
            for p in cell.paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ic==1 and len(headers)>5 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.0
                for r in p.runs:r.font.size=Pt(font);r.bold=ir==0
    return t


def word_doc(payload,folds,support,summary,eqs):
    doc=Document();sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.8);sec.bottom_margin=Cm(1.8);sec.left_margin=Cm(2.1);sec.right_margin=Cm(2.1)
    for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
        st=doc.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        fonts=st._element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):
            if 'theme' in key.lower():del fonts.attrib[key]
        fonts.set(qn('w:ascii'),'Times New Roman');fonts.set(qn('w:hAnsi'),'Times New Roman')
        fonts.set(qn('w:eastAsia'),'宋体')
        st.paragraph_format.keep_with_next=False
    for b in list(doc.styles.element.iter(qn('w:pBdr'))):b.getparent().remove(b)
    doc.styles['Normal'].font.size=Pt(11);doc.styles['Normal'].paragraph_format.line_spacing=1.12
    doc.styles['Normal'].paragraph_format.space_after=Pt(5)
    for name,size in [('Title',17),('Heading 1',14),('Heading 2',12)]:
        st=doc.styles[name];st.font.size=Pt(size);st.font.bold=True;st.paragraph_format.keep_with_next=True
    doc.styles['Caption'].font.size=Pt(10);doc.styles['Caption'].paragraph_format.space_after=Pt(5)
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    xslt=etree.XSLT(etree.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
    def p(text,style=None):
        after_table=doc.element.body[-2].tag==qn('w:tbl') if len(doc.element.body)>1 else False
        result=doc.add_paragraph(text,style)
        if after_table:result.paragraph_format.space_before=Pt(4)
        return result
    def cap(text):
        q=p(text,'Caption');q.paragraph_format.keep_with_next=True;return q
    def fig(name,key,width=16.6):
        q=p('');q.paragraph_format.keep_with_next=True;q.alignment=WD_ALIGN_PARAGRAPH.CENTER
        q.add_run().add_picture(str(OUT/'figures'/f'{name}.png'),width=Cm(width))
        q=p(key+'. '+CAPTIONS[key][0],'Caption');q.paragraph_format.keep_with_next=False
        p(CAPTIONS[key][1])
    def equation(key,num):
        q=p('');q.paragraph_format.space_before=Pt(3);q.paragraph_format.space_after=Pt(7)
        q.paragraph_format.keep_together=True
        q.paragraph_format.tab_stops.add_tab_stop(Cm(8.35),WD_TAB_ALIGNMENT.CENTER)
        q.paragraph_format.tab_stops.add_tab_stop(Cm(16.7),WD_TAB_ALIGNMENT.RIGHT)
        q.add_run('\t');node=xslt(etree.fromstring(mathml(eqs[key]).encode())).getroot()
        for rr in node.xpath('.//m:r',namespaces={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}):
            rp=OxmlElement('w:rPr');fonts=OxmlElement('w:rFonts');fonts.set(qn('w:ascii'),'Cambria Math');fonts.set(qn('w:hAnsi'),'Cambria Math');rp.append(fonts)
            sz=OxmlElement('w:sz');sz.set(qn('w:val'),'22');rp.append(sz);rr.insert(0,rp)
        q._p.append(node);q.add_run('\t('+str(num)+')')
    doc.add_paragraph('Experiments and regional formula for four wells','Title')
    p('四井三段实验图表与区域展示公式')
    p('This file contains publication figures, editable three-line tables and native Word equations. Complete interval labels include actual operating effects. The source manuscript is unchanged.')
    p('本附件提供可插入论文的图、可编辑三线表及原生Word公式。完整三段标签包含实际作业影响，原论文文件未修改。')
    fig('Fig1_data_and_response_support','Fig1')
    cap('Table 1  Calibration support and complete response availability')
    three_line(doc,['Well','Natural\nsections','Natural\nlength (m)','T base\nMD (m)','S base\nMD (m)','Responses'],
        [[r['well_code'],r['natural_sections'],f"{r['natural_length_m']:.2f}",f"{r['T_base_MD_m']:.2f}",
          f"{r['S_base_MD_m']:.2f}" if r['S_base_MD_m'] else 'Unresolved',r['full_responses']] for r in support],
        [1.6,2.25,3.0,3.1,3.1,2.75],10)
    p('T base = Z(P); S base = Z(O3s). Z(S) is the Silurian top. Total natural support: 19 sections and 5454.42 m. NA is a missing label, not zero displacement.')
    doc.add_page_break();doc.add_heading('Complete interval error comparison',level=1)
    fig('Fig2_complete_interval_error_comparison','Fig2')
    cap('Table 2  Complete interval errors on the same held out wells')
    mshort={'gao_natural':'Gao reference','training_selected':'Training-selected procedure','normal_strike_natural':'Fixed normal–strike'}
    table2=[]
    for seg in SEG:
        for model in MODELS:
            r=next(r for r in summary if r['scope']=='all_available' and r['segment']==seg and r['model']==model)
            table2.append({'Interval':SLABEL[seg],'Model':mshort[model],'n':int(r['response_count']),
                'Distance_MAE_m':r['distance_MAE_m'],'Distance_RMSE_m':r['distance_RMSE_m'],
                'Vector_RMSE_m':r['vector_RMSE_m']})
    table_csv('Table2_primary_results.csv',table2)
    three_line(doc,['Interval','Model','n','Distance\nMAE (m)','Distance\nRMSE (m)','Vector\nRMSE (m)'],
        [[r['Interval'],r['Model'],r['n'],*[f'{r[k]:.2f}' for k in ['Distance_MAE_m','Distance_RMSE_m','Vector_RMSE_m']]] for r in table2],
        [1.55,4.4,.65,3.0,3.1,3.1],9.5)
    p('The discovery procedure gives vector RMSE values of 23.23, 189.42 and 198.45 m. The last two differences from the reference are small. The fixed normal–strike model is a separate structural comparison, not the full-data refit evaluated on its training wells.')
    p('发现流程的三段向量RMSE分别为23.23、189.42和198.45 m，后两段与对照差异很小。固定法向—走向模型为单独的结构对照，其成绩同样来自留井预测。')
    doc.add_page_break();doc.add_heading('Vector and direction errors by well',level=1)
    fig('Fig3_wellwise_vector_and_direction_errors','Fig3')
    paired=read(SRC/'方向同有效井对照.csv');paired=[r for r in paired if r['candidate']=='training_selected']
    cap('Table 3  Azimuth errors and their evaluation denominators')
    angle=[]
    for seg in SEG:
        q=next(r for r in paired if r['segment']==seg)
        a=next(r for r in summary if r['scope']=='all_available' and r['segment']==seg and r['model']=='training_selected')
        g=next(r for r in summary if r['scope']=='all_available' and r['segment']==seg and r['model']=='gao_natural')
        angle.append({'Interval':SLABEL[seg],'Gao_defined_n':int(g['angle_defined_count']),'Available_n':int(g['response_count']),
            'Gao_defined_angle_MAE_deg':float(q['Gao_paired_azimuth_MAE_deg']),
            'Procedure_same_wells_angle_MAE_deg':float(q['candidate_paired_azimuth_MAE_deg']),
            'Procedure_all_wells_angle_MAE_deg':a['azimuth_MAE_defined_only_deg']})
    table_csv('Table3_direction_denominators.csv',angle)
    three_line(doc,['Interval','Gao direction\navailable','Gao MAE\nsame wells (°)','Procedure MAE\nsame wells (°)','Procedure MAE\nall wells (°)'],
        [[r['Interval'],f"{r['Gao_defined_n']}/{r['Available_n']}",f"{r['Gao_defined_angle_MAE_deg']:.2f}",
          f"{r['Procedure_same_wells_angle_MAE_deg']:.2f}",f"{r['Procedure_all_wells_angle_MAE_deg']:.2f}"] for r in angle],
        [1.7,2.6,3.9,4.3,3.3],9.5)
    p('Same-well angular comparisons use the two wells with defined Gao predictions. All-well procedure means use 4, 3 and 3 wells. A smaller all-well mean cannot by itself establish a directional gain over a reference computed on a different subset.')
    p('同井方向比较使用高德利预测可定义的2口井；本研究全井方向均值分别使用4、3、3口井。不同分母的角度均值不能直接用于判断方向增益。')
    doc.add_page_break();doc.add_heading('Selected curvature framework',level=1)
    p('The validated method is a training-selected curvature model. It uses one normal term and at most one additional response term. Let ℓ be measured arc length in metres, t the unit borehole tangent, and w = W/W₀ with W₀ = 100 kN.')
    p('The Gao-derived reference uses the transverse-isotropy geometry with an effective force-to-curvature coefficient a (m⁻¹) and a dimensionless anisotropy setting h. The h setting is selected within the natural training wells, and a is fitted to their curvature. This is a regional curvature mapping of the classical direction response (Gao and Liu, 1990).')
    equation('gao',1)
    equation('general',2);equation('fields',3);equation('switch',4)
    p('Here eₙ = n is the bedding normal, eₛ = s is the strike direction, and eᵥ = v is vertical. zₛ and zᵥ select the normal-only, normal–strike or normal–vertical candidate. ηₙ and ηₛ are signed effective coefficients; ηᵥ is nonnegative. Each retained structure has at most two fitted coefficients.')
    equation('normal',5);equation('strike',6)
    p('δ is bedding dip and φ is down-dip azimuth measured clockwise from source-defined north. Angles are converted to radians for calculation. Coordinates are east, north and down. n and s are unit vectors with n·s = 0. The normal and strike directions come from the geological proxy, not the observed endpoint displacement.')
    cap('Table 4  Structures and coefficients in the outer validation folds')
    three_line(doc,['Held out\nwell','Selected structure','ηₙ\n(m⁻¹)','ηₛ\n(m⁻¹)','ηᵥ\n(m⁻¹)'],
        [[r['held_out_well'],'Normal–strike' if r['selected_structure']=='normal_strike_natural' else 'Normal–vertical',
          f"{r['eta_n_per_m']:.7f}",f"{r['eta_s_per_m']:.7f}",f"{r['eta_v_per_m']:.7f}"] for r in folds],
        [2.0,4.6,3.2,3.3,2.8],10)
    p('候选结构和系数仅由训练自然段确定。3折选中法向—走向，1折选中法向—竖直回正，因此交叉验证检验的是发现流程。上述方向项为有效曲率候选，不是实测岩石各向异性参数或完整BHA受力模型。')
    doc.add_page_break();doc.add_heading('Final regional display formula',level=1)
    p('The same selection rule is applied to all four natural-calibration wells. It selects the normal–strike structure. Refitting its coefficients on all 292 curvature observations gives the following regional expression.')
    equation('final',7);equation('coefficients',8)
    equation('boundary',9);equation('displacement',10);equation('responses',11);equation('distance',12)
    p('ΠEN retains the east and north components. ℓT and ℓS are the measured depths of the Triassic and Silurian bases. All three displacements come from a single predicted trajectory from the wellhead. Observed T/S coordinates or poses do not reset the integration. Azimuth is undefined when the predicted horizontal distance is below 0.01 m.')
    p('Unknown shallow geology has no geological curvature source; the model carries its own tangent. WOB uses the documented interval profile, with the training-natural median used for missing or conflicting values. These are the same rules used in validation.')
    p('最终展示公式由全部4井自然段重新选式和拟合得到：法向系数为正，走向系数为负。其含义是两个方向场在当前数据条件下具有不同的有效响应，不能据此认定走向一定是实测面内各向异性主轴。')
    p('The full-data display coefficients are not the coefficients used in every validation fold. Table 2 reports the held-out discovery procedure and a separate fixed-structure comparison; it does not report in-sample accuracy of this regional refit.')
    p('全数据展示系数与各验证折系数不同。不能将发现流程的三段成绩直接写成这一组固定数值公式的验证成绩。固定法向—走向结构的留井成绩已在Table 2单列。')
    cap('Table 5  Formula selection using all four natural wells')
    trials=payload['full_training_leave_well_out_selection']
    three_line(doc,['Candidate','Natural section LOO\nendpoint error (m)','Selected'],
        [[{'eta_natural':'Single normal response','normal_strike_natural':'Normal–strike','normal_vertical_natural':'Normal–vertical'}[r['candidate']],
          f"{r['inner_mean_natural_endpoint_error_m']:.4f}",'Yes' if r['candidate']==payload['selected_structure'] else 'No'] for r in trials],
        [7.5,6.4,2.0],10)
    p('The selection errors above concern retained natural sections. They are not complete-interval displacement scores.')
    doc.core_properties.title='Experiments and regional formula for four wells'
    doc.core_properties.author='';doc.core_properties.last_modified_by=''
    path=OUT/'Paper2_四井三段实验图表与公式.docx';doc.save(path)
    return path


def manuscript_notes(payload):
    en=payload['coefficients']['eta_n_per_m'];es=payload['coefficients']['eta_s_per_m']
    lines=['# 论文2四井三段实验图表与公式插入说明','',
        '本包单独生成，未修改论文Word。图内全部英文，正文图注附中文核对；井号使用冻结匿名编号。','',
        '## 使用顺序','',
        '1. Fig1放在实验数据与验证设计之后，说明4井19个自然段的定标支持，以及完整三段标签的4/3/3井分母。',
        '2. Fig2放在总体性能对比之后，配Table2；同时呈现高德利、训练内选式流程及固定最终结构。',
        '3. Fig3放在逐井结果与方向分析部分，配Table3，明确零位移预测的方位无定义。',
        '4. 最终公式放在结果中的区域表达式小节。Word附件公式为可编辑OMML，formula目录另有Word可粘贴LaTeX。','',
        '## 最终区域表达式','',
        r'\[\frac{d\mathbf t}{d\ell}=\frac{W}{100\,\mathrm{kN}}\{\widehat\eta_n c_n(\mathbf n-c_n\mathbf t)+\widehat\eta_s c_s(\mathbf s-c_s\mathbf t)\}\]',
        '',f'ηₙ = {en:.12g} m⁻¹；ηₛ = {es:.12g} m⁻¹。',
        '全数据按自然段留井误差选中法向—走向结构后重新定标；ηᵥ=0。主文建议保留6位有效数字，计算时保留JSON全精度。',
        '交叉验证检验的是训练内结构选择流程。3折法向—走向、1折法向—竖直；展示式是全数据重拟合，不能将两者成绩混写。固定法向—走向结构的留井对比已在主表与图中单列。','',
        '## 可直接使用的英文结果概述','',
        'Four wells supplied 19 retained natural sections with a total length of 5454.42 m. Complete net-displacement responses were available for four wells for WH–T and three wells for WH–S and T–S. Coefficients were fitted to natural-section curvature, and candidate structures were selected within the training wells. The held-out complete intervals retained actual operating effects.',
        '', '四口井提供19个保留自然段，总长度5454.42 m。井口至三叠系底有4井完整净位移响应，另外两段各有3井。系数按自然段曲率拟合，候选结构在训练井内部选择；留出完整区间保留实际作业影响。','',
        'The discovery procedure reduced vector RMSE from 31.46 to 23.23 m for WH–T, from 190.13 to 189.42 m for WH–S, and from 198.62 to 198.45 m for T–S. Distance MAE decreased for WH–T and T–S and increased for WH–S. The direction comparison on the same two wells showed lower azimuth error for WH–T and higher errors for the other intervals. Thus, the clearest gain occurred in the upper interval; the differences in the deeper intervals were small.',
        '', '发现流程的三段向量RMSE分别由31.46降至23.23 m、190.13降至189.42 m、198.62降至198.45 m。距离MAE在上部及下部区间下降，在井口至志留系底上升。相同两口有效井的方向比较显示上部误差下降、其余区间上升。因此，上部改善最明确，深部差异很小。','',
        'After selection using all four natural-calibration wells, the normal–strike structure was retained as the regional display formula. Its normal and strike coefficients were 1.015356 × 10⁻³ m⁻¹ and −9.357610 × 10⁻³ m⁻¹. These full-data coefficients describe the regional refit and are reported separately from the fold-specific models used for validation.',
        '', '利用全部4井自然定标资料选式后，保留法向—走向结构作为区域展示公式，法向和走向系数分别为1.015356×10⁻³ m⁻¹和−9.357610×10⁻³ m⁻¹。这组全数据系数用于区域重拟合展示，与验证时各折模型分别报告。','',
        '## 图注','']
    for key,(eng,cn) in CAPTIONS.items():lines +=[key,eng,'',cn,'']
    lines+=['## 文件格式','',
        '- figures：600dpi PNG、可缩放PDF、保留文字的SVG；均由冻结数值绘制。',
        '- tables：可编辑CSV以及每张图的绘制数据。',
        '- formula：全精度最终系数、公式源代码及Word可粘贴LaTeX。',
        '- Paper2_四井三段实验图表与公式.docx：独立5页附件，三线表、原生Word公式、中英文图注。',
        '- 原论文、既有实验、井号映射及原始资料均未修改。本轮没有新增大模型API请求。',
        '- 高德利对照为横观各向同性地层方向结构的区域曲率映射，不是完整钻具受力系统。',
        '- 该包未提供大模型相对于非大模型的独立增益证据，不应仅凭这些图声称新增LLM性能增益。']
    (OUT/'图表与公式插入说明_含英文及中文.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rows,summary,sections,ids,support=datasets()
    payload,folds=choose_and_refit(sections,ids)
    figure1(sections,ids,support);figure2(summary);figure3(rows)
    eqs=formula_assets(payload)
    doc=word_doc(payload,folds,support,summary,eqs)
    manuscript_notes(payload)
    (OUT/'tables/TableS1_all_candidate_results.csv').write_bytes((SRC/'固定4井三段最终对比.csv').read_bytes())
    inputs=[SRC/'固定4井三段最终对比.csv',SRC/'含训练内选择的逐井预测_脱敏.csv',
        SRC/'internal/训练曲率观测.json',SRC/'internal/验证自然段与独立输入.json',Path(__file__)]
    dump('artifact_manifest.json',{'status':'generated_pending_visual_QA',
        'inputs':[{'file':str(p.relative_to(ROOT)),'sha256':digest(p)} for p in inputs],
        'display_formula_not_source_of_validation_metrics':True,'figure_model_names':MLABEL,
        'word_document':doc.name,'main_figure_count':3,'formula_figure_count':1,
        'missing_S_base_labels_retained':True,'manuscript_modified':False,
        'font':'Times New Roman; STIX mathematical glyphs','matplotlib':matplotlib.__version__})
    print('Generated',doc,flush=True)
    print('Final coefficients:',payload['coefficients']['eta_n_per_m'],payload['coefficients']['eta_s_per_m'],flush=True)


if __name__=='__main__':main()
