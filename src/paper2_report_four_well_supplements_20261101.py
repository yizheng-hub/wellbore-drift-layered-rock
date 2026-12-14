"""Independent Word/Markdown report for the completed supplementary study."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/knowledge_discovery/four_well_supplementary_experiments_20261101'
sys.path.insert(0,str(ROOT/'output/knowledge_discovery/four_well_three_interval_figures_20261101/_deps'))
import paper2_plot_four_well_supplements_20261101 as plots
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def three_line(doc,headers,rows,widths,size=9.5):
    t=doc.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for c,w in zip(t.columns,widths):c.width=Cm(w)
    pr=t._tbl.tblPr;bd=OxmlElement('w:tblBorders')
    for side in ['top','bottom','left','right','insideH','insideV']:
        b=OxmlElement('w:'+side);b.set(qn('w:val'),'nil');bd.append(b)
    pr.append(bd)
    for i,h in enumerate(headers):t.rows[0].cells[i].text=h
    for row in rows:
        for c,v in zip(t.add_row().cells,row):c.text=str(v)
    for i,row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if i==0:row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for j,c in enumerate(row.cells):
            c.width=Cm(widths[j]);c.vertical_alignment=WD_ALIGN_VERTICAL.CENTER
            bs=OxmlElement('w:tcBorders')
            for side in ['top','bottom','left','right']:
                b=OxmlElement('w:'+side);b.set(qn('w:val'),'nil')
                if side=='top' and i==0 or side=='bottom' and i in [0,len(t.rows)-1]:
                    b.set(qn('w:val'),'single');b.set(qn('w:sz'),'10' if side=='top' or i==len(t.rows)-1 else '5');b.set(qn('w:color'),'000000')
                bs.append(b)
            c._tc.get_or_add_tcPr().append(bs)
            for p in c.paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing=1.;p.paragraph_format.space_after=Pt(3)
                for r in p.runs:r.font.size=Pt(size);r.bold=i==0
    return t


def run():
    sys.stdout.reconfigure(encoding='utf-8')
    nat=plots.read('自然段直接验证指标_等井权.csv');train=plots.read('训练规模等井权指标.csv');sens=plots.read('输入敏感性汇总.csv')
    stability=plots.load('固定结构系数稳定性.json');corr=plots.read('倾角关系描述相关与删井敏感性_脱敏.csv')
    sensitivity=[]
    for seg in plots.SEG:
        row={'segment':seg}
        for field in ['dip','azimuth','WOB']:
            vv=[r['vector_RMSE_m'] for r in sens if r['segment']==seg and r['model']=='training_selected' and (r['field']==field or r['scenario']=='base')]
            row[field+'_min']=min(vv);row[field+'_max']=max(vv)
        sensitivity.append(row)
    import csv
    with (OUT/'输入敏感性范围.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sensitivity[0]));w.writeheader();w.writerows(sensitivity)
    doc=Document();sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.65);sec.bottom_margin=Cm(1.65);sec.left_margin=Cm(2.0);sec.right_margin=Cm(2.0)
    for name,size in [('Normal',10.5),('Title',17),('Heading 1',14),('Caption',10)]:
        st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
        fonts=st._element.get_or_add_rPr().get_or_add_rFonts()
        for k in list(fonts.attrib):
            if 'theme' in k.lower():del fonts.attrib[k]
        fonts.set(qn('w:ascii'),'Times New Roman');fonts.set(qn('w:hAnsi'),'Times New Roman');fonts.set(qn('w:eastAsia'),'宋体')
        st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.1
        st.paragraph_format.keep_with_next=name in ['Title','Heading 1']
    doc.styles['Title'].font.bold=True;doc.styles['Heading 1'].font.bold=True;doc.styles['Caption'].font.bold=False
    for b in list(doc.styles.element.iter(qn('w:pBdr'))):b.getparent().remove(b)
    ft=sec.footer.paragraphs[0];ft.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');ft._p.append(field)
    def p(text,style=None):
        after=len(doc.element.body)>1 and doc.element.body[-2].tag==qn('w:tbl')
        q=doc.add_paragraph(text,style)
        if after:q.paragraph_format.space_before=Pt(4)
        return q
    def cap(text):
        q=p(text,'Caption');q.paragraph_format.keep_with_next=True;q.runs[0].bold=True
    doc.add_paragraph('Supplementary experiments for four wells','Title')
    p('四井三段研究的补充实验与图表')
    p('The study retains four physical wells and 19 natural calibration sections (5454.42 m). Complete net-displacement labels are available for 4, 3 and 3 wells for WH–T, WH–S and T–S. Natural-section tests are secondary checks using each section’s actual length and initial tangent. The main complete-interval forecasts still start from the assumed vertical wellhead and include recorded operating effects.')
    p('本轮保持4井、19个自然定标段及完整三段主验证。自然段补充验证使用各段实际长度和已知起始姿态，不裁成30 m窗口；完整三段仍从假设竖直的井口一次积分。原论文1、论文2文件与主实验指标均未修改。')
    cap('Table S1  Natural section endpoint validation with equal well weights')
    kinds=['gao_natural','eta_natural','normal_strike_natural','normal_vertical_natural','training_selected']
    rows=[]
    for k in kinds:
        r=next(r for r in nat if r['model']==k)
        rows.append([plots.NAME[k],f"{r['distance_MAE_m']:.3f}",f"{r['distance_RMSE_m']:.3f}",f"{r['azimuth_MAE_deg']:.2f}",f"{r['vector_RMSE_m']:.3f}"])
    three_line(doc,['Model','Distance\nMAE (m)','Distance\nRMSE (m)','Azimuth\nMAE (°)','Vector\nRMSE (m)'],rows,[5.3,2.9,3.0,2.8,3.0])
    p('Natural-section distance and vector errors decrease for the training-selected procedure, while angular MAE increases. Coefficient signs agree across the four overlapping leave-well-out fits. Adding a third training well slightly reduces upper-interval vector error for the fixed normal–strike formula, while the lower interval shows little change.')
    p('自然段的距离和向量误差改善，方位误差未同步改善。固定法向—走向式的4折系数符号一致；增加第3口定标井使上部向量误差略降，下部基本不变。')
    cap('Table S2  Training well sensitivity for complete interval vector RMSE')
    trows=[]
    for model in ['gao_natural','normal_strike_natural']:
        for seg in plots.SEG:
            vals=[next(r['vector_RMSE_m'] for r in train if r['model']==model and r['segment']==seg and r['training_wells']==n) for n in [2,3]]
            trows.append([plots.NAME[model],plots.SLABEL[seg],f'{vals[0]:.2f}',f'{vals[1]:.2f}'])
    three_line(doc,['Model','Response','2 training\nwells (m)','3 training\nwells (m)'],trows,[6.3,2.8,3.95,3.95])
    p('All two-well combinations are averaged inside each held-out well before the cross-well summary. Combinations and overlapping responses do not increase the number of independent wells. Sensitivity scenarios are fixed stress tests, not confidence intervals or a basis for changing measured geology.')
    findings=[
      ('The natural-section discovery-procedure vector RMSE is 3.525 m, compared with 4.614 m for the Gao-derived reference. Angular MAE is 35.87° versus 31.61°. The difference between distance and direction gains is visible in the scatter and ECDF panels.',
       '发现流程自然段向量RMSE为3.525 m，高德利为4.614 m；方位MAE为35.87°和31.61°。距离与方向改善并不同步。'),
      ('The normal–strike term improves natural-section vector error relative to the normal-only term. Its advantage is not uniform across complete intervals. The selected procedure and fixed final structure remain separate comparisons.',
       '增加走向项后，自然段向量误差较单法向项下降；完整三段中的优势不一致。训练内选式流程和固定最终结构分别评价。'),
      (f"The fixed normal–strike coefficients have positive normal and negative strike signs in all four folds. Their magnitudes vary: normal {stability['eta_n_per_m']['minimum']:.6f} to {stability['eta_n_per_m']['maximum']:.6f} m⁻¹; strike {stability['eta_s_per_m']['minimum']:.6f} to {stability['eta_s_per_m']['maximum']:.6f} m⁻¹.",
       '4折固定法向—走向系数均为法向正、走向负，但幅值存在变化。这是当前重叠训练折中的稳定性描述。'),
      ('W02 accounts for 98.68% of the procedure’s WH–S vector SSE and 97.72% of its T–S SSE. All wells remain in the primary results. This concentration explains why aggregate deep-interval RMSE is dominated by that well, while other wells can still have large angular errors.',
       'W02占发现流程WH–S、T–S向量平方误差的98.68%和97.72%。主结果保留全部井；其他井仍可能有较大方向误差。'),
      ('For the fixed normal–strike formula, vector RMSE changes from 22.71 to 21.91 m in WH–T, 193.64 to 192.83 m in WH–S, and 199.83 to 199.84 m in T–S when training wells increase from two to three. Deep-interval improvement is not monotonic across models.',
       '固定法向—走向式从两井到三井定标时，上部向量RMSE由22.71降至21.91 m；下部由199.83变为199.84 m，基本不变。'),
      ('At fixed coefficients, the procedure’s WH–T vector RMSE ranges from 18.12 to 29.40 m across dip offsets of ±1°. Its corresponding ranges are 22.54–24.77 m for ±10° azimuth offsets and 21.60–25.19 m for ±20% observed WOB. These values characterize sensitivity, not improved measurement choices.',
       '固定系数下，倾角±1°情景的上部向量RMSE为18.12—29.40 m；倾向±10°为22.54—24.77 m，实测WOB±20%为21.60—25.19 m。这些范围描述敏感性，不据此修改实测产状。'),
      ('The same dip can lead to different inclination and turning responses as relative azimuth changes. The displayed conditional surfaces use I = 0.56° and WOB = 60 kN, with observed geometry shown explicitly. The coefficients remain effective regional curvature parameters.',
       '相同倾角下，曲率响应随相对方位变化。图示条件为I=0.56°、WOB=60 kN，并标出实际几何支持。系数仍为区域有效曲率参数。'),
      ('Pooled dip correlations are −0.077 for drift intensity and −0.168 for geometric-residual intensity. These four-well data do not show a simple monotonic increase with dip. Each source layer has two or three supporting wells. Recorded intervention and unknown-operation coverage are reported separately from natural-section statistics.',
       '倾角与漂移强度、几何残差强度的描述相关为−0.077和−0.168；本组数据没有呈现简单随倾角增大的单调关系。每类层位由2—3井支持，完整区间作业条件单独展示。')]
    for i,((name,en,cn),(finding,translation)) in enumerate(zip(plots.CAPTIONS,findings),1):
        doc.add_page_break();doc.add_heading(f'Figure S{i}',level=1)
        q=p('');q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.keep_with_next=True
        q.add_run().add_picture(str(OUT/'figures'/f'{name}.png'),width=Cm(16.9))
        p(f'Fig. S{i}. '+en,'Caption');p(cn)
        p(finding);p(translation)
    doc.core_properties.author='';doc.core_properties.last_modified_by='';doc.core_properties.title='Supplementary experiments for four wells'
    path=OUT/'Paper2_补充实验结果与图表.docx';doc.save(path)
    # A concise bilingual narrative and complete figure index outside the manuscript.
    lines=['# 四井三段补充实验完成报告','',
      '保持4井、19个自然定标段、5454.42m，以及完整三段4/3/3井验证。8组补充结果已完成，原稿和主实验未改动，无新增API请求。',
      '参考论文1投稿原稿Fig.1—6的实验绘图风格；所有新图用本研究数据独立绘制，论文1原图未纳入交付。','',
      '## 完成的项目','',
      '自然段留井验证；公式项消融；系数与结构稳定性；误差分解及单井贡献；训练规模敏感性；产状/WOB敏感性；公式响应面；地层和作业条件分析。','',
      '## 结果概述','']
    for i,(finding,translation) in enumerate(findings,1):lines.extend([f'### {i}',finding,'',translation,''])
    lines+=['## 论文插入建议','',
      '- 主文优先放S1自然段直接验证、S2公式项消融、S4误差来源，并保留已有完整三段主对比。',
      '- S3系数与S7响应面用于区域规律解释。',
      '- S5、S6作为稳健性分析；S8作为地层与工程条件补充。可按版面将部分图放补充材料。',
      '- 自然段与完整实际区间为不同预测任务，不能跨任务计算精度提升百分比。',
      '- 系数符号一致、候选频率和响应面属于当前模型的解释证据；不等于独立测得的岩石各向异性或BHA受力。',
      '- 本轮未引入旧10井的Gemini候选或成绩，不据此新增LLM独立增益声明。','',
      '## 文件','',
      'figures目录为8图的600dpi PNG、PDF、SVG；CSV保留所有逐井预测、扰动和汇总；Notebook每图一格。独立Word附件含英文和中文图注、结果说明。']
    (OUT/'补充实验完成报告_英文及中文.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path,flush=True)


if __name__=='__main__':run()
