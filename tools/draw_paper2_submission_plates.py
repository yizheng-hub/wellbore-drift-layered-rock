"""Rebuild the publication plates using the frozen Paper 2 datasets."""
from argparse import ArgumentParser
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.patheffects import withStroke
from matplotlib.text import Text

PROJECT = Path(__file__).resolve().parents[1]

def load(name, folder):
    spec = spec_from_file_location(name, PROJECT / folder / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def finish(fig, base):
    if base.name == "Figure_1":
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.axes[0].get_legend().remove()
        fig.subplots_adjust(bottom=.25)
        fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9)
        fig._suptitle.set_text("Conditional response at 0.56° inclination and 60 kN WOB")
    if base.name == "Figure_S4":
        for im in fig.axes[1].images:
            colors=im.get_cmap()(np.linspace(0,1,256))
            colors[:,:3] = .51+.49*colors[:,:3]
            im.set_cmap(ListedColormap(colors))
        for label in fig.axes[1].texts:
            label.set_color("#000000")
    if base.name == "Figure_S6":
        handles, labels=fig.axes[0].get_legend_handles_labels()
        fig.axes[0].get_legend().remove()
        fig.subplots_adjust(bottom=.235)
        fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False,fontsize=9)
    if base.name == "Figure_S7":
        handles, labels=fig.axes[0].get_legend_handles_labels()
        fig.axes[0].get_legend().remove()
        fig.subplots_adjust(bottom=.135)
        fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False,fontsize=9.5)
    for ax in fig.axes:
        if ax.get_gid() == "no-frame" or not ax.axison or getattr(ax, "_colorbar", None):
            continue
        if ax.has_data() and ax.xaxis.get_visible() and ax.yaxis.get_visible():
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#595959")
                spine.set_linewidth(.55)
            ax.tick_params(axis="both", which="major", length=2.6, width=.55, color="#303030")
            ax.set_axisbelow(True)
    for item in fig.findobj(match=Text):
        if not item.get_text():
            continue
        former = to_rgba(item.get_color())
        item.set_color("#000000")
        if min(former[:3]) > .72:
            item.set_path_effects([withStroke(linewidth=1.8, foreground="white")])
    dlg = dict(facecolor="white", bbox_inches="tight", pad_inches=.08)
    fig.savefig(base.with_suffix(".png"), dpi=600, **dlg)
    fig.savefig(base.with_suffix(".pdf"), **dlg)
    plt.close(fig)

def draw_natural_validation(source, output):
    predictions = source.read(source.SUPPLEMENT, "自然段直接验证逐段预测_脱敏.csv")
    scores = source.read(source.SUPPLEMENT, "自然段逐井指标_脱敏.csv")
    rows = [r for r in predictions if r["model"] == "training_selected"]
    assert len(rows) == 19
    models = (
        ("geometry", "Entry tangent", "#758087", "o"),
        ("gao_natural", "Gao benchmark", source.BLUE, "s"),
        ("training_selected", "Training-selected", source.TEAL, "D"),
        ("normal_strike_natural", "Fixed normal–strike", source.OCHRE, "^"),
    )
    fig = plt.figure(figsize=(7.35, 4.0))
    layout = fig.add_gridspec(2, 2, left=.100, right=.98, top=.91, bottom=.16,
                              width_ratios=(.94, 1.06), height_ratios=(1, 1), wspace=.51, hspace=.57)
    parity = fig.add_subplot(layout[:, 0])
    error = fig.add_subplot(layout[0, 1])
    angles = fig.add_subplot(layout[1, 1])
    parity.set_title("(a) Observed and predicted displacement", loc="left")
    values = [float(r[key]) for r in rows for key in ("true_E_m", "true_N_m", "pred_E_m", "pred_N_m")]
    low, high = min(values), max(values)
    limits = (low-(high-low)*.055, high+(high-low)*.055)
    parity.plot(limits, limits, color="#747d83", lw=.85, ls="--")
    for well in source.WELLS:
        selected = [r for r in rows if r["well_code"] == well]
        color = source.WELL_COLORS[well]
        for component, marker in (("E", "o"), ("N", "^")):
            parity.scatter([float(r[f"true_{component}_m"]) for r in selected],
                           [float(r[f"pred_{component}_m"]) for r in selected], s=27,
                           marker=marker, facecolor=color if component=="E" else "white",
                           edgecolor=color, lw=.9, zorder=3)
    parity.set(xlabel="Observed component (m)", ylabel="Predicted component (m)", xlim=limits, ylim=limits)
    parity.set_aspect("equal", adjustable="box")
    parity.xaxis.set_major_locator(MaxNLocator(5))
    parity.yaxis.set_major_locator(MaxNLocator(5))
    parity.grid(color="#e3e6e7", lw=.5)
    parity.legend(handles=[
        Line2D([], [], marker="o", ls="", color="#444", label="East"),
        Line2D([], [], marker="^", ls="", mfc="white", mec="#444", label="North"),
    ], frameon=False, fontsize=8.8, loc="upper left", handletextpad=.22)
    error.set_title("(b) Where endpoint error falls",loc="left")
    reference=np.array([float(next(r["vector_RMSE_m"] for r in scores
                             if r["model"]=="gao_natural" and r["well_code"]==w)) for w in source.WELLS])
    selected=np.array([float(next(r["vector_RMSE_m"] for r in scores
                            if r["model"]=="training_selected" and r["well_code"]==w)) for w in source.WELLS])
    delta=reference**2-selected**2
    for i,(w,value) in enumerate(zip(source.WELLS,delta)):
        color=source.TEAL if value>0 else source.OCHRE
        error.barh(i,value,color=color,height=.45,zorder=2)
        error.text(value+(.6 if value>=0 else -.6),i,f"{value:+.2f}" if abs(value)<.1 else f"{value:+.1f}",va="center",
                   ha="left" if value>=0 else "right",fontsize=8.7)
    lim=(min(-8,1.45*delta.min()-1),max(5,1.23*delta.max()))
    error.set(yticks=range(4),yticklabels=source.WELLS,ylim=(3.53,-.53),xlim=lim,
              xlabel="Reduction in squared error vs Gao (m²)")
    error.axvline(0,color="#79868b",lw=.7)
    error.grid(axis="x",color="#e3e6e7",lw=.5)
    angles.set_title("(c) Directional error across sections",loc="left")
    for i,(model,label,color,_) in enumerate(models):
        rr=sorted((r for r in predictions if r["model"]==model and r["angular_abs_error_deg"]!=""),
                  key=lambda r:float(r["angular_abs_error_deg"]))
        vals=[float(r["angular_abs_error_deg"]) for r in rr]
        weights=[25/sum(q["well_code"]==r["well_code"] for q in rr) for r in rr]
        np.testing.assert_allclose(sum(weights),100)
        if i in (1,2):
            angles.step([0,*vals,180],[0,*np.cumsum(weights),100],where="post",
                        color=color,lw=1.55,ls="-" if i==2 else "--",label=label)
    angles.set(xlim=(0,180),xticks=(0,45,90,135,180),ylim=(0,104),yticks=(0,25,50,75,100),
               xlabel="Absolute azimuth error (°)",ylabel="Share of sections (%)")
    angles.grid(color="#e3e6e7",lw=.5)
    angles.legend(loc="lower right",frameon=False,fontsize=8.5,handlelength=1.55)
    fig.legend(handles=[Line2D([],[],ls="",marker="o",color=source.WELL_COLORS[w],label=w)
                        for w in source.WELLS],loc="lower left",bbox_to_anchor=(.094,.039),
               ncol=4,frameon=False,fontsize=8.6,handletextpad=.22,columnspacing=.85)
    finish(fig,output)


def draw_candidate_screen(source, output, control_file=None):
    folder=source.DATA/"research_20261201/directional_memory/internal"
    controls=source.read_json(control_file or folder/"all_layer_one_proposal_exact_controls.json")
    gpt=source.read_json(folder/"all_layer_blind_chatgpt_one_choice.json")["runs"]
    gem_path=source.DATA/"paper2_llm_model_panel_20261205/provider_transport_repair_gemini-3.8-flash.json"
    gem=source.read_json(gem_path)["models"]["gemini-3.8-flash"]["runs"]
    keys=controls["grammar"]
    dip=[k for k in keys if k.endswith("/dip")]
    scores=controls["whole_well"]["scores"]
    best=min(keys,key=lambda k:scores[k][1])
    choices=([r["selected"] for r in gpt],[r["graph"] for r in gem])
    assert len(keys)==8 and len(dip)==4 and choices[0]==choices[1]==[best]*8

    fig=plt.figure(figsize=(7.52,4.32))
    spec=fig.add_gridspec(2,2,left=.135,right=.982,top=.92,bottom=.12,
                         hspace=.82,wspace=.43,height_ratios=(1.0,.88))
    a,b,c,d=[fig.add_subplot(slot) for slot in spec]
    a.set_title("(a) One-choice selection",loc="left",pad=9)
    models=("GPT-6.2 Sol","Gemini 3.8 Flash","Uniform · 8 formulas","Uniform · 4 dip formulas")
    rate=[100*seq.count(best)/len(seq) for seq in choices]+[100/len(keys),100/len(dip)]
    for j,(value,label) in enumerate(zip(rate,("8/8","8/8","12.5%","25%"))):
        a.barh(j,value,.48,color=source.TEAL if j<2 else "#bdc8ce",zorder=2)
        a.text(value-3 if j<2 else value+3,j,label,ha="right" if j<2 else "left",va="center",
               fontsize=8.5,bbox=dict(facecolor="white",edgecolor="none",pad=.8))
    a.axhline(1.5,color="#b8c2c7",lw=.6)
    a.set(xlim=(0,100),xticks=(0,25,50,75,100),ylim=(3.55,-.55),
          yticks=range(4),yticklabels=models,xlabel="Choice frequency or probability (%)")
    a.grid(axis="x",color="#e6eaeb",lw=.55)
    a.tick_params(axis="y",labelsize=8.3)

    b.set_title("(b) Position and azimuth ranks",loc="left",pad=9)
    b.axis("off")
    b.set(xlim=(-.51,1.47),ylim=(7.6,-1.04))
    ranked=[sorted(keys,key=lambda k:scores[k][m]) for m in (0,1)]
    b.text(-.49,-.69,"Endpoint RMSE (m)",fontsize=8.6)
    b.text(1.47,-.69,"Azimuth MAE (°)",ha="right",fontsize=8.6)
    for x,ordering,number in zip((0,1),ranked,(0,1)):
        b.vlines(x,0,7,color="#cbd2d5",lw=.55)
        for j,k in enumerate(ordering):
            b.text(x+(-.12 if x==0 else .12),j,str(j+1),ha="right" if x==0 else "left",
                   va="center",fontsize=8.1,weight="bold" if k==best else "normal")
            if k==best:
                b.text(x+(-.43 if x==0 else .47),j,f"{scores[k][number]:.2f}",
                       ha="left" if x==0 else "right",va="center",fontsize=8.45,weight="bold")
    for k in keys:
        ys=[order.index(k) for order in ranked]
        b.plot((0,1),ys,color=source.TEAL if k==best else "#aab6bc",
               ls="-" if k in dip else "--",lw=2.05 if k==best else .73,
               marker="o",ms=3.15 if k==best else 1.7,zorder=4 if k==best else 2)

    replay_names=("Whole-well","Spatial")
    replay_scores=[controls[k]["scores"] for k in ("whole_well","spatial")]
    c.set_title("(c) Error reduction vs random choice",loc="left")
    c.set(xlim=(4.7,7.55),xticks=(5,5.5,6,6.5,7,7.5),ylim=(1.52,-.64),
          yticks=(0,1),yticklabels=replay_names,xlabel="Reduction vs full-menu random mean (%)")
    for j,replay in enumerate(replay_scores):
        mean=np.mean([replay[k] for k in keys],axis=0)
        gain=100*(1-np.array(replay[best])/mean)
        c.hlines(j,min(gain),max(gain),color="#b7c5ca",lw=1.15,zorder=2)
        for k,(val,color,marker) in enumerate(zip(gain,(source.TEAL,source.BLUE),("o","s"))):
            c.scatter(val,j,s=34,marker=marker,color=color,zorder=3)
            off=.12 if k==0 else -.12
            c.text(val+off,j,f"{val:.1f}%",ha="left" if k==0 else "right",va="center",fontsize=8.25)
    c.grid(axis="x",color="#e6eaec",lw=.52)
    c.legend(handles=(Line2D([],[],marker="o",ls="",color=source.TEAL,label="Endpoint RMSE"),
                      Line2D([],[],marker="s",ls="",color=source.BLUE,label="Azimuth MAE")),
             loc="upper center",frameon=False,ncol=2,handlelength=.8,handletextpad=.26,
             fontsize=7.7,columnspacing=.82,borderpad=.3)

    d.set_title("(d) Lower errors along the dip axis",loc="left")
    shapes=("o","s")
    for j,(name,replay,mk) in enumerate(zip(replay_names,replay_scores,shapes)):
        gains=np.array([np.array(replay[k.removesuffix("/dip")+"/strike"])-replay[k] for k in dip])
        assert np.all(gains>0)
        d.scatter(gains[:,0],gains[:,1],s=35,marker=mk,edgecolors=source.TEAL if j==0 else source.BLUE,
                  facecolors=source.TEAL if j==0 else "white",linewidth=.9,label=name,zorder=3)
    d.set(xlim=(.59,.68),xticks=(.60,.62,.64,.66,.68),ylim=(1.72,2.54),
          yticks=(1.8,2.0,2.2,2.4),xlabel="Endpoint RMSE reduction (m)",ylabel="Azimuth MAE reduction (°)")
    d.text(.595,2.45,"Reciprocal",fontsize=7.65)
    d.text(.632,2.21,"Exponential",fontsize=7.65)
    d.grid(color="#e6eaec",lw=.52)
    d.legend(loc="lower left",frameon=False,ncol=2,fontsize=8.0,handletextpad=.22,columnspacing=.65)
    finish(fig,output)


def draw_interval_transfer(source, output):
    baseline=source.read(source.ORIGINAL,"三段验证指标.csv")
    revised=source.read(source.ORIGINAL,"固定4井三段最终对比.csv")
    records=source.read(source.SUPPLEMENT,"完整三段逐井误差分解_脱敏.csv")
    common,available="complete_triplet_common_wells","all_available"
    def data(scope,seg,model):
        table=baseline if model=="regional_natural" else revised
        return float(next(r["vector_RMSE_m"] for r in table if r["model"]==model and
                          r["scope"]==scope and r["segment"]==seg))
    models=(("gao_natural","Gao benchmark",source.BLUE),
            ("training_selected","Training-selected",source.TEAL),
            ("regional_natural","Regional drift",source.PURPLE))
    fig=plt.figure(figsize=(7.5,4.22))
    spec=fig.add_gridspec(2,2,left=.148,right=.978,top=.87,bottom=.14,
                         width_ratios=(.88,1.12),height_ratios=(1.2,.74),wspace=.36,hspace=.65)
    a,b,c=fig.add_subplot(spec[0,0]),fig.add_subplot(spec[0,1]),fig.add_subplot(spec[1,:])
    a.set_title("(a) Upper-interval cohort comparison",loc="left")
    for model,label,color in models:
        vals=[data(k,"0_to_T",model) for k in (common,available)]
        a.plot((0,1),vals,marker="o",ms=4,ls="--" if model=="regional_natural" else "-",
               color=color,lw=1.4,label=label)
        for x,v in enumerate(vals):
            gap=.077 if x else -.077
            a.text(x+gap,v,f"{v:.1f}",ha="left" if x else "right",va="center",fontsize=8.2)
    a.set(xlim=(-.40,1.41),xticks=(0,1),xticklabels=("Common 3","Available 4"),
          ylim=(17.2,35.1),yticks=(20,25,30,35),ylabel="WH–T vector RMSE (m)")
    a.grid(axis="y",color="#e5e9eb",lw=.52)
    b.set_title("(b) Upper and deeper transfer",loc="left")
    intervals=((common,"0_to_T","WH–T"),(common,"0_to_S","WH–S"),(common,"T_to_S","T–S"))
    for i,(scope,seg,_) in enumerate(intervals):
        ref=data(scope,seg,"gao_natural")
        for j,(model,label,color) in enumerate(models[1:]):
            val=100*(data(scope,seg,model)/ref-1)
            y=i+(-.14 if j==0 else .14)
            b.barh(y,val,height=.23,color=color if j==0 else "#e5deeb",edgecolor=color,
                   lw=.5,hatch=None if j==0 else "//",zorder=2)
            b.text(val+(.6 if val>=0 else -.6),y,f"{val:+.1f}%" if abs(val)>=1 else f"{val:+.2f}%",
                   va="center",ha="left" if val>=0 else "right",fontsize=7.8)
    b.set(xlim=(-49,17.5),xticks=(-40,-20,0),yticks=range(3),yticklabels=[v[2] for v in intervals],
          ylim=(2.55,-.55),xlabel="Vector RMSE change vs Gao (%)")
    b.tick_params(axis="y",labelsize=8.3)
    b.axvline(0,color="#6f797d",lw=.7)
    b.axhline(.5,color="#d1d8da",lw=.6)
    b.grid(axis="x",color="#e5e9eb",lw=.52)
    c.set_title("(c) Which wells contribute the squared error?",loc="left")
    labels=[]
    for i,seg in enumerate(source.SEGMENTS):
        vals={r["well_code"]:float(r["vector_squared_error_m2"]) for r in records
              if r["model"]=="training_selected" and r["segment"]==seg}
        total=sum(vals.values())
        start=0
        for well in source.WELLS:
            if well not in vals: continue
            frac=100*vals[well]/total
            color=tuple(.48+.52*x for x in to_rgba(source.WELL_COLORS[well])[:3])
            c.barh(i,frac,left=start,facecolor=color,height=.57,edgecolor="white",lw=.7)
            if frac>=9:
                c.text(start+frac/2,i,f"{well}  {frac:.0f}%",ha="center",va="center",fontsize=8.5)
            start+=frac
        np.testing.assert_allclose(start,100)
        labels.append(f"{source.SEG_LABEL[seg]} · {len(vals)} wells")
    c.set(xlim=(0,100),xticks=(0,25,50,75,100),yticks=range(3),ylim=(2.52,-.52),
          yticklabels=labels,xlabel="Share of selected-model squared error (%)")
    c.grid(axis="x",color="#e5e9eb",lw=.52)
    handles=[Line2D([],[],color=color,marker="o",ms=3.2,label=label,
                    ls="--" if k=="regional_natural" else "-") for k,label,color in models]
    fig.legend(handles=handles,ncol=3,loc="upper center",bbox_to_anchor=(.57,1.005),
               frameon=False,fontsize=8.5,handlelength=1.52)
    finish(fig,output)


def draw_restart(source, output, replay_file=None):
    replay=source.read_json(replay_file or source.DATA/"triassic_base_restart_replay_20261205/replay.json")
    rows=replay["wells"]
    summary=replay["summary"]
    wells=source.WELLS[:3]
    assert sorted(rows)==list(wells)
    fig=plt.figure(figsize=(7.35,4.10))
    spec=fig.add_gridspec(2,3,left=.088,right=.978,top=.94,bottom=.155,
                         height_ratios=(1.38,.69),wspace=.26,hspace=.47)
    strategies=(("observed","Observed","#000000","*","-"),
                ("continuous","Continuous",source.BLUE,"o","--"),
                ("restart","Restart",source.TEAL,"D","-"))
    def vectors(ax, coords, subset):
        for (kind,label,color,marker,ls),(x,y) in zip(strategies,coords):
            if kind in subset:
                ax.annotate("", xy=(x,y),xytext=(0,0),
                            arrowprops={"arrowstyle":"->","color":color,"linewidth":.82,
                                        "linestyle":ls,"mutation_scale":7},zorder=2)
                ax.scatter(x,y,marker=marker,s=38 if kind=="observed" else 26,
                           facecolors=color if kind!="continuous" else "white",edgecolors=color,
                           linewidths=.7,zorder=4)
    maps=[]
    for i,well in enumerate(wells):
        ax=fig.add_subplot(spec[0,i])
        maps.append(ax)
        coords=np.array([rows[well][f"{kind}_lower_EN_m"] for kind,*_ in strategies])
        xmin,ymin=np.minimum(coords.min(axis=0),0); xmax,ymax=np.maximum(coords.max(axis=0),0)
        span=max(xmax-xmin,ymax-ymin)*1.17
        cx,cy=(xmax+xmin)/2,(ymax+ymin)/2
        ax.set(xlim=(cx-span/2,cx+span/2),ylim=(cy-span/2,cy+span/2),xlabel="East (m)" if i==1 else "")
        if i==0:
            ax.set_ylabel("North (m)")
        ax.set_aspect("equal",adjustable="box")
        ax.set_title(f"({chr(97+i)}) {well}",loc="left")
        ax.grid(color="#e0e5e7",lw=.5)
        ax.axhline(0,color="#bbc6ca",lw=.5,zorder=1)
        ax.axvline(0,color="#bbc6ca",lw=.5,zorder=1)
        vectors(ax,coords,("observed","continuous","restart"))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.canvas.draw()
    sizes=[(ax.get_position().width,ax.get_position().height) for ax in maps]
    np.testing.assert_allclose(sizes,[sizes[0]]*len(maps),atol=1e-10)
    lower=spec[1,:].subgridspec(1,2,wspace=.20)
    metrics=(("vector_error_m","vector_RMSE_m","(d) Change in vector error","RMSE","m"),
             ("azimuth_error_deg","azimuth_MAE_deg","(e) Change in azimuth error","MAE","°"))
    for j,(key,score,title,aggregate,unit) in enumerate(metrics):
        ax=fig.add_subplot(lower[0,j])
        vals=[rows[w]["cases"]["restart"]["lower"][key]-rows[w]["cases"]["continuous"]["lower"][key] for w in wells]
        vals.append(summary["restart_lower"][score]-summary["continuous_lower"][score])
        ax.set_title(title,loc="left")
        for i,v in enumerate(vals):
            if i==3:
                ax.axhspan(2.60,3.45,facecolor="#edf1f3",zorder=0)
            color="#256a61" if v<0 else "#a76131"
            ax.barh(i,v,height=.4,facecolor=tuple(.55+.45*x for x in to_rgba(color)[:3]),
                    edgecolor=color,lw=.6,zorder=2)
            ax.text(v+(.12 if v>=0 else -.12),i,f"{v:+.2f}",va="center",
                    ha="left" if v>=0 else "right",fontsize=8.0)
        ax.axvline(0,color="#4c5559",lw=.75)
        ax.set(yticks=range(4),yticklabels=[*wells,"Pooled"],ylim=(3.47,-.54),
               xlim=(-5.25,5.3),xticks=(-4,-2,0,2,4),xlabel=f"Restart minus continuous ({unit})")
        ax.grid(axis="x",color="#e2e7e8",lw=.54)
        if j==1:
            ax.tick_params(axis="y",labelleft=False)
    fig.legend(handles=[Line2D([],[],ls=ls,marker=mk,ms=5,label=lab,color=c,
                               mfc="white" if k=="continuous" else c)
                        for k,lab,c,mk,ls in strategies],
               loc="lower center",bbox_to_anchor=(.54,-.005),ncol=3,frameon=False,fontsize=8.7,handlelength=1.6)
    finish(fig,output)


def draw_ablation(source, output):
    """Show the matched difference in error for each physical well."""
    models=("eta_natural","normal_strike_natural","normal_vertical_natural","training_selected")
    natural=source.read("自然段逐井指标_脱敏.csv")
    full=source.read("主实验全部候选预测_脱敏.csv")
    fig,axs=plt.subplots(2,2,figsize=(7.32,3.18))
    for i,(ax,task) in enumerate(zip(axs.flat,("natural",*source.SEG))):
        if task=="natural":
            rows,key,title=natural,"vector_RMSE_m","Natural sections"
        else:
            rows=[r for r in full if r["segment"]==task]
            key,title="vector_error_m",source.SLABEL[task]
        scores={(r["model"],r["well_code"]):r[key] for r in rows}
        wells=[w for w in source.IDS if ("gao_natural",w) in scores]
        baseline=np.array([scores["gao_natural",w] for w in wells])
        values=np.array([[scores[k,w] for w in wells] for k in models])
        delta=values-baseline
        pooled=np.sqrt(np.mean(values**2,axis=1))-np.sqrt(np.mean(baseline**2))
        lower,upper=min(0,delta.min()),max(0,delta.max())
        span=upper-lower
        ax.set_gid("no-frame")
        ax.axvline(0,color="#727c80",lw=.65)
        for row,well_deltas in enumerate(delta):
            if row%2==0:
                ax.axhspan(row-.48,row+.48,color="#f2f5f5",zorder=0)
            for j,(well,value) in enumerate(zip(wells,well_deltas)):
                y=row+(j-(len(wells)-1)/2)*.17
                if abs(value)<.005:
                    ax.plot(0,y,"|",color=source.WCOL[well],ms=3.2,zorder=3)
                else:
                    ax.barh(y,value,height=.135,color=source.WCOL[well],zorder=2)
            ax.text(1.045,row,f"{pooled[row]:+.2f}".replace("-","−"),
                    transform=ax.get_yaxis_transform(),va="center",fontsize=7.5,weight="bold")
        ax.text(1.043,1.015,"Pooled",transform=ax.transAxes,fontsize=7.35,va="bottom")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#abb4b7")
        ax.set(xlim=(lower-.055*span,upper+.055*span),ylim=(3.47,-.47),yticks=range(4),
               yticklabels=[source.NAME[k].replace(" procedure","") for k in models] if i%2==0 else [],
               title="")
        ax.set_title(f"({chr(97+i)}) {title}",loc="left",pad=9)
        ax.xaxis.set_major_locator(MaxNLocator(5,steps=(1,2,2.5,5,10)))
        ax.grid(axis="x",color="#e2e7e7",lw=.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both",length=0,labelsize=8)
    fig.subplots_adjust(left=.17,right=.918,top=.88,bottom=.235,hspace=.57,wspace=.40)
    fig.supxlabel("Change in endpoint error relative to the Gao benchmark (m)",y=.105,fontsize=9.0)
    fig.legend(handles=[Patch(fc=source.WCOL[w],label=w) for w in source.IDS],
               ncol=4,loc="lower center",bbox_to_anchor=(.54,-.005),frameon=False,
               fontsize=8.2,handlelength=1.08)
    finish(fig,output)


def draw_well_pairs(source, output):
    rows = source.read(source.ORIGINAL, "含训练内选择的逐井预测_脱敏.csv")
    rows = {(r["well_code"],r["segment"],r["model"]):r for r in rows}
    models = (("gao_natural","Gao benchmark", source.BLUE,"o"),
              ("training_selected","Training-selected procedure",source.TEAL,"D"))
    fig, axes = plt.subplots(2,3,figsize=(7.7,4.8))
    for col,interval in enumerate(source.SEGMENTS):
        codes = source.WELLS if col==0 else source.WELLS[:3]
        for row,(key,label) in enumerate((("vector_error_m","Vector error (m)"),
               ("angular_abs_error_deg","Azimuth error (°)"))):
            ax = axes[row,col]
            for i,well in enumerate(codes):
                points = []
                for offset,(code,name,color,marker) in zip((-.13,.13),models):
                    val=rows[well,interval,code][key]
                    if not val:
                        ax.text(.97,i+offset,"Undefined",ha="right",va="center",
                                transform=ax.get_yaxis_transform(),fontsize=8)
                        continue
                    x=float(val)
                    points.append((x,i+offset))
                    ax.scatter(x,i+offset,s=25,marker=marker,facecolor="white",
                               edgecolor=color,lw=1,zorder=3)
                if len(points)==2:
                    ax.plot(*zip(*points),color="#a7afb2",lw=.7,zorder=1)
            ax.set_ylim(len(codes)-.5,-.5)
            ax.set_yticks(range(len(codes)),codes)
            ax.set_xlim(left=0)
            if row:
                ax.set_xlim(0,184)
                ax.set_xticks((0,60,120,180))
            ax.set_xlabel(label)
            ax.set_title(f"({chr(97+row*3+col)}) {source.SEG_LABEL[interval]}",loc="left")
            ax.grid(alpha=.6,lw=.45)
    fig.legend(handles=[Line2D([],[],ls="",marker=marker,mfc="white",mec=color,label=name)
                       for _,name,color,marker in models],loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(left=.09,right=.98,top=.92,bottom=.17,hspace=.61,wspace=.47)
    finish(fig,output)

def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--revised-main-only", action="store_true")
    cli.add_argument("--candidate-scores", type=Path)
    cli.add_argument("--restart-replay", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    main_fig = load("build_paper2_main_figures_20261205", "tools")
    supplementary = load("paper2_plot_four_well_supplements_20261101", "src")
    cretaceous = load("draw_cretaceous_log_drift_20261205", "tools")
    style = dict(supplementary.STYLE)
    style.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                  "xtick.color": "#000000", "ytick.color": "#000000",
                  "axes.edgecolor": "#595959", "grid.color": "#dedede",
                  "axes.formatter.use_mathtext": True})
    plt.rcParams.update(style)
    supplementary.NAME["gao_natural"] = "Gao benchmark"
    supplementary.COL.update({"gao_natural":"#2C628C","training_selected":"#237A6D",
        "normal_strike_natural":"#AE6427","normal_vertical_natural":"#705588"})
    supplementary.WCOL.update(zip(supplementary.IDS,("#2C628C","#237A6D","#AE6427","#705588")))
    main_fig.INK = "#000000"
    main_fig.GRID = "#dedede"
    main_fig.BLUE = supplementary.COL["gao_natural"]
    main_fig.TEAL = supplementary.COL["training_selected"]
    main_fig.OCHRE = supplementary.COL["normal_strike_natural"]
    main_fig.PURPLE = supplementary.COL["normal_vertical_natural"]
    main_fig.MODEL_COLORS.update({
        "gao_natural":main_fig.BLUE, "training_selected":main_fig.TEAL,
        "normal_strike_natural":main_fig.OCHRE, "regional_natural":main_fig.PURPLE
    })
    main_fig.WELL_COLORS.update(supplementary.WCOL)
    cretaceous.INK = "#000000"

    main_fig.save = lambda fig, idx: finish(fig, args.output / ("Figure_S1" if idx == 1 else f"Figure_{idx}"))
    supplementary_names = {
        "FigS2_component_ablation":"Figure_S2",
        "FigS3_coefficient_and_structure_stability":"Figure_S3",
        "FigS4_error_budget_and_well_influence":"Figure_S4",
        "FigS5_training_well_sensitivity":"Figure_S6",
        "FigS6_input_sensitivity":"Figure_S7",
        "FigS7_physical_response_and_support":"Figure_1",
        "FigS8_geological_and_operating_context":"Figure_S8",
    }
    supplementary.finish = lambda fig, name: finish(fig,args.output / supplementary_names[name])
    draw_natural_validation(main_fig,args.output / "Figure_2")
    draw_candidate_screen(main_fig,args.output / "Figure_3",args.candidate_scores)
    draw_interval_transfer(main_fig,args.output / "Figure_4")
    draw_restart(main_fig,args.output / "Figure_5",args.restart_replay)
    if args.revised_main_only:
        return
    supplementary.fig7()
    main_fig.figure1()
    finish(cretaceous.draw(cretaceous.load_wells()), args.output / "Figure_6")
    plt.rcParams.update(style)
    draw_well_pairs(main_fig,args.output / "Figure_S5")
    draw_ablation(supplementary,args.output / "Figure_S2")
    for draw in (supplementary.fig3,supplementary.fig4,supplementary.fig5,supplementary.fig6,supplementary.fig8):
        draw()

if __name__ == "__main__":
    main()


