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
        fig.subplots_adjust(bottom=.212, top=.852)
        for ax in fig.axes[:3]:
            ax.set_yticks([2.5,5,7.5,10,12.5])
        fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9)
        fig._suptitle.set_text("Conditional response at 0.56° inclination and 60 kN WOB  (curvature in 10⁻⁴ m⁻¹)")
    if base.name == "Figure_S1":
        for im in fig.axes[-1].images: im.set_cmap(__import__("matplotlib").colors.LinearSegmentedColormap.from_list("count",["#FFFFFF","#CD7465"]))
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
        ax.grid(False,which="both")
        if ax.get_gid() == "no-frame" or not ax.axison or getattr(ax, "_colorbar", None):
            continue
        if ax.has_data() and ax.xaxis.get_visible() and ax.yaxis.get_visible():
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#595959")
                spine.set_linewidth(.55)
            ax.tick_params(axis="both", which="major", length=2.6, width=.55, color="#303030")
            ax.set_axisbelow(True)
    if base.name!="Figure_1":
        from matplotlib.legend import Legend
        for legend in fig.findobj(match=Legend):
            for label in legend.get_texts():label.set_fontsize(9.5 if base.name.startswith("Figure_S") else 10)
    for item in fig.findobj(match=Text):
        if not item.get_text() or item.get_gid()=="barlabel":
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
    fig = plt.figure(figsize=(7.65, 5.75))
    layout = fig.add_gridspec(3, 2, left=.113, right=.98, top=.943, bottom=.115,
                              width_ratios=(.94, 1.06), height_ratios=(1, 1, 1), wspace=.31, hspace=.79)
    parity = fig.add_subplot(layout[:, 0])
    error = fig.add_subplot(layout[0, 1])
    angles = fig.add_subplot(layout[1, 1])
    scale = fig.add_subplot(layout[2, 1])
    audit = PROJECT / "output/knowledge_discovery/persistence_audit/common_origins.csv"
    matched = np.genfromtxt(audit, delimiter=",", names=True)
    distance = matched["L"]
    np.testing.assert_array_equal(distance, [30, 60, 90, 150])
    gain = 100 * (1 - matched["fixed_strike"] / matched["single_strike"])
    scale.set_title("(d) Along-strike error reduction", loc="left")
    scale.fill_between(distance, 0, gain, color=source.BLUE, alpha=.13)
    scale.plot(distance, gain, "o-", color=source.BLUE, lw=1.6, ms=5)
    for x, y in zip(distance, gain):
        scale.annotate(f"{y:.1f}%", (x, y), xytext=(0, 5), textcoords="offset points",
                       ha="center", fontsize=9)
    scale.set(xlim=(16, 164), xticks=distance, ylim=(0, 23), yticks=[0, 5, 10, 15, 20],
              ylabel="RMSE gain (%)", xlabel="Drilled distance (m)")
    parity.set_title("(a) Signed component errors",loc="left")
    labels=[]
    for i,r in enumerate(sorted(rows,key=lambda r:(r["well_code"],float(r["start_MD_m"])))):
        for delta,k,col in [(-.2,"E",source.BLUE),(.2,"N",source.TEAL)]:
            parity.barh(i+delta,float(r["pred_"+k+"_m"])-float(r["true_"+k+"_m"]),height=.37,color=col)
        labels.append(r["well_code"]+"  "+str(round(float(r["start_MD_m"]))))
    parity.axvline(0,color="#333333",lw=.65)
    parity.set(yticks=range(19),yticklabels=labels,ylim=(18.7,-.7),xlabel="Predicted minus observed (m)")
    parity.tick_params(axis="y",labelsize=7.7,length=0)
    parity.xaxis.set_major_locator(MaxNLocator(5))
    error.axvline(0,color="black",lw=.75,zorder=4)
    error.set_title("(b) Change in endpoint error by well",loc="left")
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
    fig.legend(handles=[Patch(color=source.BLUE,label="East"),Patch(color=source.TEAL,label="North")],loc="lower left",bbox_to_anchor=(.135,-.02),ncol=2,frameon=False,handlelength=1)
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

    import csv
    fig,axs=plt.subplots(2,2,figsize=(7.6,4.92))
    fig.subplots_adjust(left=.175,right=.978,top=.91,bottom=.105,hspace=.58,wspace=.44)
    names=["Recip. I","Recip. II","Exp. I","Exp. II"]
    dip=sorted(dip,key=lambda k:(k.startswith("exponential"),"sine" in k))
    for m,ax in enumerate(axs[0]):
        ax.set_title(["(a) Displacement: position","(b) Displacement: bearing"][m],loc="left")
        for y,k in enumerate(dip):
            strike=k.removesuffix("/dip")+"/strike"
            x1,x2=scores[k][m],scores[strike][m]
            ax.plot([x1,x2],[y,y],lw=2,color="#BBBBBB")
            for x,clr,mk,dx,ha in [(x1,source.TEAL,"o",-5,"right"),(x2,source.BLUE,"s",5,"left")]:
                ax.scatter(x,y,color=clr,s=34,marker=mk,zorder=4)
                ax.annotate(f"{x:.2f}",(x,y),xytext=(dx,0),textcoords="offset points",va="center",ha=ha,fontsize=7.7)
            if k==best: ax.scatter(x1,y,s=82,fc="none",ec="black",lw=.85,zorder=5)
        ax.set(yticks=range(4),yticklabels=names,ylim=(3.55,-.65),xlim=[(3.805,4.805),(23.42,27.61)][m],xlabel=["Endpoint RMSE (m)","Azimuth MAE (°)"][m])
    fig.legend(handles=[Line2D([],[],ls="",marker=mk,color=col,label=lab) for mk,col,lab in [("o",source.TEAL,"Dip axis"),("s",source.BLUE,"Strike axis")]],loc="upper center",frameon=False,ncol=2,bbox_to_anchor=(.54,1.013))
    root=source.DATA/"eq10_audit_20261214"
    def lists(sub,method):
        with (root/sub/"search_details.csv").open(encoding="utf-8-sig") as stream:
            return [r for r in csv.DictReader(stream) if r["k"]=="3" and r["method"]==method]
    sets=[lists("replication",name) for name in ("uniform","linear_first","complexity_first","gpt-5.4-mini","gemini-3.8-flash","deepseek-chat")]+[lists("","deepseek-chat")]
    assert list(map(len,sets))==[84,1,1,9,9,9,9]
    for m,ax in enumerate(axs[1]):
        ax.set_title(["(c) Curvature: position","(d) Curvature: bearing"][m],loc="left")
        for y,rows in enumerate(sets):
            vals=np.array([float(r[("rmse_m","mae_deg")[m]]) for r in rows])
            x=vals.mean()
            ax.plot([min(vals),max(vals)],[y,y],lw=1.1,c="#907D72",zorder=1)
            for t in sorted(set(vals)):
                ax.scatter(t,y,s=18,facecolors="white",edgecolors="#796F69",lw=.8,zorder=2)
            ax.scatter(x,y,marker="D",s=27,color=source.TEAL if y>=3 else source.BLUE,zorder=4)
            ax.text(.982,y,f"{x:.3f}" if not m else f"{x:.2f}",transform=ax.get_yaxis_transform(),va="center",ha="right",fontsize=8)
        ax.set(yticks=range(7),yticklabels=["Random","Linear load","Normal only","GPT Mini","Gemini","DeepSeek L","DeepSeek S"],ylim=(6.6,-.6),xlabel=["Endpoint RMSE (m)","Azimuth MAE (°)"][m])
        lo,hi=ax.get_xlim();ax.set_xlim(lo,hi+.26*(hi-lo))
        ax.set_xticks([32.5,33.5,34.5,35.5] if m else [3.2,3.5,3.8,4.1])
    for ax in axs.flat:ax.tick_params(labelsize=8)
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
    fig=plt.figure(figsize=(7.52,4.25))
    grid=fig.add_gridspec(2,2,left=.10,right=.977,bottom=.125,top=.864,wspace=.32,hspace=.43)
    a,b,c=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])
    a.set_title("(a) Upper interval: WH–T",loc="left")
    b.set_title("(b) Deeper intervals",loc="left")
    for ax,tests in [(a,[(common,"0_to_T","Common 3"),(available,"0_to_T","Available 4")]),(b,[(common,"0_to_S","WH–S"),(common,"T_to_S","T–S")])]:
        for y,(scope,seg,name) in enumerate(tests):
            for k,(model,label,col) in enumerate(models):
                val=data(scope,seg,model)
                x=y*4+k
                ax.bar(x,val,color=col,width=.83)
                ax.text(x,val*1.015,f"{val:.1f}",ha="center",va="bottom",fontsize=8.5)
        ax.set(xticks=[1,5],xticklabels=[t[-1] for t in tests],ylim=(0,40 if ax==a else 250),ylabel="RMSE (m)")
    c.set_title("(c) Endpoint errors by well and interval",loc="left")
    ticks=[];labels=[]
    for i,seg in enumerate(source.SEGMENTS):
        for k,w in enumerate(source.WELLS):
            vals=[next((float(r["vector_squared_error_m2"])**.5 for r in records if r["well_code"]==w and r["segment"]==seg and r["model"]==m),None) for m,_,_ in models[:2]]
            if vals[0] is None:continue
            x=[0,4.65,8.3][i]+k
            ticks.append(x);labels.append(w)
            c.plot([x-.14,x+.14],vals,color="#BBBBBB",lw=1.5)
            for k2,v in enumerate(vals):c.scatter(x-.14+.28*k2,v,c=models[k2][2],marker=["s","o"][k2],s=29,zorder=4)
        c.text([1.5,5.65,9.3][i],-.34,source.SEG_LABEL[seg],ha="center",transform=c.get_xaxis_transform(),weight="bold",fontsize=9)
    c.set(yscale="log",xticks=ticks,xticklabels=labels,ylabel="Error (m)",ylim=(2,650),yticks=[5,10,30,100,300],yticklabels=["5","10","30","100","300"])
    c.minorticks_off()
    fig.legend(handles=[Patch(color=col,label=lab) for _,lab,col in models],ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.54,1.008))
    finish(fig,output)


def draw_restart(source, output, replay_file=None):
    replay=source.read_json(replay_file or source.DATA/"triassic_base_restart_replay_20261205/replay.json")
    rows=replay["wells"]
    summary=replay["summary"]
    wells=source.WELLS[:3]
    assert sorted(rows)==list(wells)
    from paper2_depth_profiles import make_profiles
    profiles=make_profiles(replay_file)
    fig=plt.figure(figsize=(7.7,5.32))
    grid=fig.add_gridspec(2,3,left=.097,right=.98,top=.881,bottom=.098,height_ratios=(2.25,.77),hspace=.43,wspace=.29)
    for k,(well,curves) in enumerate(((w,profiles[w]) for w in wells)):
        for kind in ["observed","continuous","restart"]:
            np.testing.assert_allclose(curves[kind][-1,1:],rows[well][kind+"_lower_EN_m"],atol=.00001)
        pair=grid[0,k].subgridspec(1,2,wspace=.12)
        for j in range(2):
            ax=fig.add_subplot(pair[0,j])
            ax.set_ylim(1055,-12)
            ax.set_yticks(np.arange(0,1001,200))
            if k==0 and j==0:ax.set_ylabel("Measured depth below T (m)")
            else:ax.tick_params(axis="y",labelleft=False,length=0)
            obs=curves["observed"]
            ax.hlines(obs[1:-1,0],0,obs[1:-1,j+1],color="#AACDE5",lw=1.25,zorder=1)
            ax.scatter(obs[1:-1,j+1],obs[1:-1,0],s=6,c="#323233",lw=0,zorder=4)
            ax.scatter(obs[-1,j+1],obs[-1,0],s=41,c="black",marker="*",zorder=5)
            for name,col,ls in [("continuous",source.BLUE,"--"),("restart",source.TEAL,"-")]:
                line=curves[name]
                ax.scatter(line[-1,j+1],line[-1,0],marker="s" if name=="continuous" else "o",s=22,c=col,ec="white",lw=.45,zorder=4)
                ax.plot(line[:,j+1],line[:,0],c=col,lw=1.55,ls=ls)
            ax.margins(x=.13)
            ax.set_xlabel(["East (m)","North (m)"][j],fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(3,prune="both"))
            ax.tick_params(labelsize=8)
            if j==0:ax.set_title(f"({chr(97+k)}) {well}",loc="left")
    lower=grid[1,:].subgridspec(1,2,wspace=.18)
    for j,(key,score,title,unit) in enumerate([("vector_error_m","vector_RMSE_m","(d) Change in displacement error","m"),("azimuth_error_deg","azimuth_MAE_deg","(e) Change in bearing error","°")]):
        ax=fig.add_subplot(lower[0,j])
        vals=[rows[w]["cases"]["restart"]["lower"][key]-rows[w]["cases"]["continuous"]["lower"][key] for w in wells]
        vals.append(summary["restart_lower"][score]-summary["continuous_lower"][score])
        ax.set_title(title,loc="left")
        ax.axhline(0,color="black",lw=.7)
        for x,v in enumerate(vals):
            ax.bar(x,v,width=.58,color=source.BLUE if v<0 else source.TEAL)
            ax.text(x,v+(.15 if v>=0 else -.15),f"{v:+.2f}",ha="center",va="bottom" if v>=0 else "top",fontsize=8.4)
        ax.set(xticks=range(4),xticklabels=[*wells,"Pooled"],ylim=(-5.4,5.8),yticks=[-4,0,4],ylabel=unit)
    fig.legend(handles=[Line2D([],[],color="black",marker=".",ls="",label="Survey stations"),Line2D([],[],color="black",marker="*",ls="",label="Boundary endpoint"),Line2D([],[],color=source.BLUE,ls="--",label="Continuous"),Line2D([],[],color=source.TEAL,label="Restart")],loc="upper center",ncol=4,frameon=False,columnspacing=1.1)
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
    supplementary.COL.update({"gao_natural":"#437AB4","training_selected":"#CD7465",
        "normal_strike_natural":"#D8A34F","normal_vertical_natural":"#9076B1"})
    supplementary.WCOL.update(zip(supplementary.IDS,("#8FAACB","#D69084","#D8B276","#AD9DC3")))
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
    # The support markers in Figure 1 use 65% opacity on a white background.
    well_colors = supplementary.WCOL.copy()
    supplementary.WCOL.update(zip(supplementary.IDS, ("#547DB0", "#C05542", "#C4892D", "#8269A3")))
    supplementary.fig7()
    supplementary.WCOL.update(well_colors)
    main_fig.figure1()
    finish(cretaceous.draw(cretaceous.load_wells()), args.output / "Figure_6")
    plt.rcParams.update(style)
    draw_well_pairs(main_fig,args.output / "Figure_S5")
    draw_ablation(supplementary,args.output / "Figure_S2")
    for draw in (supplementary.fig3,supplementary.fig4,supplementary.fig5,supplementary.fig6,supplementary.fig8):
        draw()

if __name__ == "__main__":
    main()


