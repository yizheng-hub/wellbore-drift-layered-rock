"""Render the revised Paper 2 Results figures from archived analyses."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output/knowledge_discovery"
ORIGINAL = DATA / "four_well_three_interval_restore_20261101"
SUPPLEMENT = DATA / "four_well_supplementary_experiments_20261101"
OUT = DATA / "paper2_manuscript_figures_20261205"
OUT.mkdir(parents=True, exist_ok=True)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from publication_wells import CORE as WELLS, core_text

SEGMENTS = ("0_to_T", "0_to_S", "T_to_S")
SEG_LABEL = dict(zip(SEGMENTS, ("WH–T", "WH–S", "T–S")))
INK = "#20343D"
MUTED = "#566A73"
TEAL = "#117A72"
BLUE = "#466781"
OCHRE = "#B2692F"
PURPLE = "#77577C"
GREY = "#909A9D"
GRID = "#D8E0E2"
MODEL_COLORS = {
    "gao_natural": BLUE, "training_selected": TEAL, "geometry": GREY,
    "normal_strike_natural": OCHRE, "regional_natural": PURPLE,
}
WELL_COLORS = dict(zip(WELLS, (BLUE, TEAL, OCHRE, PURPLE)))
WELL_MARKERS = dict(zip(WELLS, ("o", "s", "^", "D")))

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11,
    "axes.labelsize": 10.8, "axes.titlesize": 11.4, "axes.titleweight": "bold",
    "xtick.labelsize": 9.7, "ytick.labelsize": 9.7, "legend.fontsize": 9.3,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .65,
    "pdf.fonttype": 42, "mathtext.fontset": "stix", "savefig.facecolor": "white",
})


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(core_text(line) for line in handle))


def read_json(path):
    return json.loads(core_text(path.read_text(encoding="utf-8-sig")))


def panel(ax, text):
    ax.set_title(text, loc="left", pad=9)
    ax.spines[["top", "right"]].set_visible(False)


def grid(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.6)


def legend(fig, handles, ncol, y=.014):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, y),
               ncol=ncol, frameon=False, handlelength=1.45, columnspacing=1.3)


def point(label, color, marker="o", **kwargs):
    return Line2D([], [], marker=marker, color=color, ls="None",
                  label=label, markersize=6, **kwargs)


def save(fig, number):
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"Fig_{number}.{suffix}", dpi=520)
    plt.close(fig)


def figure1():
    sections = read(ORIGINAL, "验证自然段_脱敏.csv")
    endpoints = {(r["well_code"], r["segment"]): r
                 for r in read(ORIGINAL, "完整三段标签_脱敏.csv")}
    coverage = {(r["well_code"], r["segment"]): r
                for r in read(ORIGINAL, "三段输入与工况覆盖_脱敏.csv")}
    assert len(sections) == 19 and len(endpoints) == len(coverage) == 10
    fig = plt.figure(figsize=(7.25, 5.08))
    spec = fig.add_gridspec(2, 2, left=.16, right=.975, top=.927, bottom=.20,
                           wspace=.44, hspace=.65, width_ratios=(1.55, 1.0))
    a, b, c, d = [fig.add_subplot(cell) for cell in spec]
    panel(a, "(a) Retained natural sections")
    for i, well in enumerate(WELLS):
        t = float(endpoints[well, "0_to_T"]["end_MD_m"])
        has_s = (well, "0_to_S") in endpoints
        s = float(endpoints[well, "0_to_S"]["end_MD_m"]) if has_s else t
        a.hlines(i, 0, s, lw=9, color="#E6ECEE", zorder=1)
        for row in sections:
            if row["well_code"] == well:
                a.broken_barh([(float(row["start_MD_m"]), float(row["length_m"]))],
                              (i-.17,.34), facecolors=TEAL, edgecolors="white",
                              linewidth=.4, zorder=3)
        a.scatter(t, i+.24, marker="v", color=OCHRE, s=26, zorder=4)
        if has_s:
            a.scatter(s, i+.24, marker="s", color=BLUE, s=20, zorder=4)
    a.set(yticks=range(4), yticklabels=WELLS, ylim=(3.68,-.5),
          xlim=(0, 7050), xticks=(0,1500,3000,4500,6000), xlabel="Measured depth (m)")
    grid(a, "x")
    panel(b, "(b) Complete response labels")
    for i, well in enumerate(WELLS):
        for j, seg in enumerate(SEGMENTS):
            valid = (well, seg) in endpoints
            b.add_patch(Rectangle((j-.41,i-.3),.82,.6,
                                  facecolor="#DBECE8" if valid else "#ECEFF0"))
            if valid:
                b.scatter(j, i, color=TEAL, s=16)
            else:
                b.text(j, i, "NA", ha="center", va="center", fontsize=9, color=MUTED)
    b.set(xlim=(-.5,2.5), ylim=(3.68,-.5), yticks=range(4), yticklabels=WELLS,
          xticks=range(3),
          xticklabels=[f"{SEG_LABEL[s]}\n(n = {sum((w,s) in endpoints for w in WELLS)})"
                       for s in SEGMENTS])
    b.spines[["bottom", "left"]].set_visible(False)
    b.tick_params(length=0)
    panel(c, "(c) Reported operation coverage")
    order = [(w,s) for w in WELLS for s in SEGMENTS if (w,s) in coverage]
    footprint = [
        ("natural_inferred_fraction", TEAL, "Inferred natural footage"),
        ("intervention_fraction", OCHRE, "Intervention"),
        ("unknown_fraction", "#CBD4D7", "Unknown"),
    ]
    left = np.zeros(len(order))
    for key, color, _ in footprint:
        widths = 100*np.array([float(coverage[pair][key] or 0) for pair in order])
        c.barh(range(len(order)), widths, left=left, height=.65,
               color=color, edgecolor="white", lw=.25)
        left += widths
    np.testing.assert_allclose(left, 100)
    c.set(yticks=range(len(order)), yticklabels=[f"{w} {SEG_LABEL[s]}" for w,s in order],
          ylim=(len(order)-.33,-.67), xlim=(0,100), xticks=(0,25,50,75,100),
          xlabel="Share of drilled footage (%)")
    c.tick_params(axis="y",labelsize=8.2)
    grid(c,"x")
    panel(d, "(d) Calibration by layer")
    layers = ("E", "K", "J", "T", "P", "C", "D")
    counts = np.zeros((4,len(layers)),dtype=int)
    for r in sections:
        layer = r["surface_top"].removeprefix("Z (").removesuffix(")")
        counts[WELLS.index(r["well_code"]), layers.index(layer)] += 1
    d.imshow(counts, cmap="GnBu", vmin=0, vmax=max(3,counts.max()), aspect="auto", interpolation="none")
    for (i,j), n in np.ndenumerate(counts):
        d.text(j,i,str(n),ha="center",va="center",color="white" if n>=3 else MUTED,fontsize=9)
    d.set(xticks=range(len(layers)), xticklabels=layers, yticks=range(4), yticklabels=WELLS,
          xlabel="Source stratigraphic code")
    d.set_xticks(np.arange(-.5,len(layers),1),minor=True)
    d.set_yticks(np.arange(-.5,4,1),minor=True)
    d.grid(which="minor",color="white",lw=.75)
    d.tick_params(which="both",length=0)
    legend(fig, [Patch(facecolor=TEAL,label="Retained natural section"),
                 point("Triassic base", OCHRE, "v"), point("Silurian base", BLUE, "s")],3,.065)
    legend(fig,[Patch(facecolor=color,label=label) for _,color,label in footprint],3,.023)
    save(fig,1)


def figure2():
    predictions = read(SUPPLEMENT, "自然段直接验证逐段预测_脱敏.csv")
    by_well = read(SUPPLEMENT, "自然段逐井指标_脱敏.csv")
    primary = [r for r in predictions if r["model"]=="training_selected"]
    assert len(primary)==19
    fig, axs = plt.subplots(2,2,figsize=(7.25,4.93))
    fig.subplots_adjust(left=.115,right=.98,bottom=.24,top=.93,wspace=.37,hspace=.63)
    for ax, axis, letter, title in zip(axs[0],("E","N"),"ab",("Eastward drift","Northward drift")):
        panel(ax,f"({letter}) {title}")
        x=np.array([float(r[f"true_{axis}_m"]) for r in primary])
        y=np.array([float(r[f"pred_{axis}_m"]) for r in primary])
        lo,hi=min(x.min(),y.min()),max(x.max(),y.max())
        pad=(hi-lo)*.06
        bounds=(lo-pad,hi+pad)
        ax.plot(bounds,bounds,ls="--",color=MUTED,lw=.8)
        for w in WELLS:
            mask=np.array([r["well_code"]==w for r in primary])
            ax.scatter(x[mask],y[mask],s=29,color=WELL_COLORS[w],marker=WELL_MARKERS[w],
                       edgecolor="white",lw=.45,zorder=3)
        ax.set(xlim=bounds,ylim=bounds,xlabel=f"Observed {axis} displacement (m)",
               ylabel=f"Predicted {axis} displacement (m)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        grid(ax,"both")
    ax=axs[1,0]
    panel(ax,"(c) Well-level vector error")
    kinds=("geometry","gao_natural","training_selected","normal_strike_natural")
    markers=("o","s","D","^")
    x=np.arange(len(WELLS))
    for j,m in enumerate(kinds):
        values=[float(next(r["vector_RMSE_m"] for r in by_well
                           if r["well_code"]==w and r["model"]==m)) for w in WELLS]
        ax.plot(x+(j-1.5)*.155,values,ls="None",marker=markers[j],color=MODEL_COLORS[m],
                ms=5.5,mec="white",mew=.4)
    ax.set(xlim=(-.5,3.5),xticks=x,xticklabels=WELLS,ylabel="Vector RMSE (m)")
    ax.set_ylim(bottom=0)
    grid(ax,"y")
    ax=axs[1,1]
    panel(ax,"(d) Absolute azimuth error")
    for m in kinds:
        rr=sorted([r for r in predictions if r["model"]==m and r["angular_abs_error_deg"]],
                  key=lambda r:float(r["angular_abs_error_deg"]))
        weights=[.25/sum(q["well_code"]==r["well_code"] for q in rr) for r in rr]
        ax.step([0,*[float(r["angular_abs_error_deg"]) for r in rr],180],
                [0,*np.cumsum(weights),1],where="post",lw=1.1,color=MODEL_COLORS[m],
                ls="--" if m in ("geometry","normal_strike_natural") else "-")
    ax.set(xlim=(0,180),ylim=(0,1.02),xticks=(0,45,90,135,180),
           xlabel="Absolute error (°)",ylabel="Equal-well cumulative fraction")
    grid(ax,"both")
    legend(fig,[point(w,WELL_COLORS[w],WELL_MARKERS[w]) for w in WELLS],4,.095)
    legend(fig,[point(label,MODEL_COLORS[m],mrk) for m,mrk,label in
                zip(kinds,markers,("Entry tangent","Gao-derived","Training-selected","Fixed normal–strike"))],
           4,.037)
    save(fig,2)


def figure3():
    archive = DATA / "research_20261201/directional_memory/internal"
    controls = read_json(archive / "all_layer_one_proposal_exact_controls.json")
    gpt = read_json(archive / "all_layer_blind_chatgpt_one_choice.json")
    gemini = read_json(DATA / "paper2_llm_model_panel_20261205/provider_transport_repair_gemini-3.8-flash.json")
    gemini = gemini["models"]["gemini-3.8-flash"]
    gpt_choices = [run["selected"] for run in gpt["runs"]]
    gemini_choices = [run["graph"] for run in gemini["runs"]]
    full = controls["grammar"]
    dip = [key for key in full if key.endswith("/dip")]
    scores = controls["whole_well"]["scores"]
    best = min(full, key=lambda key: scores[key][1])
    assert len(full) == 8 and len(dip) == 4
    assert gpt_choices == gemini_choices == [best] * 8
    assert sum(scores[key][1] == scores[best][1] for key in full) == 1
    assert list(run["prompt_sha256"] for run in gpt["runs"]) == [run["prompt_sha256"] for run in gemini["runs"]]

    fig, axs = plt.subplots(2, 2, figsize=(7.25, 5.25))
    fig.subplots_adjust(left=.205, right=.972, bottom=.164, top=.945, wspace=.42, hspace=.6)
    a, b, c, d = axs.flat
    panel(a, "(a) One-choice screening")
    menus = (gpt_choices, gemini_choices, full, dip)
    rates = [100 * choices.count(best) / len(choices) for choices in menus]
    a.barh(range(4), rates, height=.52, color=(TEAL, TEAL, GREY, GREY), zorder=3)
    for i, (rate, label) in enumerate(zip(rates, ("8/8", "8/8", "12.5%", "25%"))):
        inside = rate == 100
        a.annotate(label, (rate, i), xytext=(-5 if inside else 4, 0), textcoords="offset points",
                   ha="right" if inside else "left", va="center", fontsize=9,
                   color="white" if inside else INK)
    a.set(yticks=range(4), yticklabels=("GPT-6.2 Sol", "Gemini 3.8 Flash", "Uniform (8 formulas)",
                                     "Uniform (4 dip formulas)"), ylim=(3.55, -.55),
          xlim=(0, 100), xticks=(0, 25, 50, 75, 100), xlabel="Selected lowest-azimuth-error formula (%)")
    a.tick_params(axis="y", length=0, labelsize=9.1)
    grid(a, "x")

    panel(b, "(b) Scores on the fixed menu")
    b.set(xlabel="Endpoint vector RMSE (m)", ylabel="Azimuth MAE (°)",
          xlim=(3.83, 4.77), ylim=(23.78, 27.18), xticks=(3.9, 4.1, 4.3, 4.5, 4.7),
          yticks=(24, 25, 26, 27))
    grid(b, "both")
    for key in full:
        b.scatter(*scores[key], marker="o" if key in dip else "s", facecolor="white",
                  edgecolor=GREY, s=27, lw=.8, zorder=3)
    for choices, marker, label, offset in ((full, "x", "Uniform (8)", (5, -9)),
                                            (dip, "+", "Uniform (4 dip)", (7, 3))):
        average = np.mean([scores[key] for key in choices], axis=0)
        b.scatter(*average, marker=marker, color=MUTED, s=46, lw=1.3, zorder=5)
        b.annotate(label, average, xytext=offset, textcoords="offset points", fontsize=8)
    b.scatter(*scores[best], marker="D", color=TEAL, edgecolor="white", lw=.4, s=36, zorder=6)
    b.annotate("GPT / Gemini", scores[best], xytext=(7, -5), textcoords="offset points",
               color=TEAL, fontsize=8.5)

    path = DATA / "research_20261202_pre_spud_exit/internal/eqgpt_gao_residual_20261203.json"
    results = read_json(path)["cases"]
    for ax, metric, title, ylabel in (
        (c, "vector_RMSE_m", "(c) Residual replay error", "Endpoint vector RMSE (m)"),
        (d, "joint_count", "(d) Residual replay tolerance", "Intervals meeting both limits (of 10)"),
    ):
        panel(ax, title)
        grid(ax, "y")
        for i, suffix in enumerate(("design", "design_earlier")):
            record = results[f"closed/{suffix}"]
            values = [r[metric] for k, r in record["metrics"].items() if k.startswith("random_")]
            assert len(values) == 64
            mean = record["random_mean"][metric]
            np.testing.assert_allclose(mean, np.mean(values))
            ax.vlines(i + .19, *np.quantile(values, (.25, .75)), color=GREY, lw=2, zorder=3)
            ax.scatter(i + .19, mean, color=MUTED, marker="_", s=48, zorder=4)
            for off, key, color, marker in ((-.19, "eqgpt_style", TEAL, "D"),
                                            (0, "gao_exact", BLUE, "s")):
                ax.scatter(i + off, record["metrics"][key][metric], color=color, marker=marker,
                           s=34, zorder=5)
        ax.set(xticks=(0, 1), xticklabels=("Archive replay", "Earlier-well screen"),
               xlim=(-.38, 1.4), ylabel=ylabel)
    c.set(ylim=(5.8, 8.15), yticks=(6, 7, 8))
    d.set(ylim=(-.14, 2.55), yticks=(0, 1, 2))
    legend(fig, (point("Qwen3 proposals", TEAL, "D"), point("Gao reference", BLUE, "s"),
                 Line2D([], [], color=GREY, marker="_", lw=2, label="Random menus (mean and quartiles)")),
           3, .023)
    save(fig, 3)


def figure4():
    baseline = read(ORIGINAL,"三段验证指标.csv")
    revised = read(ORIGINAL,"固定4井三段最终对比.csv")
    by_well = read(SUPPLEMENT,"完整三段逐井误差分解_脱敏.csv")
    common,all_available="complete_triplet_common_wells","all_available"
    kinds=("gao_natural","regional_natural","training_selected")
    fig=plt.figure(figsize=(7.25,4.78))
    spec=fig.add_gridspec(2,2,left=.116,right=.977,bottom=.18,top=.927,hspace=.54,wspace=.36)
    ax,b,c=fig.add_subplot(spec[0,0]),fig.add_subplot(spec[0,1]),fig.add_subplot(spec[1,:])
    panel(ax,"(a) Wellhead to Triassic base")
    panel(b,"(b) Deeper complete responses")
    for a,keys in ((ax,((common,"0_to_T"),(all_available,"0_to_T"))),
                   (b,((common,"0_to_S"),(common,"T_to_S")))):
        x=np.arange(2)
        for j,(m, hatch) in enumerate(zip(kinds,("//","..",""))):
            rows=baseline if m=="regional_natural" else revised
            chosen=[next(r for r in rows if r["model"]==m and r["scope"]==s and r["segment"]==k) for s,k in keys]
            vals=[float(r["vector_RMSE_m"]) for r in chosen]
            bars=a.bar(x+(j-1)*.245,vals,width=.23,facecolor=MODEL_COLORS[m],
                       edgecolor="#FFFFFF",linewidth=.5,hatch=hatch)
            a.bar_label(bars,fmt="%.1f",padding=2,fontsize=8.3)
        a.set(xlim=(-.48,1.48),xticks=x,ylabel="Endpoint vector RMSE (m)")
        grid(a,"y")
    ax.set(xticklabels=("Common 3 wells","All 4 wells"),ylim=(0,39))
    b.set(xticklabels=("WH–S (3 wells)","T–S (3 wells)"),ylim=(0,246))
    panel(c,"(c) Contribution of each well to squared vector error")
    left=np.zeros(3)
    for w in WELLS:
        v=[]
        for s in SEGMENTS:
            rr=[r for r in by_well if r["model"]=="training_selected" and r["segment"]==s
                and (s=="0_to_T" or r["well_code"]!=WELLS[-1])]
            errs={r["well_code"]:float(r["vector_squared_error_m2"]) for r in rr}
            v.append(100*errs.get(w,0.)/sum(errs.values()))
        c.barh(range(3),v,height=.53,left=left,color=WELL_COLORS[w],edgecolor="white",linewidth=.45)
        for i,(aw,n) in enumerate(zip(left,v)):
            if n>=9:
                c.text(aw+n/2,i,f"{w} {n:.0f}%",ha="center",va="center",color="white",fontsize=9.5)
        left+=v
    np.testing.assert_allclose(left,100)
    c.set(yticks=range(3),yticklabels=[SEG_LABEL[s] for s in SEGMENTS],xlim=(0,100),
          ylim=(2.48,-.48),xlabel="Share of selected-model squared error (%)")
    grid(c,"x")
    legend(fig,[Patch(fc=MODEL_COLORS[k],hatch=h,ec="white",label=l) for k,h,l in
               zip(kinds,("//","..",""),("Gao-derived","Regional drift","Training-selected"))],3,.035)
    save(fig,4)


def figure5():
    replay=read_json(DATA/"triassic_base_restart_replay_20261205/replay.json")
    summary=replay["summary"]
    rows=replay["wells"]
    assert sorted(rows)==list(WELLS[:3])
    fig=plt.figure(figsize=(7.25,4.52))
    first=fig.add_gridspec(1,3,left=.107,right=.978,bottom=.53,top=.92,wspace=.55)
    lower=fig.add_gridspec(1,2,left=.107,right=.977,bottom=.205,top=.36,wspace=.48)
    strategies=(("observed","Observed",INK,"*"),("continuous","Continuous",BLUE,"o"),
                ("restart","Restart",TEAL,"D"))
    for i,w in enumerate(WELLS[:3]):
        ax=fig.add_subplot(first[0,i])
        panel(ax,f"({chr(97+i)}) {w} lower interval")
        vv=np.array([rows[w][f"{variant}_lower_EN_m"] for variant,*_ in strategies])
        xmin,ymin=np.minimum(vv.min(axis=0),0)
        xmax,ymax=np.maximum(vv.max(axis=0),0)
        span=max(xmax-xmin,ymax-ymin)*1.14
        centerx,centery=(xmax+xmin)/2,(ymax+ymin)/2
        ax.set(xlim=(centerx-span/2,centerx+span/2),ylim=(centery-span/2,centery+span/2),
               xlabel="Eastward (m)")
        if i==0:
            ax.set_ylabel("Northward (m)")
        ax.set_aspect("equal",adjustable="box")
        ax.axhline(0,color=GRID,lw=.75)
        ax.axvline(0,color=GRID,lw=.75)
        for (kind,_,color,marker),(x,y) in zip(strategies,vv):
            ax.plot([0,x],[0,y],lw=.9,color=color,alpha=.88)
            ax.scatter(x,y,s=45 if kind=="observed" else 25,marker=marker,color=color,
                       edgecolor="white",lw=.4,zorder=4)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    for j,(key,kmetric,label,aggregate_label) in enumerate([
            ("vector_error_m","vector_RMSE_m","(d) Change in vector error","RMSE"),
            ("azimuth_error_deg","azimuth_MAE_deg","(e) Change in azimuth error","MAE")]):
        ax=fig.add_subplot(lower[0,j])
        panel(ax,label)
        a0,a1=summary["continuous_lower"][kmetric],summary["restart_lower"][kmetric]
        vals=[rows[w]["cases"]["restart"]["lower"][key]-rows[w]["cases"]["continuous"]["lower"][key]
              for w in WELLS[:3]]+[a1-a0]
        y=np.arange(4)
        for i,v in enumerate(vals):
            ax.hlines(i,0,v,lw=1.2,color="#95A5A8",zorder=3)
            ax.scatter(v,i,s=30,marker="D" if i==3 else "o",
                       c=INK if i==3 else WELL_COLORS[WELLS[i]],zorder=4)
        ax.axvline(0,color=MUTED,ls="--",lw=.75)
        ax.set(yticks=y,yticklabels=[*WELLS[:3],aggregate_label],ylim=(3.52,-.55),
               xlim=(-4.5,4.7),xticks=(-4,-2,0,2,4),
               xlabel=f"Restart minus continuous ({'m' if j==0 else '°'})")
        ax.get_yticklabels()[-1].set_weight("bold")
        grid(ax,"y")
    legend(fig,[point(label,color,marker) for _,label,color,marker in strategies],3,.032)
    save(fig,5)


def figure6():
    folder=DATA/"figure_cretaceous_log_drift_20261205"
    for suffix in ("png","pdf"):
        shutil.copy2(folder/f"Fig_S9_cretaceous_log_drift.{suffix}", OUT/f"Fig_6.{suffix}")


if __name__=="__main__":
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
