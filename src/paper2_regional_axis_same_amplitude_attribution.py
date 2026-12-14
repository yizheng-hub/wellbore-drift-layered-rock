"""Attribution stress test: keep fitted memory and amplitude, change only bedding azimuth."""
import warnings
import numpy as np
from paper2_all_layer_bedding_equilibrium import OUT, INPUT, legacy, prepare, prediction_row, score, write_new


def axis(s):
    a=np.deg2rad(s["down_dip_azimuth_deg"])
    return np.array([np.sin(a),np.cos(a)])


def main():
    raw=legacy.load(INPUT/"验证自然段与独立输入.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        nodes,_=legacy.raw_nodes(raw)
    raw,_,_=prepare(raw,nodes,set(),"entry")
    prior={r["interval"]:r["prior_report"]["wob_kN"] for r in legacy.load(OUT/"dated_triassic_graph_menu_replay.json")["audit"] if r["split"]=="development"}
    ref=legacy.load(OUT/"all_layer_bedding_equilibrium_sensitivity.json")
    out={}
    for mode in ("whole_well","spatial"):
        rows=[]
        old=ref[mode]["predictions"]
        for f in ref[mode]["fits"].values():
            fixed=np.mean([np.mean([axis(s) for s in raw if s["well"]==w],axis=0) for w in f["train"]],axis=0)
            fixed/=np.linalg.norm(fixed)
            for s in raw:
                if s["well"] not in f["test"]:continue
                uid=s["interval_id"];L=s["length_m"]
                pair={r["model"]:np.array([r["predicted_E_m"],r["predicted_N_m"]]) for r in old if r["interval"]==uid}
                rate=f["gain"]*prior[uid]/100
                A=-np.expm1(-L*rate)/rate if rate else L
                base=A/L*pair["entry_tangent"]
                amplitude=(L-A)*f["slope"]*np.sin(2*np.deg2rad(s["dip_deg"]))
                u=axis(s)
                for label,v in (("local",u),("regional_axis",fixed),("no_force",u*0),("reverse",-u),("strike",u[::-1]*[1,-1])):
                    p=base+amplitude*v
                    if label=="local":np.testing.assert_allclose(p,pair["bedding_equilibrium"],atol=1e-8)
                    row=prediction_row(label,s,p)
                    match=next(r for r in old if r["interval"]==uid)
                    np.testing.assert_allclose(s["true_EN_m"],[match["actual_E_m"],match["actual_N_m"]])
                    rows.append(row)
        sc=score(rows)
        out[mode]=dict(scores=sc,rows=rows)
        print(mode,sc)
    write_new(OUT/"regional_axis_same_amplitude_attribution.json",out)
if __name__=="__main__":
    main()

