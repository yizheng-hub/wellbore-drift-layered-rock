"""Check the field results and write a machine-readable manuscript crosswalk."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from publication_wells import CORE_MAP, CORE, LOGS, core_text
DATA = ROOT / "output/knowledge_discovery"
AUDIT = DATA / "eq10_audit_20261214"
FOUR = DATA / "four_well_three_interval_restore_20261101"
SUPP = DATA / "four_well_supplementary_experiments_20261101"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def displacement_panel(result):
    folder = DATA / "research_20261201/directional_memory/internal"
    panel = DATA / "paper2_llm_model_panel_20261205"
    responses = {
        "GPT": load(folder / "all_layer_blind_chatgpt_one_choice.json")["runs"],
        "Gemini": load(panel / "provider_transport_repair_gemini-3.8-flash.json")["models"]["gemini-3.8-flash"]["runs"],
        "Qwen": load(folder / "all_layer_blind_qwen_one_choice.json")["runs"],
        "Gemma": load(panel / "local_comparison.json")["models"]["gemma3:latest"]["runs"],
    }
    rows = []
    for mode in ("whole_well", "spatial"):
        scores = result[mode]["scores"]
        assert len(scores)==8 and len(result[mode]["predictions"])==152
        choices = {k:[r.get("selected",r.get("graph")) for r in v] for k,v in responses.items()}
        choices["uniform"] = list(scores)
        choices["dip"] = [k for k in scores if k.endswith("/dip")]
        for source,names in choices.items():
            assert len(names)==(4 if source=="dip" else 8)
            rmse,az = np.mean([scores[key] for key in names],axis=0)
            rows.append(dict(split=mode,source=source,rmse_m=rmse,mae_deg=az))
    df=pd.DataFrame(rows)
    original=df[df.split=="whole_well"].set_index("source")
    np.testing.assert_allclose(original.loc[["GPT","Gemini","Qwen","Gemma","uniform","dip"],"rmse_m"],
                               [3.990,3.990,4.475,4.116,4.281,3.964],atol=.00051)
    return df


def verify(out):
    figure_names = [f"Figure_{i}" for i in range(1,7)]+[f"Figure_S{i}" for i in range(1,9)]
    for name in figure_names:
        for suffix in ("pdf","png"):
            assert (out/f"{name}.{suffix}").stat().st_size>1000
    displacement_panel(load(out/"candidate_scores.json")).to_csv(out/"displacement_panel.csv",index=False)
    natural=pd.read_csv(SUPP/"自然段直接验证指标_等井权.csv").set_index("model")
    x=natural.loc[["gao_natural","training_selected","normal_strike_natural"]]
    np.testing.assert_allclose(x.vector_RMSE_m,[4.614418,3.525123,3.165869],atol=2e-6)
    np.testing.assert_allclose(x.azimuth_MAE_deg,[31.6102,35.8685,35.8867],atol=.0001)
    assert (x.natural_sections==19).all()
    gain=100*(1-x.vector_RMSE_m.iloc[1]/x.vector_RMSE_m.iloc[0])
    wob=pd.read_csv(AUDIT/"wob_summary.csv").set_index(["training_load_only","method"])
    benefit=100*(1-wob.loc[(True,"selected"),"rmse"]/wob.loc[(True,"Gao"),"rmse"])
    np.testing.assert_allclose([gain,benefit],[23.606327,17.201773],atol=1e-5)
    refit=pd.read_csv(AUDIT/"refit.csv")
    reduced=refit[refit.omit!="full"].gain_pct
    assert len(reduced)==4
    np.testing.assert_allclose(sorted(reduced),[13.995,23.353,27.15,36.615],atol=.001)
    scores=pd.read_csv(FOUR/"固定4井三段最终对比.csv")
    upper=scores[(scores.model=="training_selected")&(scores.segment=="0_to_T")].sort_values("well_count")
    assert list(upper.well_count)==[3,4]
    np.testing.assert_allclose(upper.vector_RMSE_m,[25.486742,23.229108],atol=2e-6)
    restart=load(out/"replay.json")["summary"]
    np.testing.assert_allclose([restart[k]["vector_RMSE_m"] for k in ["continuous_lower","restart_lower"]],[198.454907,200.066812],atol=2e-6)
    tables=[]
    for path in [AUDIT,AUDIT/"replication"]:
        df=pd.read_csv(path/"summary.csv")
        k=df[df.k==3].set_index("method")
        assert k.loc["uniform","n"]==84
        tables.append(k.assign(panel=path.name))
    np.testing.assert_allclose([v.loc["deepseek-chat","rmse_m"] for v in tables],[3.503342,3.559079],atol=2e-6)
    pd.concat(tables).rename(columns=CORE_MAP).to_csv(out/"curvature_panel.csv")
    for source, target in [(SUPP/"自然段逐井指标_脱敏.csv", "natural_by_well.csv"),
                           (FOUR/"含训练内选择的逐井预测_脱敏.csv", "intervals_by_well.csv"),
                           (AUDIT/"refit.csv", "refit_by_well.csv")]:
        (out/target).write_text(core_text(source.read_text(encoding="utf-8-sig")), encoding="utf-8")
    assert set(pd.read_csv(out/"natural_by_well.csv").well_code)==set(CORE)
    rec={"validation_ids":CORE,"figure_6_ids":LOGS,"field_wells":4,"natural_sections":19,"position_gain_pct":gain,"training_load_gain_pct":benefit,
         "reduced_cohort_gain_pct":list(reduced),"upper_endpoint_rmse_m":dict(zip(["common","available"],upper.vector_RMSE_m)),
         "figures":figure_names,"model_source":"archived rankings, offline rescoring"}
    (out/"paper_results.json").write_text(json.dumps(rec,indent=2),encoding="utf8")
    print("Verified manuscript estimates and field figures.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
