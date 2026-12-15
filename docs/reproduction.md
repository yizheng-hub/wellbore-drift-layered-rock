# Reproducing the study

The public example uses prepared records. Run `python run.py --config config/example.json` and `python -m pytest tests -q` after installing the dependencies. The synthetic example cannot estimate performance on the study wells.

## Authorized field workflow

Use Python 3.13 with the pinned packages in requirements.txt. Keep the original directory layout. The local bundle adds the source workbooks under 数据, the cohort configuration, config/field_sources.local.json, the restricted modules listed in [field_modules.json](../config/field_modules.json), the field tests and the frozen evidence in reproduction_inputs. Some preprocessing scripts contain site identifiers and must travel with the restricted data.

```sh
python -m pip install -r requirements.txt
python run_paper2.py full
python run_paper2.py verify
python -m pytest tests -q
```

Start with an empty output and intermediate directory in a separate copy for a clean rebuild. Keep the input bundle intact. The full command writes derived files into the working directory. To repeat only the downstream experiments after the core computation, use `python run_paper2.py submission`.

## Reading the outputs

1. The core pipeline aligns surveys and drilling reports, selects 19 natural sections in four wells and refits curvature laws by held-out well. See output/knowledge_discovery/four_well_three_interval_figures_20261101/formula/Final_regional_formula.json for the regional coefficients.
2. Complete-interval evaluation separates the three common wells from the four available upper intervals. The restart calculation uses measured position and tangent at the boundary. See replay.json under output/submission_rebuild.
3. The displacement panel rescores eight candidates. The curvature audit replays two sets of recorded rankings, enumerates all 84 three-law subsets and checks the training-load variant and four reduced-cohort refits. See displacement_panel.csv, curvature_panel.csv and paper_results.json in output/submission_rebuild. Detailed scores are under output/knowledge_discovery/eq10_audit_20261214.
4. The six main and eight supplementary figures are written as PDF and PNG to output/submission_rebuild. The earlier core plots are intermediate assets.

The field workflow requires historical operation labels, interpreted contacts, frozen predictor inputs, recorded model responses and comparison records. The manifest checks the frozen evidence. Scoring runs offline. Calling a live model again would collect a new sample. Word files and earlier exploratory trials are outside the pipeline.

## Well identifiers

The 19 validation sections are distributed across W01, W02, W03 and W04 (1, 3, 7 and 8 sections). W01–W03 have both boundaries. The five additional wells in Figure 6 are W05–W09 in plot order. They contribute log and drift contrasts only. The two groups have no wells in common.

Use the paper identifiers in output/submission_rebuild, including natural_by_well.csv, intervals_by_well.csv and refit_by_well.csv. The archived tables and intermediate computations retain their original keys. The translation in src/publication_wells.py is specific to each group. Never join published labels to archive labels directly.

## Persistence controls and along-strike error (Section S9)

After the authorized core rebuild, run `python src/paper2_persistence_audit.py` or use the submission command above. The script uses restricted field modules and verified survey files. All field outputs stay local under `output/knowledge_discovery/persistence_audit/`.

- Table S10 uses the 150 m common set in `matched.csv` with equal well weights.
- Figure 2d plots 100 × (1 − fixed_strike / single_strike) from the unrounded RMSE values in common_origins.csv. The submission command runs the persistence audit before drawing the plate.
- Table S11 uses `common_origins.csv` with equal origin weights. The strike columns compare the normal model (single), normal plus vertical restoration (vertical) and normal plus strike (fixed). Inspect `common_axes.csv` by well.
- The same 104 starts contribute at four distances. Windows overlap. The disjoint files repeat scoring with nonoverlapping starts.
- `influence.csv` changes scoring only. `refit.csv` repeats model fitting and selection. `refit_without_long_axes.csv` excludes the influential section from fitting and window evaluation.
- `rotation.csv` and `shuffle.csv` vary bedding assignments and refit the fixed structure. These are retrospective sensitivity checks.

## Bedding controls and language-model screening

Run scripts from the project root in a working copy. The public synthetic example
works without field records. These extensions require the authorized workspace,
including field preprocessing modules, matched sections, survey windows, operation
ledger and interval profiles. Keep inputs, request caches and derived tables private.

- tools/research_v1 covers rotation, recent curvature, operating conditions, disjoint
  windows, bit checks, operator search, synthetic recovery and interval transfer.
- tools/research_v2 covers the fixed-axis comparator, continuous orthotropic fit,
  tangent evolution, null simulations, matched prompts and ranking.
- Install scipy, scikit-learn, numba, threadpoolctl and requests in addition to the
  project dependencies. Only symbolic.py needs PySR and Julia.

With the field inputs and archived responses in place, run with Python from the root.
The plots can also run directly from their listed tables.

    python tools/research_v1/operation_coverage.py
    python tools/research_v1/augmented.py
    python tools/research_v2/transfer.py
    python tools/research_v2/evolution.py
    python tools/research_v2/panel.py
    python tools/research_v2/figure.py

Figure S9 reads transfer.csv, evolution.csv and disp_summary.csv in output/research_v2
and augmented.csv in output/research_v1. The companion plot tools/research_v1/plot.py
reads rotation.csv, scale_noise.csv, augmented.csv, blind/matched_pool.csv and
mapped_summary.csv under output/research_v1. Numerical assertions check the original
cohort and aggregate values. Adapt these checks for new cohorts.

Network access is disabled by default. Only for a new paid run, supply
PAPER2_ALLOW_NETWORK=1, PAPER2_LLM_BASE_URL and PAPER2_LLM_API_KEY through the
environment. For the displacement task run dispcalls.py, disp_full.py and repair.py
in tools/research_v2 before panel.py. Keep prompt templates free of field records.
New responses can differ from archived responses even for identical requests.
