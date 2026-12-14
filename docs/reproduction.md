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
