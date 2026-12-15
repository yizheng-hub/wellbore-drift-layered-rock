# Wellbore drift in layered rock

Companion analysis code for *Physics-constrained and LLM-assisted knowledge discovery of wellbore drift during near-vertical drilling in layered rock*.

A borehole can end closer to its predicted position even if the estimated bearing is less accurate. The code evaluates both errors separately. It compares curvature laws on complete held-out wells, integrates trajectories through profiles of bedding and load, and evaluates equation shortlists under a fixed budget.

## Project layout

| Directory | Contents |
| --- | --- |
| [config](config/) | Example settings and an illustrative equation ranking |
| [data](data/) | Input guide for prepared records. Field data stay local. |
| [src/drift](src/drift/) | Curvature models, integrators, validation and synthetic generator |
| [intermediate](intermediate/) | Generated settings, input fingerprint, synthetic example and fold assignments |
| [output](output/) | Generated summary, held-out predictions and screening results |
| [tests](tests/) | Automated numerical and validation checks |

## Reproduce the paper

Use [the field workflow](docs/reproduction.md) for the complete study. With the authorized field bundle installed, run **python run_paper2.py full** from this directory. This regenerates the submission figures and checks the reported estimates. The public example below works without field files.

## Quick start

Use Python 3.11–3.13 in a virtual environment. From the repository root:

~~~bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --config config/example.json
~~~

The default configuration uses four entirely artificial wells. Each invocation of **python run.py** creates matching timestamped folders under intermediate/ and output/. Inspect sections.json and folds.json in the first folder, then summary.csv, predictions.json and screening.json in the second. Example values illustrate the interface. Recovering the published numerical results requires authorized field inputs. There are no network calls, model credentials or field records in this distribution.

## What the code does

| Module | Purpose |
| --- | --- |
| src/drift/eta.py | Projected bedding-normal response |
| src/drift/two.py | Signed normal and strike response in Eq. (10), weighted fitting and normalized trajectory integration |
| src/drift/vertical.py | Alternative vertical restoring component with a nonnegative coefficient |
| src/drift/gao.py | Transversely isotropic special case of [Gao and Liu (1990)](https://doi.org/10.7623/syxb199002011) with a training-calibrated gain |
| src/drift/validation.py | Nested well holdouts, estimated loads, scoring and exact uniform shortlist expectations |
| src/drift/trajectory.py | Continuous propagation from a vertical start and integration from a measured restart |
| src/drift/displacement.py | Eight entry-memory, dip-response and axis combinations for net displacement |

For unit tangent t and unit axis a, the response field is (a·t)[a−(a·t)t]. The regional law adds two such fields for the bedding normal and strike, each with a signed coefficient, then scales the sum by weight on bit divided by 100 kN. The fold-specific law is refitted using training wells. The fixed normal–strike fit and the procedure that selects among structures are separate outputs.

## Prepared inputs

Copy config/example.json to config/local.json and change the input value to data/sections.json. Run **python run.py --config config/local.json**. Input paths are relative to the repository root. Use an empty rankings object to skip screening. Install with **python -m pip install -e .** to use the optional module commands below, including **python -m drift --example** for the JSON schema. All positions use metres in east, north, down order. Horizontal vectors contain east and north only. Angles in input keys ending in _deg are degrees clockwise from north for azimuth, or degrees from horizontal for bedding dip.

* **sections** contains one record per screened rotary interval. The well key groups all intervals of one physical well. Each interval_id is unique. Supply length_m, initial_tangent, unit normal, dip_deg, down_dip_azimuth_deg, true_EN_m and ordered profiles covering the entire length. Each profile contains lo and hi measured depths in metres, wob in kN and rpm in revolutions per minute. Only the identity speed modulation is used for the Gao comparison.
* **edges** contains training curvature observations. Link each to well and interval_id. Supply ds in metres, unit upstream tangent t, normal, two orthonormal tangent-plane basis vectors ei and ea, their projected curvature components ki and ka in inverse metres, wob and rpm. Obtain curvature by projecting the finite tangent change divided by ds onto the upstream tangent plane. The example uses one artificial observation per section. Real sections can have many.
* Setting **estimated_load** to true in the configuration (or passing **--estimated-load** to the module) replaces each validation profile by the equal-well mean of length-weighted training loads in both validation loops. Section length, bedding and starting tangent remain known.
* For complete trajectories, call trajectory.path_predict with a profile sequence split at each target depth, a mapping of labels to target depths and a fitted model. Add normal and phi (down-dip azimuth in degrees) to each profile. The function starts vertically. For an updated forecast, pass the downstream profiles, measured tangent and model to trajectory.integrate and add the returned horizontal increment to the measured position.
* For displacement screening, use displacement.evaluate on sections prepared with the preceding report's entry load in the first profile. Pass a well-to-group mapping for spatial holdouts.

## Equation screening

The shortlist interface accepts recorded rankings without calling an external language model. N, NS and NV mean normal, normal plus strike and normal plus vertical. Suffixes 1, 2 and 0 denote linear, square-root and constant load scaling. For example, save this artificial ranking as rankings.json:

~~~json
{"example":[["N1","NS1","NV1","N2","NS2","NV2","N0","NS0","NV0"]]}
~~~

The default settings include one illustrative list. The shortlist calculation always uses supplied loads, independently of the estimated_load sensitivity setting. For a standalone comparison after editable installation run **python -m drift --rankings rankings.json --budget 3**. Each list is a permutation of all nine candidates. Within each outer fold the shortlist is scored on inner validation wells by equal-well mean endpoint error. The winning structure is refitted before outer evaluation. The uniform control averages the scores of all 84 possible three-law subsets. Rankings are repeated choices on the same wells, not independent field samples.

## Reproducibility boundary

The release begins at prepared inputs. Confidential source workbooks, identity mappings, raw trajectories, provider logs, field-specific preprocessing and manuscript production files remain outside the public repository. The tests cover validation isolation, inferred loads, agreement between integrators and the shortlist protocol. The corresponding author handles reasonable requests for study data under applicable permissions.
