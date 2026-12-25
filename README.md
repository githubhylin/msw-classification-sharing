# Linking detailed municipal solid waste surveys and routine operational sampling – data and code

Data and code for the paper on physical (PF) versus LHV-based (HF) grouping of municipal solid waste, information
retention of group LHV coefficients, and shared diagnosis of operational records through a common fine-category
correspondence. All tables, figures and the Supplementary Data workbook are produced from the scripts in `src/`.

[Open in Colab](https://colab.research.google.com/github/githubhylin/msw-classification-sharing/blob/main/RCR_reproduce.ipynb) · GitHub: https://github.com/githubhylin/msw-classification-sharing · Zenodo DOI: [10.5281/zenodo.25618111](https://doi.org/10.5281/zenodo.25618111)

The notebook `RCR_reproduce.ipynb` is saved with its outputs (main tables and Figs. 3, 4 and S1–S4), so the results can be viewed on GitHub without running any code; its sections follow Sections 3.1–3.3 of the paper and Sections S1–S4 of the Supplementary Material.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py --tables   # rebuild tables and figures from the result files in results/ (under a minute)
python run_all.py --quick    # whole chain with 100 replicates (about 6 min; values differ slightly from the paper)
python run_all.py            # whole chain as in the paper, 1000 replicates (about 40 min on 2 cores)
```

The random seed (20261107) is fixed in `src/core.py`; a full run reproduces the reported values exactly.
Python 3.13 with numpy 2.5, pandas 3.0, scipy 1.18 (linear programmes solved with HiGHS via `scipy.optimize.linprog`)
and matplotlib 3.11 were used; the minimum versions in `requirements.txt` also run the code.

## Steps and outputs

| Script | Paper section | Output (in `results/`) | Tables and figures |
|---|---|---|---|
| `a1_correspondence.py` | 2.2, 3.1 | `sec31/` correspondence audit, common units, conversion factor | Table 1, Tables S1–S3, Fig. S1 |
| `a2_retention.py`, `fig3.py` | 2.3, 3.2 | `sec32/` information retention, prediction bias, group members | Tables S4, S6, S7, Fig. 3 |
| `fig1.py` | 1, 2.1 | `figs/` conceptual framework | Fig. 1 |
| `fig2.py` | 2.1 | `figs/` data-alignment schematic | Fig. 2 |
| `s0_alpha0.py` | 2.4, Text S2.1 | `calibration/` α₀ calibration, rare-category comparison | Table S5 |
| `s1_units.py` | 2.4 | `units30.csv`, `units30_gotze_weights.csv` (30 computing units, 13 PF×HF cells) | Table S9 (inputs) |
| `s2_mc.py` | 2.4 | `mc/groups_*.csv.gz`, `mc/compat_*.csv` (group diagnoses SS and NE per replicate) | – |
| `s3_truth_eval.py` | 2.4, 3.3 | `truth_eval/` cell scores, tracing scopes, truth-based evaluation | Tables S8, S10–S13, Fig. 4c |
| `s4_bounds.py` | 2.4, 3.3 | `mc/cell_bounds_a100.csv.gz` (cell share bounds; Charnes–Cooper LHV bounds) | Fig. 4a,b, Table S8 |
| `s5_alpha.py` | Text S4.5 | `truth_eval/T8_alpha_sensitivity.csv` | Table S14 |
| `s7_workbook.py` | – | `RCR_S_Supplementary_Data.xlsx` (sheet-to-table map in its README sheet) | Supplementary Data |
| `fig4.py`, `figS2.py`, `figS3.py`, `figS4.py` | 3.3, S4 | `fig4/`, `figs/` | Fig. 4, Figs. S2–S4 |

Earlier versions of the figure scripts are kept in `src/legacy/previous_versions/` and the corresponding images in `results/legacy_figures/`; they are not used by `run_all.py`.

`core.py` holds the shared settings and routines (sampling, confidence intervals, the four linear programmes, cell
scores). `src/legacy/rcr33.py` provides the unit construction used by `s1_units.py`.

## Method in brief

* **Units and truth.** 30 computing units (Riber categories with a Götze correspondence; Wood excluded; the
  many-to-many block R5+R6 merged) in 13 PF×HF cells. Historical values: Riber dry shares p and dry LHV h.
  Truth: Edjabou dry shares q and Götze dry LHV h* (main scenario); control scenario keeps h.
* **Records.** Monthly composition from Dirichlet(α₀·q), α₀ = 100 (calibrated to routine incinerator sampling;
  sensitivity 55, 300, 1844); quarterly group LHV from the first month's sample with Götze analytical error;
  PF and HF records drawn independently; n = 12–240 composition records per grouping; 1000 replicates.
* **Diagnosis (observations and historical data only).** 95 % t intervals of accumulated records; SS = own group
  coefficient outside the interval; composition compatibility LP; NE = group LHV constraint infeasible with
  historical fine-category LHV under shared share constraints; cell LHV bounds by Charnes–Cooper LPs.
  Side score NE = 2, SS only = 1; cell score = PF + HF side; tracing scopes at score ≥ 4, 3, 2.
* **Evaluation (truth used post hoc only).** Main-impact cells |ΔHC| > 5 %; traced mass M, coverage B, E = B/M.

## Data

`data/` holds the compiled input tables, with column-level sources in `data/SOURCES.csv`:
`riber48.csv`, `gotze52.csv`, `mapping.csv` (from Edjabou et al. 2021, Riber et al. 2009, Götze et al. 2016b),
and `bali/bali_monthly_reports.csv` (public monthly reports of
the Bali incinerator, New Taipei City, with report URLs). Please cite the original publications when using these
tables; the original articles and supplementary files are not redistributed.

## Licence

Code: MIT. Compiled data tables: CC BY 4.0.
