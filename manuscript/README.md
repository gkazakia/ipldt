# The paper's figures, tables, and numbers

This folder holds the scripts that produced every figure, table, and number of the paper, and their outputs. The
text of the paper and of its Supplement is not included (the paper is to be submitted to JBMR Plus; the reference
is added on publication).

- `facts/`: `build_facts.py` computes every number of the main text and Table 1 from the validation records into
  `facts.json` (full precision, one key per number, with its source) and `FACTS.md` (rounded, readable);
  `make_facts_bmd_ctpo.py` does the same for the cortical-porosity module (`FACTS_BMD_CTPO.json` / `.md`; the file
  name is historical: the BMD numbers, `bmd_ipl.*`, are in `facts.json`, built from `validation/results/bmd_ipl_137/`).
- `figures/`: one script per figure (`fig1_workflow.py` ... `fig6_porosity.py`, `supp/S1_seggauss.py` ...
  `supp/S9_porosity.py`), the 300-dpi PNG and the SVG of each, and sidecars (`*_numbers.json`, `*.csv`) with every
  number the figure draws or prints and its check against `facts.json`. The files keep their own numbering: in the
  paper, `fig1_workflow`, `fig2_step1`, `fig4_dt`, `fig5_agreement`, and `fig6_porosity` are Figures 1 to 5 in that
  order, `fig3_lh` is Supplementary Figure S1, and `supp/S1_seggauss` ... `supp/S9_porosity` are the documentation
  figures D1-D9 of the repository (`docs/figures.md`). Figure numbers in this file are the paper's.
- `tables/`: the paper's Table 1 (`table1_cohort`), Table 2 (`table3_metrics`), and Supplementary Table S1
  (`tableS1_parameters`), plus `table2_modules`, a repository table that is not in the paper, each as CSV and
  Markdown (`table1_cohort.*` is written by `tables/build_table1.py` from
  `tables["cohort.table1"]` of `facts/facts.json`, `table2_modules.*` and `table3_metrics.*` by
  `figures/fig5_agreement.py`, `tableS1_parameters.*` by `tables/build_tableS1.py`, which carries the table as printed in the Supplement and stops
  if a value no longer matches the code). The last column of Table 2 (`table3_metrics`) and of
  `table2_modules`, `facts key`, is not part of the tables proper: it names the key of `facts/facts.json` (or of
  `facts/FACTS_BMD_CTPO.json`) each row is read from.

## What can be regenerated from this repository

`python tools/regenerate_paper_numbers.py` (repository root) runs, from the de-identified records in
`validation/results/` only:

| Output | Script | Inputs |
|---|---|---|
| `validation/results/porosity_AB_summary_n137.json` | `validation/porosity_AB_stats.py --set 137` | the three record sets with a porosity block |
| `facts/facts.json`, `facts/FACTS.md` (all main-text numbers, Table 1) | `facts/build_facts.py` | `records.json`, `sample_means.csv`, `from_ipl_contour_ceil_dt/`, `from_ipl_contour_ceil/`, `patella_bvtv_A/`, the two radius / tibia sets, `cohort_studies.csv`, `pooled_137_comparison.json`, `bmd_ipl_137/` (`summary.json`, `table.csv`), `ipl_printed_values_137.csv` (`sheet_ok`, for `bmd_ipl.derivation.sheet_scans`) |
| `validation/results/pooled_137_comparison.json` | `figures/pooled_statistics.py` | the records, through `fig5_agreement.py`'s loader (the independent cross-check of `build_facts.py`) |
| Table 1 | `tables/build_table1.py` | `facts.json` |
| `facts/FACTS_BMD_CTPO.json`, `.md` (pore map, Ct.Po; the pore-map rows of `table2_modules` and the Ct.Po rows of Table 2 (`table3_metrics`)) | `facts/make_facts_bmd_ctpo.py` | the porosity records, `porosity_AB_summary_n137.json`, `ipl_printed_values_137.csv`, `facts.json` |
| Figure 4, Table 2 (`table3_metrics`), and `table2_modules` (a repository table, not in the paper) | `figures/fig5_agreement.py` | the records, `facts.json`, `FACTS_BMD_CTPO.json` |
| Table S1 (as printed in the Supplement; every value checked against the code) | `tables/build_tableS1.py` | the ipldt / ipldt-UCSF source, `facts.json` |

In the validation environment (Python 3.11.15, NumPy 2.3.5, SciPy 1.15.3, numba 0.66.0) the regenerated numbers,
tables and Figure 4 sidecars are identical to the published ones, apart from the build date printed in `FACTS.md`,
`facts.json` and `figures/fig5_agreement_numbers.json` (the day of the run; set `SOURCE_DATE_EPOCH` to fix it). Other library versions can move the last
digits of floating-point statistics: with Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1 on Windows every count,
Tables 1 and 2, Supplementary Table S1, and `table2_modules` come out identical, and regression coefficients differ in
their last digits (slopes by at most 3e-15 relative, intercepts by at most 1.2e-15 absolute). Voxel totals are summed
in 64-bit integers on every platform.

## What needs data that are not public

The other figures show slices of the scans and IPL's products, or IPL's exports of dedicated test runs on the scanner. Their
scripts are included as the record of how each panel was made; they stop with a Python FileNotFoundError naming
the missing path when the data are absent (set `IPLDT_LAB_ROOT`, see `validation/datapaths.py`). They, and the `slow`
tests, name the scans by their pseudonyms (the de-identification rewrote the code as well), so they find the
laboratory's data only when it is laid out under those names. Their image caches
(`figures/cache/`, crops of patient scans) are not included.

| Figure (file) | Non-public inputs | Panels drawn from the records alone |
|---|---|---|
| 1 workflow (`fig1_workflow`) | PFJ-0be66a_R grayscale, IPL's masks, SEG, and Tb.Th map; the ORMIR-XCT periosteal mask of that scan (`IPLDT_FIG1_PRX_MASK`) | -- |
| 2 STEP 1 (`fig2_step1`) | IPL's stage exports of PFJ-0be66a_R, its grayscale | -- |
| S1 Laplace-Hamming (`fig3_lh`) | PFJ-0be66a_R grayscale and IPL's STEP-2 exports | -- |
| 3 distance transforms (`fig4_dt`) | PFJ-0be66a_R SEG, TRAB_SEG, TRAB_MASK and IPL's Tb.Th / Tb.Sp maps | -- |
| 5 porosity (`fig6_porosity`) | IPL's products of Diaphyseal/CKD/251016 and Distal/REPRO/322919 | C-F |
| D1 /seg_gauss (`supp/S1_seggauss`) | PFJ-0be66a_R grayscale and IPL's stage exports | the calibration panel (header values in the records) |
| D2 morphology (`supp/S2_morphology`) | IPL's STEP-1 exports and test-run exports (synthetic blocks, patella volumes) | -- |
| D3 STEP-1 presets (`supp/S3_step1_presets`) | grayscale and IPL's renderings of one ultradistal tibia and one ultradistal radius | -- |
| D4 contours (`supp/S4_contour`) | IPL's masks, renderings and contour files of the 21 patellae; the test-run-19 phantom exports (`IPLDT_RUN19_MIRROR`) | -- (panels D-G are synthetic but read the phantom exports) |
| D5 Laplace-Hamming padding (`supp/S5_lh`) | PFJ-0be66a_R and IPL's STEP-2 exports; the test-run-21 impulse-phantom exports | -- |
| D6 distance-transform parameters (`supp/S6_dt_params`) | PFJ-0be66a_R and IPL's parameter-sweep exports | -- |
| D7 Tb.Sp and Tb.N (`supp/S7_spacing_number`) | PFJ-0be66a_R and IPL's maps | -- |
| D8 derivation example (`supp/S8_derivation`) | the test-run-21 predictions and IPL's exports | -- |
| D9 porosity (`supp/S9_porosity`) | IPL's products of two radius / tibia scans (the patella label census of the legend is kept in `S9_porosity_numbers.json`, `patella_labels`) | J |

Since 2026-12-10, when ipldt adopted IPL's own arithmetic of the Laplace-Hamming filter, no voxel of the
segmentation differs from IPL's, so `figures/fig3_lh_verify_oslh.json` and
`fig3_lh_verify_patella.json`, which listed the differing voxels, are no longer written.

The file paths recorded in the sidecars are written relative to the repository or as `<IPLDT_LAB_ROOT>/...` for the
non-public data.
