# Validation against IPL

The scripts that compared ipldt with Scanco IPL V5.42 on the paper's 137 XtremeCT II scans, and the de-identified
per-scan records they wrote. The records are enough to regenerate every number of the paper
(`python tools/regenerate_paper_numbers.py`); re-running the comparisons themselves needs the scans and IPL's
products, which are not public (see "Running the harness on your own data" below).

## The comparison

ipldt is given each scan's grayscale image and IPL's periosteal contour, with the scan's parameter set and the
settings of its script version, and runs everything downstream of the contour (STEP 1 compartments, contour
rendering, Laplace-Hamming SEG, pores, distance transforms, metrics); every stage is compared with IPL's product.
This is the comparison the paper reports, `B` in the records. Because each stage's output is identical to IPL's,
each next stage starts from exactly the input that the IPL stage received, so each stage is also tested on its own.

The harness also runs an extra check, `A` in the records: the distance-transform maps (Tb.Th, Tb.Sp, 1/Tb.N, Ct.Th)
and the cortical pore map computed from IPL's own segmentation (SEG, TRAB_SEG, CORT_SEG), compartment masks and
rendered contours. It is identical to IPL's products on all 137 scans as well; the paper does not report it
separately.

Two volumes are compared on the union of their grids by global voxel position; a stage is exact on a scan when no voxel
differs.

## Bone mineral density

The IPL evaluation stores Tb.BMD and Ct.BMD in the result database of the scanner, not in a file. For the comparison,
the IPL density command (`/voxgobj_scanco_param`, its `mean_unit`, with the database link off) was run on the scanner
on every validation scan, in the IPL compartment masks and in their contours, which IPL renders itself. ipldt derives
the same regions from the grayscale image and the IPL periosteal contour as the main validation does
(`ipldt.step1.cort_trab_separation` with the preset of the scan, `ipldt.contour.render_volume`), computes BMD with
the workflow stage `ipldt_ucsf.stages.bmd`, and is compared region by region: the voxel count, and the mean density
to the four decimals IPL prints. The arithmetic of IPL (`bmd.method ipl`, the default since ipldt 1.0.2) rounds the
mean native value down to an integer and converts it to mg HA/cm3 with the calibration of the scan in single
precision, and the BMD that IPL reports is that of the masks (`bmd.masks raw`, the default since ipldt 1.0.2); the
ORMIR-XCT `bmd_masked` value (`bmd.method ormir`, every earlier release) is recorded beside it in each region.

## The reference runs

For every scan the reference is IPL's own evaluation of that scan on the scanner, with the parameter set IPL used for
it:

- **Patellae** (21): IPL's evaluation as delivered.
- **Radius and tibia, first set** (`<OSLH_AUTO>`, 63 records): measurements whose delivered evaluation had later been
  corrected by an operator. IPL's automatic run of each was recovered from the scanner's file versions and staged as
  a folder of its own (`stage_automatic_set.py`), so the reference is the automatic run and not the corrected one.
- **Radius and tibia, second set** (`<OSLH_NOEDIT>`, 54 diaphyseal records), each staged at IPL's automatic run
  (`stage_noedit_set.py`): most are staged from the delivered files, which are that run; three that had also been
  re-evaluated with the re-evaluation script are staged from their first, automatic run.
- **Excluded**: Diaphyseal/CKD/991161 is in the first set but is left out of every aggregate: its delivered trabecular
  contour is not the one IPL's own evaluation used, so its products are not a like-for-like reference (the evidence is
  in `validate_dataset.EXCLUDED_IDS`; it is also the only scan IPL segmented with a low-pass cut-off of 0.2 instead of
  0.3). Its record is kept. The 137 scans of the paper are the 21 patellae and the 62 + 54 counted radius / tibia
  records.

## Scripts

| Script | What it does |
|---|---|
| `validate_dataset.py` | the harness for both cohorts (`--dataset oslh` for the radius / tibia scans, `--dataset patella`): the comparison (B) and the extra check (A), the pore cascade in both, per-scan records, tables and summaries |
| `validate_against_ipl.py` | the patellae's extra check A (the five maps of the 21 patellae from IPL's own segmentation and contours); writes `results/against_ipl_run/` by default |
| `validate_from_ipl_contour.py` | the patellae's comparison B (from IPL's periosteal contour), stage by stage; writes `results/from_ipl_contour_run/` by default |
| `patella_bvtv_A.py` | the patellae's BV/TV of the extra check A, with IPL's printed sheet value beside it; writes `results/patella_bvtv_A_run/` by default |
| `porosity_AB_stats.py` | pooled pore-map and Ct.Po statistics of B and A -> `results/porosity_AB_summary_n137.json` |
| `oslh_inventory.py` | inventory of the radius / tibia export (file sets, calibration, study and participant from the scan headers). Its output carries identifiers and is internal only (git-ignored) |
| `stage_automatic_set.py`, `stage_noedit_set.py` | how the two radius / tibia sets were assembled from the scanner's evaluation runs (see "The reference runs"); they read the non-public scanner fetch |
| `validate_bmd_against_ipl.py` | Tb.BMD and Ct.BMD of the 137 scans against the IPL density command; its inputs, the IPL values parsed from the scanner logs and the scan manifest, are not public (the IPL values of the compared regions are, in `results/bmd_ipl_137/table.csv`); writes `results/bmd_ipl_run/` by default (`results/bmd_ipl_137/` is the published run) |
| `datapaths.py` | where the non-public data live (`IPLDT_LAB_ROOT` and the per-location variables) |
| `result_sets.py` | the names of the two radius / tibia result sets the paper is built from |

## Results (`results/`)

| Path | Content |
|---|---|
| `records.json`, `sample_means.csv` | the patellae's extra check A: 105 map comparisons (21 x 5) and the per-subject metrics |
| `from_ipl_contour_ceil_dt/records/*.json`, `summary.md` | the patellae's comparison B, every stage (the run the paper reports) |
| `from_ipl_contour_ceil/records/*.json` | the SEG-only run of the same comparison (cross-check of the SEG stage) |
| `patella_bvtv_A/records.json` | the patellae's BV/TV of the extra check A |
| `porosity_AB_patella/records/*.json` | the 21 patellae in the radius / tibia harness (pores in B and A) |
| `<OSLH_AUTO>/records/*.json` | the first radius / tibia set: 63 records, 62 counted (see "The reference runs") |
| `<OSLH_NOEDIT>/records/*.json` | the second radius / tibia set: 54 diaphyseal records |
| `bmd_ipl_137/table.csv`, `summary.md`, `summary.json` | Tb.BMD and Ct.BMD per scan: the IPL value, the ipldt value and the voxel count of each region (raw masks and rendered contours), and the ORMIR-XCT value in each |
| `porosity_AB_summary_n137.json`, `pooled_137_comparison.json` | pooled statistics, regenerated by `tools/regenerate_paper_numbers.py` |
| `ipl_printed_values_137.csv` | IPL's printed Ct.Po per scan (`id, cohort, site, excluded, sheet_ok, sheet_type, Ct_Po`), transcribed from IPL's result sheets by an internal parser that is not released because it reads identifiers |
| `cohort_studies.csv` | the study of each scan (the study token of the scan header) |

The names `<OSLH_AUTO>` and `<OSLH_NOEDIT>` are set in `result_sets.py`.

### Record format

Each record of `validate_dataset.py` holds: `id` (for example `Diaphyseal/CKD/251016`), `tag`, `group`, `base` (the
pseudonymized file identifier of the measurement), `meta` (region, bone, site index, study label), `grey` (grid and element
size), `inputs` (type, dimensions and position of each IPL file used; no paths), `preset` (the STEP-1 parameter set),
`variants` (the evaluation-script variant read from IPL's processing logs), `seg_variant_used` (the SEG assembly order
used; see below), `A` and `B` (per-map mismatch counts, supports, grids, the sparse joint histograms and coordinates of
differing voxels, metrics of both sides, timings), `porosity` (pore maps and Ct.Po in A and B), `inventory` (the
study, a pseudonymous participant code, region, bone, site, the pseudonymized measurement number, the calibration, and `plan.status`,
the inventory's classification of the measurement's delivered export, for example `manual-correction` for the first
set; the record itself is the automatic run), `notes` and `warnings`.

`seg_variant_used.rule` is the `--seg-variant` option of the run and `seg_variant_used.supdim` the `/sup` block
numbers used. Every published record uses `--seg-variant auto`, the harness's default: each scan's SEG is assembled
in the order its IPL processing log records (`seg_variant_used.value`, with the evidence in
`seg_variant_used.proclog`). 54 radius and tibia scans were evaluated with an earlier version of the evaluation
script, which restricts the thresholded image to the block of `/sup -supdim_numbers 4 4 1`, labels its
components there before any contour is applied, without the periosteal mask (`gobj_first`, supdim 4 4 1), and
computes Tb.Th on the trabecular segmentation's own bounding box (`trab_th_grid_rule` `tight`, read from the
grid of IPL's TRAB_TH map); the other 83 with Script 32 (`periosteal_first`, no `/sup`, the SEG box: the
package's defaults).
`--seg-variant periosteal_first` or `gobj_first` forces one order and `--supdim` the block numbers; `--seg-variant
best` is a diagnostic that picks the order whose SEG agrees better with IPL's. `variants.lh_engine` records the
Laplace-Hamming engine: `ipl`, IPL's own arithmetic (`ipldt.laplace_hamming`), in every published record.

### Identifiers and de-identification

The records were written by the harness on the laboratory's data and de-identified for publication by
`tools/deidentify_results.py`: the patient-name field, scan and evaluation dates and times, file paths, file times and
checksums, contour-file timelines, scanner paths and header dumps are removed, and each participant code carried in
the radius / tibia scan headers is replaced by a keyed pseudonym (`<study>-<6 hex digits>`; the key is kept by the
authors). The scan identifiers get keyed pseudonyms from the same key, consistently in file names, records, tables,
figure sidecars, documentation and the comments and tests of the code: the scanner's measurement number of a
radius / tibia record (`<region>/<study>/<measurement>`) becomes six digits, the study's knee identifier of a patella
becomes `PFJ-<6 hex digits>_<L|R>` (both knees of a participant share it) and the scanner's file identifier (`base`)
becomes `X` and seven digits. No scan identifier is kept as it is: the paper prints none (`PRINTED_BY_THE_PAPER` in
the tool is empty, and its `stage` checks that against the paper). The same tool's `verify`
command scans a whole tree for identifiers, vendor material, local paths and references to internal material. The
published harness writes the study label instead of the name and file names instead of paths, but its raw output
should still be treated as internal until it has been through the de-identification.

## Running the harness on your own data

The harness reads one folder per measurement with IPL's exported products. Point it at your data with `--root` or the
variables of `datapaths.py`, and write into a new results folder. The published record folders under `results/` (and
`results/records.json` / `sample_means.csv`) are protected: every script refuses, before writing anything, a
`--results` that is or lies inside one of them unless `--allow-overwrite-shipped` is given.

```bash
python validation/validate_dataset.py --dataset oslh --root <folder> --results validation/results/my_run --subjects Distal/CKD/345857
python validation/validate_against_ipl.py --root <patella folder> --results validation/results/my_patella_A
python validation/validate_from_ipl_contour.py --root <patella folder> --results validation/results/my_patella_B
python validation/patella_bvtv_A.py --root <patella folder> --results validation/results/my_patella_bvtv
```

`python validation/validate_dataset.py --help` lists the options (configurations, back end, Laplace-Hamming variants,
exclusions). The layouts the harness expects are described in its docstring.
