# ipldt and ipldt-UCSF

**ipldt** is an open-source Python reimplementation of the bone morphometry evaluation that Scanco's Image Processing
Language (IPL V5.42) runs on XtremeCT II HR-pQCT scans: the Laplace-Hamming variant of the manufacturer's standard
evaluation script, from the periosteal contour to the trabecular and cortical metrics. **ipldt-UCSF** is the workflow
built on it: one command from a Scanco AIM to masks, segmentation, the cortical pore map, distance-transform maps,
and a report, with manual correction of the masks in 3D Slicer and re-entry from the corrected masks.

| Stage | What ipldt reimplements |
|---|---|
| AIM input / output | Scanco AIM reading (v020; v030 for IPL's float images) and v020 writing, calibration from the processing log (`ipldt.io`) |
| Periosteal contour | taken from ORMIR-XCT's autocontour, or supplied (e.g. IPL's own contour) |
| Compartment separation | Script 32 / 33 STEP 1: `/seg_gauss`, the chamfer morphology, the connected-component commands, `/gobj_maskaimpeel_ow` (`ipldt.step1`, `ipldt.ipl_ops`) |
| Contour rendering | `/togobj_from_aim -curvature_smooth 1` + `/gobj_to_aim` (`ipldt.contour`) |
| Segmentation | `/fft_laplace_hamming` with IPL's own arithmetic (`ipldt.laplace_hamming`), normalization, and threshold, assembled into IPL's SEG (`ipldt.ormir`) |
| Cortical pores | the pore-extraction cascade of Burghardt et al. (Bone 2010) with `/hysteresis_threshold` (`ipldt.porosity`) |
| Distance transforms | `/dt_thickness`, `/dt_spacing`, `/dt_number`: IPL's sphere fitting (Hildebrand and Rüegsegger 1997), CPU (numba) or GPU (CuPy) with identical results (`ipldt.core`) |
| Metrics | BV/TV, Tb.Th, Tb.Sp, Tb.N, and Ct.Th (`ipldt.ormir`, `ipldt_ucsf`); Ct.Po from the pore map (`ipldt.porosity`); Tb.BMD and Ct.BMD in the arithmetic of IPL (`ipldt.ormir.ipl_density`; ORMIR-XCT `bmd_masked` with `bmd.method=ormir`) |

Two command-line entry points run the whole chain on a scan. They differ in what else they offer, and in one detail
of the segmentation: `ipldt-ucsf` masks the Laplace-Hamming segmentation with the rendered periosteal contour, as IPL's
evaluation does, and `ipldt-pipeline` with the autocontour's raw raster (the parameter `seg.periosteal_mask`, see
"Parameters"), so their SEG and cortical segmentation (and what is computed from them) can differ by a few voxels;
they agree exactly when rendering leaves the periosteal raster unchanged.

| | `ipldt-ucsf run` (the workflow) | `ipldt-pipeline` |
|---|---|---|
| Periosteal contour | ORMIR-XCT autocontour, or a mask given with `--periosteal` | ORMIR-XCT autocontour, or a mask given with `--periosteal` |
| Compartments, SEG, Tb.Th / Tb.Sp / Tb.N / Ct.Th maps, BV/TV, BMD | yes | yes |
| Cortical pore map and Ct.Po | yes (`--no-porosity` skips them) | yes (`--no-porosity` skips them) |
| Masks, SEG, pore map, and maps written as | NIfTI, or AIM with `--map-format aim` | NIfTI, or AIM with `--map-format aim` |
| Also written | report (JSON, CSV, Markdown), the parameter set, the grayscale in HU, the 3D Slicer segmentation, a preview | report (JSON, CSV), the parameter set |
| Parameters (`--params FILE`, `--set STAGE.NAME=VALUE`) | every stage | every stage |
| Correction in 3D Slicer and re-entry (`ipldt-ucsf redo`) | yes | no |

Both run the cortical pore cascade on the grid IPL runs it on: IPL's render grid of the cortical contour (the grid
IPL's `/gobj_to_aim` renders the contour onto), which `ipldt.porosity.render_grid` predicts from the rendered contour
alone. Per in-plane axis the grid runs from the contour's lowest coordinate minus 2, clipped at 0, to the largest
over the contour's slices of (the slice's highest coordinate, plus 1 when the slice's extent is even) plus 2; in z it
spans the contour's slices; where it reaches past the input AIM it is zero-padded. The cascade runs there on the
rendered cortical contour and the cortical segmentation, and the pore map is pasted back onto the input AIM's grid
(the reports record the grids). The grid matters because the cascade's slice-wise steps measure every component
against the non-bone voxels of its slice in the grid they run on. On the 137 validation scans the predicted grid is
IPL's own render grid on 137 of 137, and with IPL's rendered cortical contour and cortical segmentation as the
inputs, run through the workflows' code, the pore map is identical to IPL's on all 116 radius and tibia scans and
all 21 patellae; run on the plain grid of the input AIM instead, as the code did before this rule, it differed from
IPL's on 4 of the 137 (`ipldt_ucsf/README.md`, "The pore map's grid").

## How it was derived

ipldt was built without IPL's source code or binaries; nothing in IPL was decompiled or disassembled. Its rules come
from the published algorithms, IPL's command documentation and per-command help, the evaluation scripts the
manufacturer supplies with the scanner (they fix which commands run, in which order, and with which parameters), the
processing log IPL writes into each output file, the intermediate products IPL can export, and the values IPL prints
(its result sheets, the output of its density command). Each candidate rule
was then checked against IPL treated as a black box, on synthetic phantoms designed so that competing rules give
different answers and on real scans with a single option changed per run. The expected output was written down
before every scanner run, and a rule was kept only when IPL's export, or the value IPL printed, matched it exactly. `docs/derivation.md`
describes the procedure, with one worked example.

## Documentation

The folder `docs/` holds the implementation notes that the paper summarizes: `implementation.md` (how every stage
reimplements its IPL commands, with every parameter value and convention, and the modules' agreement with IPL),
`derivation.md` (how the rules were derived, with a worked example), `environment.md` (software environment and
runtime), and `figures.md` (the parameter atlas, Figures D1-D9, one panel per parameter or rule).
`manuscript/tables/tableS1_parameters.md` lists the parameters with the IPL option each corresponds to (`ipldt-ucsf params --describe` lists all of them).

## Agreement with IPL

The products of every stage were compared with IPL's own on 137 XtremeCT II scans (21 patellae and 29 each of the
ultradistal radius, ultradistal tibia, diaphyseal radius, and diaphyseal tibia), by counting the voxels on which they
differ. ipldt was given each scan's grayscale image and IPL's periosteal contour, with the scan's parameter set and
the settings of its script version, and ran everything downstream of the contour; the product of every downstream
stage was compared with IPL's. Each is identical to IPL's on all 137 scans, so each stage also started from exactly
the input that the IPL stage received and was tested on its own. Tb.BMD and Ct.BMD, in the trabecular and cortical
masks (the regions of the BMD that IPL reports), were compared with the IPL density command, run on the scanner on the
same scans (the IPL evaluation keeps BMD in the result database of the scanner):
equal on all 137 scans, with the same voxel counts. The results are reported in the paper, and
`validation/README.md` describes the comparison and an extra check that the validation records also hold.
Every number of the main text, its tables, and its agreement figure is regenerated from the per-scan validation records
in this repository (`manuscript/facts/FACTS.md` and `facts.json` list them with their sources), and Supplementary
Table S1 is checked against the code; the numbers printed in the legends of the image figures are recorded in the
figures' `*_numbers.json` sidecars (see "Regenerating the paper's numbers").

## Installation

Python 3.10 or later; NumPy, SciPy, and numba are the only required dependencies.

```bash
pip install "ipldt @ git+https://github.com/gkazakia/ipldt"                 # the engine
pip install "ipldt[ucsf] @ git+https://github.com/gkazakia/ipldt"           # + ipldt-UCSF (ITK, SimpleITK, ORMIR-XCT)
pip install "ipldt[ucsf,gpu] @ git+https://github.com/gkazakia/ipldt"       # + CuPy for the GPU back end
```

or, from a clone, `pip install -e ".[ucsf]"`. Extras: `io` (ITK with its Scanco IO module, SimpleITK), `ormir`
(ORMIR-XCT, which needs Python 3.11 or later), `ucsf` (io + ormir + matplotlib), `gpu` (CuPy for CUDA 12), `test`
(pytest), and `paper` (the validation and figure scripts). The validation ran with Python 3.11.15, NumPy 2.3.5,
SciPy 1.15.3, numba 0.66.0, CuPy 14.2.0, ITK 5.4.6, SimpleITK 2.5.5, and ORMIR-XCT 1.1.0. To install those versions
in a new conda environment, run `conda env create -f environment.yml` in a clone, then `conda activate ipldt` (the
CPU back end; the file has a line to uncomment for CuPy).
Processes sharing one GPU take turns in its GPU sections (on Windows those of one login session, elsewhere those that
use the same temporary folder; see `docs/environment.md`). The lock, one per device, kept the NVIDIA driver from
faulting when several processes ran at once; `IPLDT_GPU_LOCK=0` switches it off, and results are the same either way.

## Quick start

The whole workflow on one scan:

```bash
ipldt-ucsf run SCAN.AIM out/ --site tibia          # masks, SEG, pore map, Tb.Th / Tb.Sp / Tb.N / Ct.Th maps, Ct.Po, BMD,
                                                   # report, Slicer files (NIfTI; --map-format aim for AIMs)
ipldt-ucsf redo SCAN.AIM out/ --trab out/SCAN_compartments.seg.nrrd   # re-enter after correcting the trabecular mask in 3D Slicer
ipldt-ucsf batch results/ a.AIM b.AIM c.AIM        # several scans, with batch_summary.csv
ipldt-ucsf params --describe                       # every parameter, its default and the IPL option it corresponds to
ipldt-ucsf --help
ipldt-pipeline SCAN.AIM out/ --site tibia --map-format aim   # the same chain, without the Slicer files and re-entry, as AIMs
```

The single IPL commands:

```bash
ipldt-dt-thickness TRAB_SEG.AIM TRAB_TH.nii.gz --gobj TRAB_MASK.AIM   # /dt_thickness with the trabecular contour
ipldt-dt-spacing   SEG.AIM TRAB_SP.nii.gz --gobj TRAB_MASK.AIM
ipldt-dt-number    SEG.AIM TRAB_1N.nii.gz --gobj TRAB_MASK.AIM
ipldt-ipl-morphometry --help                                          # all maps and IPL's statistics from IPL's files
```

These reproduce IPL when given IPL's own files, which IPL stores on the bounding box of the segmentation. The distance
transforms count the faces of the grid as object, so a map depends on the box it is computed on: `ipldt-ucsf` and
`ipldt-pipeline` compute their maps on that box but write SEG and TRAB_SEG on the input AIM's grid, so to recompute
their maps from those files (Tb.N shows the difference most), cut the file to the bounding box of its set voxels first
(`ipldt.ipl_ops.bounding_box_cut`).

From Python, on IPL's exports of one scan:

```python
from ipldt import read_aim, align_to, render_volume, dt_thickness, dt_spacing, cort_trab_separation, TIBIA

seg = read_aim("SEG.AIM")                  # IPL's segmentation: cortical 127 + trabecular 126
trab_seg = read_aim("TRAB_SEG.AIM")        # its trabecular part, cropped to the trabecular contour (SEG grid)
mask = read_aim("TRAB_MASK.AIM")           # the raw trabecular mask, stored on its own grid
# the contour as IPL renders it: the mask rendered on its own grid, placed on the SEG grid by global position
G = align_to(dict(data=render_volume(mask["data"] > 0).astype("uint8"), dim=mask["dim"], pos=mask["pos"]),
             seg["dim"], seg["pos"]) > 0
th = dt_thickness(trab_seg["data"] > 0, gobj={"rendered": G}, voxel_size_mm=0.0607)
print(th.report["Th_mm"])                  # Tb.Th as IPL's evaluation script computes it; th.map: diameters in voxels
sp = dt_spacing(seg["data"] > 0, gobj={"rendered": G}, voxel_size_mm=0.0607)   # Tb.Sp and Tb.N use the whole SEG

grey = read_aim("SCAN.AIM"); per = read_aim("PERIOSTEAL.AIM")    # grayscale and rendered periosteal contour
r = cort_trab_separation(grey, per, TIBIA)                       # r["cort"], r["trab"]: IPL's CORT_MASK / TRAB_MASK
```

**Tb.Th has two definitions.** IPL's evaluation script takes Tb.Th on TRAB_SEG, as above, and the paper's comparison
with IPL uses that definition. ipldt-UCSF and `ipldt-pipeline` report Tb.Th on the whole SEG inside the trabecular
contour, which measures a trabecula cut by the endocortical boundary at its full width; the scripts' definition is
computed by `ipldt-dt-thickness` on TRAB_SEG, `ipldt-ipl-morphometry --trab-seg`, or
`ipldt.ormir.ipl_morphometry(..., trab_seg=...)` (`dt_thickness` itself takes either object), and the two workflows
report it with `--set morphometry.tbth_object=trab_seg`. On every validation scan, Tb.Th on the whole SEG was higher
than on TRAB_SEG. On the 116 radius and tibia scans it was higher by 0.010 mm (5.2%) on average: by 1.4% at the
ultradistal radius, 1.3% at the ultradistal tibia, 12.5% at the diaphyseal radius, and 5.4% at the diaphyseal tibia;
the largest difference was 0.060 mm, and the largest relative difference 33.9%. On the 21 patellae it was higher by
1.4% on average and by at most 2.7%. The radius and tibia values are `TbTh_wholeseg` in `manuscript/facts/facts.json`,
and the patella values come from `TbTh` and `TbTh_old` in `validation/results/records.json`. The two definitions are
not interchangeable, so state which one you report (`ipldt_ucsf/README.md`, "Tb.Th").

**Privacy note.** An AIM written by `ipldt.write_aim`, and so every AIM that `ipldt-ucsf` and `ipldt-pipeline` write
with `--map-format aim`, carries the input AIM's header and processing log, which name the patient and the scan
dates. Write NIfTI (the default of the command-line tools) or remove the header before sharing outputs.

## Parameters

Every tunable value of every stage is a parameter that you can change, and **the defaults are the configuration that
was validated against IPL**. The parameters keep IPL's names and values: the tibia (Script 32) and radius (Script 33)
presets of STEP 1, the contour rendering, the Laplace-Hamming filter and threshold, the SEG assembly, the
distance-transform parameters (ridge_epsilon 0.9, assign_epsilon 0.5, peel_iter -1, version 3), the objects and grids
of the dt stage, and the pore cascade. Two defaults depart from IPL's evaluation on purpose, and for each the value
compared with IPL is IPL's own: both workflows report Tb.Th on the whole SEG (`morphometry.tbth_object=seg`; the
paper compares IPL's definition, `trab_seg`, see "Tb.Th has two definitions" above), and `ipldt-pipeline` masks the
segmentation with the periosteal raster (`seg.periosteal_mask=raw`; IPL's evaluation, `ipldt-ucsf`, and the paper
use the rendered contour, `rendered`). The parameters are held by `ipldt.params.Parameters`, one checked block per
stage, 107 in all, each named `STAGE.NAME`:

| Stage | What it holds |
|---|---|
| `autocontour` | ORMIR-XCT's periosteal autocontour (`AutocontourKnee`'s periosteal settings and the component) |
| `calibration` | density slope, intercept, mu scaling, and mu of water (default: the AIM's own) |
| `step1` | Script 32 / 33 STEP 1: the preset values and the script's other literals |
| `render` | the contour rendering (`min_vertices`) |
| `lh` | `/fft_laplace_hamming`, `/norm_max`, and `/threshold` (in permille), the element sizes, the padding, the arithmetic (`engine`: IPL's own, or SciPy's FFT), the border |
| `seg` | the SEG assembly: component sizes, masks and their peel, order, the earlier script version's support (`supdim`), labels |
| `dt` | `/dt_thickness`, `/dt_spacing`, `/dt_number` |
| `morphometry` | the objects of Tb.Th, Ct.Th, and BV/TV, the maps computed, the grids, the voxel size of the statistics |
| `porosity` | the pore cascade (slice fractions, component bounds, hysteresis, grid) and the Ct.Po definition |
| `bmd` | the BMD arithmetic (`method`: `ipl`, the default since 1.0.2, or `ormir`) and the region it is averaged in (`masks`: `raw`, the compartment masks, the default since 1.0.2, or `rendered`, their rendered contours) |
| `output` | the value written into the masks |

```bash
ipldt-ucsf params                          # the complete default set as JSON (--site radius for the radius preset)
ipldt-ucsf params --describe               # a table: name, value, default, IPL option, what it does
ipldt-ucsf run SCAN.AIM out/eps05 --set lh.laplace_eps=0.5 --set seg.cc_min_trab=100
ipldt-ucsf params --set lh.laplace_eps=0.5 --out my_params.json
ipldt-ucsf batch results/ a.AIM b.AIM --params my_params.json
ipldt-ucsf run SCAN.AIM out/again --params out/eps05/SCAN_parameters.json    # repeats that run exactly
ipldt-pipeline SCAN.AIM out/ --site radius --set porosity.slice_fraction=0,10
ipldt-pipeline --print-params --describe
ipldt-dt-thickness TRAB_SEG.AIM TRAB_TH.nii.gz --gobj TRAB_MASK.AIM --set dt.ridge_epsilon=0.8   # the dt stage only
```

```python
from ipldt_ucsf import run
from ipldt.params import Parameters
from ipldt.ormir import run_pipeline

run("SCAN.AIM", "out/eps05", parameters={"lh.laplace_eps": 0.5, "step1": {"close2": 40}})   # overrides
run("SCAN.AIM", "out/p10", parameters=Parameters.defaults("radius").override({"porosity.min_pore_voxels": 10}))
report = run_pipeline("SCAN.AIM", "out/x", parameters="my_params.json")                    # a JSON file
report["parameter_set"]["non_default"]    # [] for the validated defaults; the complete set is in ["values"]
```

- **Precedence**: the site preset (`--site tibia|radius`) < a parameter file (`--params FILE`, JSON) < the dedicated
  flags (such as `--ridge-epsilon` or `--lh-voxel-size`) < `--set STAGE.NAME=VALUE` (repeatable). A file may hold only
  the values to change, nested (`{"lh": {"laplace_eps": 0.5}}`) or dotted (`{"lh.laplace_eps": 0.5}`), or a complete
  set as `ipldt-ucsf params` prints it (a run's `<base>_parameters.json` or its report works too); a complete set is
  its preset plus its changes, so it repeats its run. The single dt commands take the `dt` stage only. An unknown
  name or a value of the wrong type, out of range, or not among a parameter's choices is a usage error (exit 2) that
  lists the valid names; in Python every block is checked where a set is built.
- **Provenance**: every report records the complete effective parameter set, the names that differ from the
  validated defaults, where the values came from (`sources`: the site preset, the `--params` file, the dedicated
  flags, and the `--set` names), and a one-line statement (`report["parameter_set"]`; the Markdown report of
  `ipldt-ucsf` opens with it), and every run writes `<base>_parameters.json`. A value whose step did not run (for example an
  `autocontour` value when the periosteal contour is given) is not applied: it is warned about and listed as
  `not_applied`. A redo starts from the run's recorded parameters.
- **What was validated**: the defaults of the IPL-derived stages (STEP 1, the contour rendering, the Laplace-Hamming
  segmentation, the SEG assembly, the dt stage, the pore cascade, BMD) are the configuration compared with IPL in the
  paper, except for the two deliberate departures above, where the paper compared IPL's own value (Tb.Th on
  TRAB_SEG, `morphometry.tbth_object=trab_seg`; the rendered periosteal contour, `seg.periosteal_mask=rendered`).
  A report's statement names the departures in effect, and a run that sets either parameter to IPL's value is
  reported as using IPL's own choice; likewise `seg.order=gobj_first` with `seg.supdim=4,4,1`, the SEG assembly of
  an earlier version of the evaluation script, and with them `morphometry.tbth_grid=tight`, that version's Tb.Th box
  (the trabecular segmentation's own bounding box), compared with IPL on the 54 validation scans evaluated with it. Any
  other **non-default value is not validated against IPL**: a run with one says so in its report, and values that no IPL export confirms (such as a `/seg_gauss` sigma other than 2) are also warned about as unverified.
  The periosteal autocontour comes from ORMIR-XCT at ORMIR-XCT's defaults, which were not compared with IPL. BMD uses the
  arithmetic of IPL in the compartment masks (`bmd.method=ipl`, `bmd.masks=raw`, the defaults since 1.0.2), compared
  with the IPL density command on the 137 validation scans; `bmd.method=ormir`, the ORMIR-XCT `bmd_masked` of every
  earlier release, differs from IPL by up to 0.21 mgHA/cm3 in the same masks (`validation/results/bmd_ipl_137/summary.md`).
  A complete parameter set (a run's `<base>_parameters.json`, a report's `parameter_set`, the output of
  `ipldt-ucsf params`) or a run folder written before `bmd.method` existed is read with `bmd.method=ormir` and, if it
  names no `bmd.masks`, with `bmd.masks=rendered`; a partial parameter file keeps the new defaults.
- With `lh.engine=fft`, `bmd.method=ormir`, and `bmd.masks=rendered`, and no other override, every output volume and
  every measured value is identical to what it was before the parameters could be changed (checked on eleven real
  scans through both workflows before 1.0.2, whose two BMD settings run the BMD code of the earlier releases
  unchanged); the report lists them as non-default values. A parameter set or run folder written before `lh.engine` existed is read with
  `lh.engine=fft`, so `--params` and `ipldt-ucsf redo` repeat that run. The default since 2026-12-10, `lh.engine=ipl`,
  IPL's own arithmetic of the Laplace-Hamming filter, moves a few voxels across the threshold on some scans
  relative to that output, and with them the segmentation, the maps, and the metrics; with it, the segmentation equals IPL's on all
  137 validation scans, each assembled in the order of the script version its IPL log records (`seg.order`,
  `seg.supdim`; the defaults are Script 32's). Fixed rules of IPL's commands that have no setting in IPL either, and
  IPL options of which only the observed setting is implemented, are not parameters; Supplementary Table S1 gives the
  defaults apart from the two departures above, and `ipldt-ucsf params --describe` lists every parameter that can be
  changed.

## Tests

```bash
pip install -e ".[ucsf,test]"      # Python 3.11+; on Python 3.10, ".[io,test]" (the ORMIR-XCT tests then skip)
pytest -m "not slow"               # synthetic phantoms; add the gpu extra for the CuPy tests (they skip without CUDA)
```

The `slow` tests and a few others compare against IPL's exported products of real scans and of dedicated test runs on
the scanner, which are not public; they skip when the data are absent. Laboratory users point
`IPLDT_LAB_ROOT` at the data folder (`validation/datapaths.py` lists the layout and the per-location variables). The
de-identification rewrote the code and tests as well, so they name the scans by their pseudonyms and find the data
only when it is laid out under those names and that layout; with the scanner's own names the real-data tests skip and
the image-figure scripts stop.

## Regenerating the paper's numbers

```bash
pip install -e ".[paper]"
python tools/regenerate_paper_numbers.py
```

rebuilds, from the de-identified per-scan records under `validation/results/` and with no other data, the facts sheet
(`manuscript/facts/facts.json`, `FACTS.md`), the cortical-porosity facts (`FACTS_BMD_CTPO.json`), Table 1
(`table1_cohort`), Table 2 (`table3_metrics`), Supplementary Table S1 (`tableS1_parameters`; as printed, every value
checked against the code), the repository table `table2_modules` (not in the paper), and Figure 4 (`fig5_agreement`).
The figures that show images (Figures 1, 2, 3, and 5, Supplementary Figure S1, and the documentation figures D1-D9)
need the scans and IPL's products and cannot be redrawn from this repository; their PNG / SVG files and
`*_numbers.json` sidecars are the record. `manuscript/README.md` maps every figure, table, and fact to its script and
inputs (figure and table numbers in this README and there are the paper's; the files keep their own numbering), and
`validation/README.md` describes the validation harness and the record format.

## What is not in this repository, and why

- **Scans and images.** The grayscale reconstructions are patient images and are not shared, and neither are the
  masks, maps, and crops derived from them, with one exception: one patella's grayscale image and IPL's products for
  it, de-identified, are to be deposited at Zenodo (see "IPL's products of the validation scans" below). The
  validation records carry voxel counts, statistics, and voxel coordinates, not images. The figures of the paper are
  included as they are in the manuscript, except Figure 4 (`fig5_agreement`), which `tools/regenerate_paper_numbers.py`
  redraws from the de-identified records (the same data; overlapping markers can be drawn in a different order than in
  the manuscript's file).
- **Identifiers.** The records were de-identified with `tools/deidentify_results.py`: no names, birth dates, scan or
  evaluation dates and times, scanner paths, or header dumps. The participant codes that the radius and tibia scans
  carry in their headers, the patellae's study codes, the scanner's measurement numbers, and the scanner's file
  identifiers are all replaced by keyed pseudonyms (HMAC-SHA256; the key stays with the authors), consistently in
  file names, records, tables, figure sidecars, documentation, and the comments and tests of the code, so that every
  cross-reference still resolves: a radius / tibia scan is `<region>/<study>/<six-digit pseudonym>`, a patella
  `PFJ-<six hex digits>_<L|R>`, a file identifier `X<seven digits>`. No scan identifier is kept as it is: the paper
  prints none (its figures name a scan by its site), and the tool's `stage` checks that against the paper. The list
  that links the pseudonyms to the scans stays with the authors.
- **Vendor material.** The manufacturer's evaluation scripts, IPL's help pages and logs, and the result sheets are
  vendor material and are not redistributed; the code names IPL's commands and parameters only as far as needed to
  say what it reimplements.
- **IPL's products of the validation scans.** For one patella, the de-identified grayscale image, IPL's products, and
  a check script that runs ipldt on them as in the paper, from IPL's periosteal contour, and compares the results
  with IPL's are to be deposited at Zenodo ([DOI to be added]), so that the workflow can be run and checked on a real scan; a second
  deposit, of IPL's products for all 21 patellae, is proposed (not yet made).
- **BMD validation.** The IPL density values of the four regions compared (Tb.BMD and Ct.BMD in the masks and in
  their rendered contours), per scan, are in `validation/results/bmd_ipl_137/table.csv`; the scanner logs they were
  parsed from are not published.

## Repository layout

```
ipldt/          the package (core distance transforms, IPL commands, STEP 1, contours, Laplace-Hamming, pores, I/O,
                the parameter model ipldt.params)
ipldt_ucsf/     the workflow (pipeline, report, Slicer interchange, redo, preview) and the ipldt-ucsf command
tests/          pytest suite (synthetic phantoms; real-data tests skip without the non-public data)
validation/     the validation harness and the de-identified per-scan records (validation/results/)
manuscript/     the scripts, figures, tables, and facts of the paper (not its text)
tools/          de-identification / verification of the records, and the one-command regeneration
```

## Citation

If you use ipldt or ipldt-UCSF, please cite the paper (reference to be added on publication) and the software
(`CITATION.cff`). The software is archived at Zenodo: https://doi.org/10.5281/zenodo.25109865 cites every version and
resolves to the latest; https://doi.org/10.5281/zenodo.25342988 is ipldt 1.0.2 / ipldt-UCSF 0.1.0, the version that
the paper validates, and https://doi.org/10.5281/zenodo.25109866 is ipldt 1.0.1 / ipldt-UCSF 0.1.0. ipldt complements
[ORMIR-XCT](https://github.com/ORMIRcommunity/ormir-xct), from which both workflows take their periosteal autocontour,
and follows the ORMIR community guidelines for open and reproducible research in musculoskeletal imaging.

## License

MIT (see `LICENSE`). Scanco, IPL, and XtremeCT are trademarks of Scanco Medical AG; this project is not affiliated with
or endorsed by Scanco.

Contact: Yihua Zhu, Bone Quality Research Lab, University of California, San Francisco; questions and bug reports
through the repository's issue tracker (https://github.com/gkazakia/ipldt/issues).
