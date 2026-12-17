# Changelog

## ipldt 1.0.2 / ipldt-UCSF 0.1.0 (2026-12-17)

ipldt 1.0.2 computes Tb.BMD and Ct.BMD as IPL does by default, which changes the default BMD output; ipldt-UCSF stays
0.1.0.

- **The arithmetic** (`bmd.method ipl`, the new default): IPL computes the density of a region from its mean native
  value rounded down to an integer, converted to mgHA/cm3 with the calibration of the scan in single precision
  (`ipldt.ormir.ipl_density`). The IPL density command (`/voxgobj_scanco_param`), run on the scanner on the 137
  validation scans in six regions each, printed 822 mean densities; the rule gives all 822 to the four decimals
  printed (the same rule in double precision gives 654).
- **The region** (`bmd.masks raw`, the new default): the trabecular and cortical masks themselves, not their rendered
  contours. The result sheets that IPL printed for 30 validation scans match the masks on all 30, and the rendered
  contours on 25 (Tb.BMD) and 29 (Ct.BMD).
- **Validation**: in the masks and in their rendered contours, ipldt equals IPL on all 137 scans, voxel count and
  density (`validation/validate_bmd_against_ipl.py`, `validation/results/bmd_ipl_137/`).
- **The earlier BMD**: every earlier release computed BMD with ORMIR-XCT `bmd_masked` on the HU image in the rendered
  contours, which differs from the BMD that IPL reports by up to 0.27 mgHA/cm3 on these scans (by up to 0.21 in the
  same masks). It stays available as `bmd.method ormir` with `bmd.masks rendered`.
- **The standard deviation** reported with each BMD (`Tb_BMD_sd_mgHA_cm3`, `Ct_BMD_sd_mgHA_cm3`) is, with
  `bmd.method ipl`, the population standard deviation of the voxel densities in the region, computed in double
  precision, so its values change. It is not the standard deviation that the IPL density command prints, which no
  rule tried reproduced: on the 137 validation scans the two differ by up to 0.19 mgHA/cm3.
- **Calls and reports**: `ipldt.ormir.step5_bmd` defaults to `method="ipl"` and needs the native volume (`native=`,
  the second value of `step1_load_aim`); `ipldt_ucsf.stages.bmd` needs the compartment masks (`trab=`, `cort=`) with
  `bmd.masks raw` and raises `ValueError` without them. The `bmd` block of a report adds `Tb_BMD_voxels` and
  `Ct_BMD_voxels`; `parameters.bmd` records `method` (`ipl` or `ormir`, before: `ormir_xct.bmd_masked`),
  `description`, and `masks`.
- **mu_water**: `calibration.mu_water` sets the HU scale only, which IPL's arithmetic does not read; it reaches BMD
  only with `bmd.method ormir`. In ipldt-pipeline with the periosteal contour given and IPL's BMD, nothing reads it,
  and an override is reported as not applied; ipldt-UCSF applies it to its `<base>_HU` volume.
- **Older runs**: a complete parameter set (a run's `<base>_parameters.json`, a report's `parameter_set`, the output of
  `ipldt-ucsf params`) or run folder written before `bmd.method` existed is read with `bmd.method ormir`, and with
  `bmd.masks rendered` if it names no `bmd.masks`, so `--params` and `ipldt-ucsf redo` repeat that run; a partial
  parameter file keeps the new defaults. The parameter model has 107 parameters (106 before).
- **Paper material**: `manuscript/tables/table2_modules.*` adds the BMD row; Table S1
  (`manuscript/tables/tableS1_parameters.*`) lists the parameters with their IPL options as in the paper
  (`ipldt-ucsf params --describe` lists every parameter); `docs/derivation.md` describes how the BMD arithmetic was
  fixed; the figures and `manuscript/facts/` carry the BMD numbers.
- **Tests**: `tests/test_bmd_ipl.py` (11 tests, one of which runs both workflows on a phantom whose masks differ from
  their rendered contours); the suite collects 527 tests.

Nothing else changes: every volume (masks, segmentation, maps, pore map) and every morphometric and porosity value is
the same as in 1.0.1.

### 2026-12-17, after release: the 1.0.2 DOI, the two Tb.Th definitions, and Table S1 as in the paper; output unchanged

ipldt 1.0.2 / ipldt-UCSF 0.1.0 is archived at Zenodo: https://doi.org/10.5281/zenodo.25342988 (`README.md`,
`CITATION.cff`). `README.md` gives the size of the difference between the two Tb.Th definitions on the validation
scans and says that ipldt complements ORMIR-XCT, from which both workflows take their periosteal autocontour. Table S1
(`manuscript/tables/tableS1_parameters.*`) follows the paper's supplement: it leaves out the row on the object of
Tb.Th and the `ipldt-pipeline` default of `seg.periosteal_mask` (`raw`, the periosteal raster), which `README.md`
describes.

## ipldt 1.0.1 / ipldt-UCSF 0.1.0 (2026-12-11)

ipldt 1.0.1 computes the Laplace-Hamming filter in IPL's own floating-point arithmetic by default, which changes the
default output (below); ipldt-UCSF stays 0.1.0. A package installed from GitHub before this change reports 1.0.0 and
computes with `lh.engine fft`, and every report records the engine it used. The validation records were computed with
this code before its version number was raised: the one that names a version
(`validation/results/from_ipl_contour_ceil_dt/summary.md`) says 1.0.0, and the comparison in every record (`B`) names
the engine (`lh_engine`: `ipl`). Released as v1.0.1, the first tagged release, and archived at Zenodo:
https://doi.org/10.5281/zenodo.25109866 (this version), https://doi.org/10.5281/zenodo.25109865 (every version). `CITATION.cff` names both DOIs and the authors' ORCID iDs.

### 2026-12-11: one comparison, from IPL's periosteal contour, in the documentation; output unchanged

With every stage identical to IPL's, the paper reports one comparison instead of two configurations: ipldt is given
each scan's grayscale image and IPL's periosteal contour and runs everything downstream (`B` in the validation
records). The documentation follows it (`README.md`, `ipldt_ucsf/README.md`, `docs/implementation.md`,
`docs/figures.md`, `validation/README.md`, `manuscript/README.md`), and so do two docstrings that called the check
from IPL's own segmentation and contours 'configuration A of the paper' (`ipldt/porosity.py`,
`validation/validate_against_ipl.py`). The harness still runs that check (`A` in the records), which is identical
to IPL's products on all 137 scans as well; no code path and no record changes. The figure scripts and tables of
the paper follow it too: `fig5_agreement` (the paper's Figure 4) shows one agreement matrix, the segmentation and
the four maps from the contour; `fig6_porosity` (Figure 5) one row of pore-map markers, with its regression
statistics to 6 decimals; `fig1_workflow` (Figure 1) the maps' agreement from the contour; and
`table3_metrics` (the paper's Table 2) and `table2_modules` list the comparison from the contour only.

### 2026-12-10: IPL's own Laplace-Hamming arithmetic is the default; the default output changes

This is the first change since the release that changes the default output. With it, the segmentation equals IPL's on
all 137 validation scans, and so does every product downstream of it.

- **New module `ipldt.laplace_hamming`**: IPL's `/fft_laplace_hamming` in IPL's own floating-point arithmetic (a radix-2
  transform on float32 data with double-precision twiddle factors, passes along x, y, and z; float32 filter factors; the
  cut-off from a float32 Nyquist frequency), derived from IPL's outputs alone: the filter's float exports on test
  volumes, the statistics IPL prints in every processing log, and its help text. Its output equals IPL's float export
  value for value on 42 volumes (54,517,867 values), and its minimum and maximum equal the values IPL printed for every
  validation scan. It runs on the CPU (numba). The module docstring gives each step and the evidence for it.
- **`lh.engine`** (`ipl`, the new default; `fft`, the `scipy.fft` path of every earlier release, in float32 or, with
  `lh.dtype float64`, in double precision) and **`seg.supdim`** (`1 1 1`, no `/sup`, the default; `4 4 1` restricts the
  thresholded image, before its components are labeled, to the volume without its border cut to a multiple of four
  voxels along x and y, as an earlier version of the evaluation script does with
  `/sup -supdim_numbers 4 4 1 -testoff_pixels 1`): 106 parameters. `seg.order gobj_first` with `seg.supdim 4,4,1`
  reproduces that earlier script's segmentation, and `morphometry.tbth_grid tight` (with `morphometry.tbth_object
  trab_seg`) its Tb.Th box, the trabecular segmentation's own bounding box; 54 of the radius and tibia scans of the
  validation set, all ultradistal, were evaluated with it.
- **The default output changes**: the library transform rounds differently from IPL, so with `lh.engine ipl` a few
  voxels move across the threshold on some scans, and with them the segmentation, the maps, and the metrics. With
  `lh.engine fft` and no other override, every output volume and every measured value is as before; the report lists
  `lh.engine` as a value that differs from the validated defaults.
- **Runs from before this change repeat as they were**: a complete parameter set without `lh.engine` (a run's
  `<base>_parameters.json`, a report's `parameter_set`) is read with `lh.engine fft`, the arithmetic its run used, so
  `ipldt-ucsf redo` and `--params` repeat that run, and a set with `lh.dtype float64` still loads; a report from before
  the parameter model is redone with `fft` too. A partial parameter file keeps the new default.
- **The report** names `seg.order gobj_first` with `seg.supdim 4 4 1` as the SEG assembly of an earlier version of IPL's
  evaluation script, compared with IPL on the scans evaluated with it, not as an unvalidated departure, and
  `morphometry.tbth_grid tight` in such a set as that script's Tb.Th box; either SEG value alone, or `tight` with
  Script 32's assembly, is still a departure.
- **The validation**: `validation/validate_dataset.py` now assembles each scan's SEG in the order its IPL processing log
  records (`--seg-variant auto`, the default) with that script's `/sup` blocks (`--supdim auto`), and records the
  engine (`variants.lh_engine`); `validation/validate_from_ipl_contour.py` (the patellae, all evaluated with Script 32)
  gains `--lh-engine` and keeps Script 32's assembly. The records were rewritten with the shipped code.
  Configuration B gives ipldt IPL's periosteal contour as its only image input; each radius and tibia scan runs with
  its parameter set and with the settings of its script version, the assembly order and `/sup` blocks read from the
  processing log stored with IPL's SEG and the Tb.Th box from the grid of IPL's TRAB_TH map (the two agree on every
  scan), and the patellae with Script 32's. It is now identical to IPL on 137 of 137 scans at every
  stage: the segmentation (0 of 4,641,837,424 voxels differ), the Tb.Th, Tb.Sp, 1/Tb.N, and Ct.Th maps (0 of
  18,351,198,176), and the cortical pore map (0 of 4,775,892,520); BV/TV, Tb.Th, Tb.Sp, Tb.N, Ct.Th, and Ct.Po are
  equal on 137 of 137. Before, with the library transform and one assembly order for every scan, the segmentation
  differed on 91,763 voxels.
- **The validation scripts check their settings**: `--lh-dtype float64`, an option of the `scipy.fft` path, selects
  `--lh-engine fft` and is refused with `--lh-engine ipl`; a fixed `--supdim` must be three block numbers of at least
  1; a `--seg-variant` that overrides the order read from the processing log keeps the detected order in the record
  (`variants.seg_variant_detected`); `--resume` reuses a record only if it was computed with the same engine,
  precision, padding, order rule, and `/sup` blocks; and `table.csv` and the run summaries give each scan's engine and
  `/sup` blocks.
- **The paper's figures and tables** follow: Figure 1 has no "differs" stage, Figure 4L shows configuration B per scan
  and stage like 4F, Figure 5 and Supplementary Figure S1 show the identical case, Table S1 lists `lh.engine` and
  `seg.supdim`, and the graphical abstract's tiles read 0 differing voxels in both configurations.
- Tests: `tests/test_laplace_hamming_ipl.py` (23 tests; IPL's exports as digests in `tests/data/lh_ipl_golden.json`);
  the tests that pin the `scipy.fft` path ask for `lh.engine fft`, and so does the test of a redo of a report from
  before the parameter model. The suite collects 516 tests.

## ipldt 1.0.0 / ipldt-UCSF 0.1.0 (2026-09-27)

First public release, accompanying the paper (to be submitted to JBMR Plus). The 2026-09-27 entries use the current
names: the workflow was renamed on 2026-12-06 (see below).

- **ipldt 1.0.0**: reimplementation of the IPL V5.42 bone morphometry evaluation (the Laplace-Hamming variant of the
  manufacturer's standard evaluation script): AIM input / output, Script 32 / 33 STEP 1 compartment separation,
  contour rendering, Laplace-Hamming segmentation, the cortical pore cascade, `/dt_thickness`, `/dt_spacing` and
  `/dt_number` on CPU (numba) and GPU (CuPy), metrics; SimpleITK and ORMIR-XCT adapters; the `ipldt-*` command-line
  tools. `ipldt-pipeline` runs the whole chain on a scan, including the cortical pore map and Ct.Po, and writes
  NIfTI or AIM.
- **ipldt-UCSF 0.1.0**: the workflow on top of ipldt and ORMIR-XCT (`ipldt-ucsf run | redo | slicer-export | batch |
  params | version`): BV/TV, Tb.Th, Tb.Sp, Tb.N, Ct.Th, Ct.Po and BMD in a JSON / CSV / Markdown report; masks, SEG,
  the cortical pore map and the distance-transform maps as NIfTI or, with `--map-format aim`, as AIMs on the input
  AIM's header (`--no-porosity` skips the pore cascade); 3D Slicer segmentations, and re-entry from masks corrected
  in 3D Slicer in the manner of the manufacturer's re-evaluation script (Script 34), which recomputes everything
  downstream of the corrected masks, the pore map and Ct.Po included.
- **The pore cascade's grid**: both workflows run the cortical pore cascade on IPL's render grid of the cortical
  contour, predicted from the rendered contour alone (`ipldt.porosity.render_grid`, `pore_cascade_ipl_grid`,
  `RENDER_GRID_MARGIN` = 2: the contour's tight in-plane box, low end - 2 clipped at 0, high end the largest of
  (slice high end + 1 where the slice's extent is even) + 2, z the contour's slices), and paste the pore map back onto
  the input AIM's grid; the grids are recorded in the reports (`parameters.porosity.grids`, `porosity_grids`). The
  prediction is IPL's own render grid on 137 of the 137 validation scans, and with IPL's configuration-A inputs run
  through the workflow code the pore map is identical to IPL's on 116 of 116 radius / tibia scans and 21 of 21
  patellae; on the plain grid of the input AIM, which the code used before, 4 of the 137 differed.
- The validation harness, the de-identified per-scan validation records of the 137 scans of the paper, and the scripts,
  figures, tables and facts of the paper.

### 2026-09-27: every parameter can be changed; the defaults are the validated IPL configuration

- **One parameter model**, `ipldt.params`: `Parameters` holds one checked block per stage (`autocontour`,
  `calibration`, `step1` = `Step1Params`, `render`, `lh`, `seg`, `dt` = `DTParams`, `morphometry`, `porosity`, `bmd`,
  `output`; 104 parameters named `STAGE.NAME`, each type-, range- and choice-checked). `Parameters.defaults(site)` is
  the configuration validated against IPL: the Script 32 (tibia) / Script 33 (radius) presets of STEP 1, the
  Laplace-Hamming variant with IPL's `ceil` padding, the SEG assembly and distance-transform parameters of Script 32
  and the render-grid rule of the pore cascade. Two defaults depart from IPL's evaluation on purpose, and for each
  the value compared with IPL is IPL's own: Tb.Th on the whole SEG (`morphometry.tbth_object=seg`; the paper compares
  IPL's definition, `trab_seg`) and, in `ipldt-pipeline`, the periosteal raster in the SEG assembly
  (`seg.periosteal_mask=raw`; IPL's rule: `rendered`). `Step1Params` gains the script's remaining STEP 1 literals as
  fields with the script's values; `TIBIA` / `RADIUS` are unchanged in value, and the module constants keep their
  names.
- **Python and command line**: `parameters=` on `ipldt.ormir.run_pipeline`, `ipldt_ucsf.run` and `run_from_masks` (a
  mapping of overrides, a JSON file or a complete `Parameters`; a redo starts from the run's recorded set);
  `--params FILE` (JSON) and repeatable `--set STAGE.NAME=VALUE` on `ipldt-pipeline` and `ipldt-ucsf run | redo |
  batch`, and for the `dt` stage on the single dt commands; `ipldt-ucsf params [--site] [--describe]` and
  `ipldt-pipeline --print-params [--describe]` print the complete set. Precedence: site preset < `--params` <
  dedicated flags < `--set`; an unknown name or a wrong value is a usage error that lists the valid names.
  `ipldt-pipeline` also gains `--periosteal FILE`, `--no-porosity` and a three-value `--lh-voxel-size`.
- **Provenance**: every report records the complete effective set, the names that differ from the validated defaults,
  where the values came from (`sources`: the preset, the `--params` file, the dedicated flags, the `--set` names) and
  a one-line statement that names the deliberate departures in effect and reports a value set to IPL's own choice as
  that (`report["parameter_set"]`; the Markdown report opens with it), and every run writes
  `<base>_parameters.json`, which `--params` reads back to repeat the run. Values of a step that does not run are not
  applied (warned about and listed as `not_applied`); values no IPL export confirms are warned about as unverified.
  **Other non-default values are not validated against IPL**, and the periosteal autocontour and BMD use ORMIR-XCT's
  defaults, which were not compared with IPL.
- **Defaults unchanged**: with no override every output volume and every report value is identical to the code
  before this change (eleven real scans through both workflows, the command lines, the redo and a batch); the reports
  gain only the parameter blocks. Supplementary Table S1's note says which of its values can be changed. Tests:
  `tests/test_params.py` (104 tests; the suite collects 434).

### 2026-10-07: the GPU sections run in bounded launches, and processes of one session take turns; output unchanged

Published on the branch `gpu-stamp-fix` on 2026-10-07; part of `main` and of v1.0.0 from the 2026-12-06 update
(below).

- **Bounded launches**: `ipldt.gpu.draw_spheres_gpu` stamped every sphere from one thread looping over its whole
  (2R+1)^3 box, all in one launch; on sparse segmentations (spheres up to D ~ 180: 6e6 loop steps in one thread,
  over 1e10 in one launch) several processes doing this at once drew Xid 13 (FECS) faults from the NVIDIA driver.
  Now the centers are sorted by box width, boxes up to 27 voxels wide keep one thread per sphere (the unchanged
  kernel), wider ones get one thread per (dz, dx) column, and every launch holds at most 2^27 box positions and
  finishes before the next starts (`ipldt.gpu.stamp_plan`, a pure function).
- **Processes of one session take turns**: with bounded launches alone, several processes still drew the fault (four
  processes: one Xid 13 in 8 minutes, against 22 s before). Processes sharing a GPU now take turns in `ridge_gpu` and
  `draw_spheres_gpu`: each call holds a lock of its device (one per PCI bus id; taken over if its holder dies) from
  its first upload to its last download. On Windows the lock is a named mutex in the namespace of the login session
  (`Local\`), so the processes of one session take turns, and processes in another session (a service, another
  user's desktop) do not wait for them; elsewhere it is an flock-ed file in the temporary folder
  (`tempfile.gettempdir()`), shared by the processes that use the same folder, and a process that may not open the
  file runs without the lock, after a warning. `IPLDT_GPU_LOCK=0` switches it off. The comments in `ipldt/gpu.py`
  and the docstring of `tests/test_gpu_lock.py` call the lock machine-wide; its reach is the one described here. The
  module docstring of `ipldt/gpu.py` also lists the diameter evaluation among the stages that run on the GPU; both
  back ends compute the diameters on the CPU.
- **Output unchanged**: the same containment test runs on the same (center, voxel) pairs with the same float32
  instructions (identical in the compiled PTX), atomicMax is order-independent, and the lock decides only when a
  call runs. Maps, centers, and reports are bit-identical to 750c94a and to the CPU path
  (`tests/test_gpu_stamp_schedule.py`, against arrays frozen from 750c94a by `tools/gpu_stamp_golden.py`;
  `tests/test_gpu_lock.py`).
- **Stress test** (opt-in: `tools/gpu_stress.py`, `tests/test_gpu_stress.py`; `dt_spacing` + `dt_number` with spheres
  up to D = 190 on an RTX 4090): no driver event with four processes for 10 minutes or eight for 60 minutes; waiting
  for the lock cost four processes under 1 % of their time.

### 2026-12-06: the workflow is named ipldt-UCSF; the paper's figures and Table S1 as in the final manuscript

- **The workflow built on ipldt is published as ipldt-UCSF**, the Bone Quality Research Lab's (UCSF) workflow. In the
  package and the workflow code only names change, apart from a docstring, an error message, and the way
  `ipldt-ucsf redo` recognizes the workflow's report (all below); the algorithms, the defaults, the output volumes
  and values of a run, and both versions (ipldt 1.0.0, ipldt-UCSF 0.1.0) are as before, except when
  `ipldt-pipeline --params` reads a parameter file written under the earlier name (below). This update also brings
  the GPU fix of the 2026-10-07 section above: in the package it changes `ipldt/gpu.py` only, and it changes no
  output (its tests and tools are new files). The names a user sees:
  - the Python package `ipldt_ucsf` (`from ipldt_ucsf import run, run_from_masks`; the modules `ipldt_ucsf.pipeline`,
    `redo`, `report`, `slicer`, `stages`, `preview`, and `cli`);
  - the command `ipldt-ucsf` (`ipldt-ucsf run | redo | slicer-export | batch | params | version`, or
    `python -m ipldt_ucsf.cli`), whose `--version`, logs, and reports name the product `ipldt-UCSF`;
  - the pip extra `ucsf` (`pip install "ipldt[ucsf] @ git+https://github.com/gkazakia/ipldt"`; `all` includes it);
  - the workflow id `ipldt_ucsf` of `ipldt.params` (`WORKFLOWS`, `Parameters.defaults(site, workflow)`,
    `Parameters.for_workflow`, `resolve(..., workflow=...)`), which the parameter sets and reports of the workflow
    record in their `workflow` field;
  - the report schema `ipldt-ucsf/1`;
  - the tests `tests/test_ipldt_ucsf_cli.py`, `test_ipldt_ucsf_pipeline.py`, `test_ipldt_ucsf_porosity.py`, and
    `test_ipldt_ucsf_slicer.py`;
  - the facts key `software.ipldt_ucsf.version`.
- The earlier names are not kept as aliases: update imports and scripts, and reinstall. The distribution version
  stays 1.0.0, and for a package installed from GitHub pip decides whether to reinstall by the version, not by the
  commit, so `pip install` (even with `--upgrade`) keeps an existing install, with the old package and command.
  Uninstall it first, then install with the `ucsf` extra: `pip uninstall ipldt`, then
  `pip install "ipldt[ucsf] @ git+https://github.com/gkazakia/ipldt"` (or add `--force-reinstall` to that command,
  which reinstalls the dependencies as well). An editable install is reinstalled by running `pip install -e ".[ucsf]"`
  again in the updated clone.
- Run folders written under the earlier name can still be redone: `ipldt-ucsf redo` tells the workflow's report from
  an `ipldt-pipeline` report by its structure, not by its schema name, so it reads the site, STEP 1 preset, and
  parameters of such a report as before. Parameter files written under the earlier name give `ipldt-ucsf`
  (`--params`) the same effective parameter set. Their workflow id is no longer recognized, so
  `ipldt-pipeline --params` applies such a file's `seg.periosteal_mask=rendered`, which it does not carry over from a
  file the workflow writes now (`ipldt-pipeline`'s default stays `raw`).
- **The paper's figures and Supplementary Table S1 as in the final manuscript** (the scripts, images, and sidecars
  under `manuscript/`; figure numbers as in the paper, the files in parentheses). No computed result changes: the
  facts and the tables (`table2_modules`, `table3_metrics`, and `tableS1_parameters`) hold the same values, apart
  from the test counts in the facts (`software.tests.*`), which now include the GPU fix's tests, and the evidence
  for the GPU / CPU identity (`software.gpu_cpu_identity.evidence`), which now names those tests and what each group
  of them checks.
  - Figure 1 (`fig1_workflow`): the legend, the note, and the stage boxes name IPL without possessives and without
    the evaluation script's STEP labels. Box 3 reports the compartment masks as identical on the 21 patellae, the
    only scans with exported masks (box 4 reports the contours of all 137 scans as identical); box 8 gives the IPL
    step as re-evaluation after manual correction; the key marks the input / output stages as not compared with
    IPL. The sidecar `fig1_workflow_numbers.json` records the patella count behind box 3 (`patella_mask_exact`) in
    place of the pooled `step1_exact`, which added the patella masks to the radius and tibia contours.
  - Figure 2 (`fig2_step1`): panel I is removed, and the legend of panels A-H names IPL without possessives. Panel I
    gave the agreement per scan of the compartment masks on the 21 patellae and of the rendered compartment
    contours on the 116 radius and tibia scans, for which IPL exported no masks. That agreement is still computed,
    checked against the facts, and written to `fig2_step1_scans.csv` (column `compared`) and
    `fig2_step1_numbers.json`, whose `scans` block now records what was compared on how many scans.
  - Figure 3 (`fig4_dt`): the thickness row only, with the panel letters A-G. The new option `--spacing` draws the
    spacing row again and replaces `--one-row`; `fig4_dt_numbers.json` holds the spacing row's values only when it
    is drawn.
  - Figure 5 (`fig6_porosity`): less text on the page: panel titles without descriptions, one legend for A and B, one
    result line under each, no summary block in C, and no per-site footer; every number dropped from the page stays
    in `fig6_porosity_numbers.json`.
  - Supplementary Table S1 (`build_tableS1.py`, `tableS1_parameters.md` / `.csv`): the module column drops the STEP
    labels, the text names IPL without possessives, and the note is shorter; every value is unchanged. The figure
    references follow the paper's numbering (Figure 3A for the object of Tb.Th, Figure 4A for BV/TV), and the
    `MIN_PORE_VOXELS` row cites documentation figure D9; lists take the serial comma; the note names the
    `ipldt-pipeline` command of ipldt, says what Script 34 is, and gives the slice-axis element size in mm; and the
    `RENDER_GRID_MARGIN` row names ipldt and ipldt-UCSF as the packages that run the pore cascade on that grid.
  - The graphical abstract (`graphical_abstract`): the bound on BV/TV, Tb.Th, Tb.Sp, and Tb.N reads 0.051% (the
    largest difference is 0.0506%), Ct.Th is "equal", and the map tile names 1/Tb.N.
  - The facts (`facts.json`, `FACTS.md`) and the sidecar of Figure 4 (`fig5_agreement_numbers.json`) are rebuilt under
    the new name, with a new build date; the sidecar's `figure` field reads Figure 4 (it gave the file's number, 5).
  - The tables written by `fig5_agreement.py` follow the paper's numbering: `table3_metrics` is captioned Table 2, as
    in the paper, and `table2_modules`, which the paper does not print, is captioned as a repository table; its
    metrics row points to the paper's Table 2 and Figures 4 and 5 (it named the files' Table 3 and Figures 5 and 6).
    Every value is unchanged.
- Code text and documentation: the `ipldt_ucsf` package docstring lists the `params` subcommand, the message for a
  missing dependency names `itk-ioscanco` (the package the `ucsf` extra installs), a docstring of
  `validation/validate_dataset.py` names the script that writes the inventory, the docstrings of `fig3_lh.py` and
  `fig5_agreement.py` give the paper's numbers (Supplementary Figure S1 and Figure 4), the first lines of
  `supp/S1_seggauss.py` ... `supp/S9_porosity.py` name their documentation figures (D1-D9), and the references to
  other figures and tables in the docstrings, comments, and help texts of `fig3_lh.py`, `fig5_agreement.py`,
  `fig6_porosity.py`, `supp/S6_dt_params.py`, `supp/S7_spacing_number.py`, `supp/S9_porosity.py`, and
  `tables/build_tableS1.py` name the figure or table meant by its paper or documentation number; the docstring of
  `fig5_agreement.py` also says that panel F is 0 in every cell (it said all but one). `manuscript/README.md` gives
  the paper's number of each figure and table with its file and how the files' own numbering maps to it
  (`supp/S1_seggauss` ... `supp/S9_porosity` are the documentation figures D1-D9; Table 2 is `table3_metrics`, and
  `table2_modules` is a repository table that is not in the paper); `README.md` and
  `tools/regenerate_paper_numbers.py` use the paper's figure and table numbers (Figure 4 for `fig5_agreement`,
  Table 2 for `table3_metrics`), and `docs/implementation.md` the paper's table numbers. `docs/figures.md` and
  `docs/implementation.md` call Figures 1-6 the figure files, numbered as the files are (they called them the paper's
  main figures). `docs/environment.md` describes the GPU lock and its reach, gives the current number of tests and
  what the GPU fix's tests check, and, like `docs/implementation.md`, says that the diameters are computed on the
  CPU by both back ends (both pages said the GPU computes them too). `validation/datapaths.py` cites documentation
  figure D6. `tools/deidentify_results.py` drops one rule for data files, a laboratory folder name, which the
  private pattern file of the release (`--denylist`) already covers, and its wording check accepts the GPU fix's two
  statements (in `ipldt/gpu.py` and `tests/test_gpu_stamp_schedule.py`) that the maps equal the earlier release's,
  which compare ipldt with itself, not with IPL.

### 2026-12-10: an environment file, and the validation harness takes its parameters from the package; output unchanged

- `environment.yml`: a conda environment with the package versions of the paper's validation (Python 3.11, NumPy
  2.3.5, SciPy 1.15.3, numba 0.66.0, ITK 5.4.6, SimpleITK 2.5.5, and ORMIR-XCT 1.1.0) that installs ipldt and
  ipldt-UCSF from the clone with the `ucsf`, `paper`, and `test` extras (`conda env create -f environment.yml`, then
  `conda activate ipldt`). It sets up the CPU back end; CuPy, for the GPU back end, is one line to uncomment.
  `README.md` and `docs/environment.md` point to it.
- `validation/validate_against_ipl.py` takes the parameters of `/dt_thickness`, `/dt_spacing`, and `/dt_number` from
  the package (`ipldt.ormir.IPL_SCRIPT32`) and the voxel size from `ipldt.ormir.VOXEL_SIZE_MM_DEFAULT`, where it
  repeated their values. The values are the same, so no record, table, or figure changes.
- The record to be deposited at Zenodo for one patella will also hold the patella's de-identified grayscale image, so
  that the workflow can be run on a real scan and checked against IPL in both configurations of the paper. `README.md`
  and the docstring of `validation/validate_against_ipl.py` say so; they said that the image would not be shared.
