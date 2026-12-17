"""validate_bmd_against_ipl -- Tb.BMD and Ct.BMD of the 137 validation scans, computed by the ipldt-UCSF stages from each
scan's grayscale image and IPL periosteal contour, compared with the mean densities that the IPL density command gives
for the same regions (2026-12-16).

WHAT IS COMPARED
  IPL: its density command (/voxgobj_scanco_param, mean_unit, database link off) was run on the scanner on every
  validation scan, in six regions: the raw compartment masks (TRAB_MASK, CORT_MASK), the compartment contours
  (TRAB_MASK.GOBJ, CORT_MASK.GOBJ, which IPL renders itself) and the periosteal contour, unpeeled and peeled once.  Its
  processing logs give, per region, the voxel count, the mean native value and the mean density in mgHA/cm3 (four
  decimals).  The parsed values (--ipl, a JSON object: log name -> {"regions": {"Tb_rend" | "Ct_rend" | "Tb_raw" |
  "Ct_raw": {"n": voxels, "unit": mgHA/cm3, ...}}}) and the manifest that maps each log to its scan (--manifest, a CSV
  with the columns log, id, group) are the inputs; neither is public, and neither are the scans themselves: the
  grayscale image and the IPL periosteal contour of each, the patellae under IPLDT_DATA_ROOT (default
  <IPLDT_LAB_ROOT>/patellae) and the radius and tibia scans under OSLH_AUTO_ROOT and OSLH_NOEDIT_ROOT (defaults
  <IPLDT_LAB_ROOT>/radius_tibia/set1 and set2; validation/datapaths.py).  The preset and cortical rule of each radius
  and tibia scan are read from its record of the main validation (validation/results/, result_sets.py).
  ipldt: the compartments exactly as the main validation derives them (validate_dataset.py, the comparison from the
  IPL periosteal contour): ipldt.step1.cort_trab_separation of the grayscale image and the IPL periosteal contour on
  its own grid (a contour that runs past the image keeps its outside part, as in IPL), with the preset the main
  validation used for the scan (its record; the tibia preset for the patellae); the trabecular contour rendered from
  the trabecular mask and the cortical contour by the cortical rule of that record (ipldt.contour.render_volume on the
  mask's own grid).  The masks and contours are placed on the grid of the grayscale image and BMD is computed by the
  workflow's own stage, ipldt_ucsf.stages.bmd, with the default arithmetic (bmd.method ipl) in the compartment masks
  (bmd.masks raw, the default since ipldt 1.0.2: the regions of IPL's own Tb.BMD and Ct.BMD, which the result sheets
  IPL printed match) and in the rendered contours (bmd.masks rendered).  Each region is compared with the IPL values
  for the same region: the voxel count, and the mean density to the four decimals IPL prints.  ORMIR-XCT bmd_masked
  (bmd.method ormir, what every release before ipldt 1.0.2 reported) is computed in the same regions, to record its
  difference from IPL.  The periosteal-contour regions are not part of the workflow output and are not compared here.

  python validate_bmd_against_ipl.py --ipl ipl_density.json --manifest manifest.csv [--package <tree>]
         [--out results/bmd_ipl_run] [--only ID ...] [--limit N] [--no-ormir] [--allow-overwrite-shipped]

The published run is results/bmd_ipl_137/; a run writes results/bmd_ipl_run/ unless --out names another folder, and
a published folder under validation/results/ needs --allow-overwrite-shipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.join(HERE, "results", "bmd_ipl_run")      # a run (results/bmd_ipl_137/ is the published one)
from datapaths import lab_path  # noqa: E402  (the non-public data roots: validation/datapaths.py)
OSLH_ROOTS = [os.environ.get("OSLH_AUTO_ROOT") or lab_path("radius_tibia/set1"),
              os.environ.get("OSLH_NOEDIT_ROOT") or lab_path("radius_tibia/set2")]
REGIONS = {"Tb_raw": ("raw", "Tb", "Tb_raw"), "Ct_raw": ("raw", "Ct", "Ct_raw"),
           "Tb_rendered": ("rendered", "Tb", "Tb_rend"), "Ct_rendered": ("rendered", "Ct", "Ct_rend")}
# the records of the main validation (validate_dataset.py) for the radius / tibia scans: the preset and cortical rule
from result_sets import OSLH_AUTO, OSLH_NOEDIT  # noqa: E402  (the published radius / tibia sets)
MAIN_RECORDS = [os.path.join(HERE, "results", d, "records") for d in (OSLH_AUTO, OSLH_NOEDIT)]


def main_record(sid):
    name = sid.replace("/", "_") + ".json"
    for d in MAIN_RECORDS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    return None
_LOG = [None]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if _LOG[0]:
        _LOG[0].write(s + "\n")
        _LOG[0].flush()


def md5(path):
    """md5 of the file with LF line endings (the form git stores), so that a checkout with CRLF gives the same value."""
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", default=os.path.dirname(HERE),
                    help="the tree whose ipldt / ipldt_ucsf are tested (default: this repository)")
    ap.add_argument("--ipl", required=True, help="the IPL density values (JSON: log name -> regions)")
    ap.add_argument("--manifest", required=True, help="CSV: log, id, group")
    ap.add_argument("--out", "--results", dest="out", default=OUT_DEFAULT,
                    help="the output folder: records/, table.csv, summary.json, summary.md, run.log")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-ormir", action="store_true", help="skip ORMIR-XCT bmd_masked")
    ap.add_argument("--allow-overwrite-shipped", action="store_true",
                    help="let --out be a published folder under validation/results/ (refused otherwise, exit 2)")
    a = ap.parse_args(argv)

    pkg = os.path.abspath(a.package)
    sys.path.insert(0, pkg)
    import ipldt                                                   # noqa: E402  (before validate_dataset imports it)
    if not os.path.abspath(ipldt.__file__).startswith(pkg):
        raise SystemExit(f"ipldt was imported from {ipldt.__file__}, not from {pkg}")
    for p in (os.path.dirname(HERE), HERE):
        if p not in sys.path:
            sys.path.append(p)
    import numpy as np                                             # noqa: E402
    from ipldt import ipl_ops as ops                               # noqa: E402
    from ipldt import ormir as engine                              # noqa: E402
    from ipldt.params import Parameters                            # noqa: E402
    from ipldt_ucsf import stages                                  # noqa: E402
    import validate_dataset as vd                                  # noqa: E402

    if getattr(engine, "BMD_METHOD", None) != "ipl" or not hasattr(engine, "ipl_density"):
        raise SystemExit(f"ipldt {ipldt.__version__} does not compute BMD with the IPL arithmetic (ipldt 1.0.2 or later)")
    import validate_against_ipl as vai                             # noqa: E402  (the published folders)
    out = os.path.normcase(os.path.abspath(a.out))
    pub = [os.path.normcase(os.path.abspath(d)) for d in vai.published_dirs()]
    if not a.allow_overwrite_shipped and (out == os.path.normcase(os.path.abspath(vai.RESULTS_DIR))
                                          or any(out == d or out.startswith(d + os.sep) for d in pub)):
        print(f"REFUSED: --out {a.out} would overwrite published records under validation/results/; pass another "
              f"folder, or --allow-overwrite-shipped if replacing them is intended. Nothing was written.", file=sys.stderr)
        return 2
    os.makedirs(os.path.join(a.out, "records"), exist_ok=True)
    _LOG[0] = open(os.path.join(a.out, "run.log"), "a", encoding="utf-8")
    files = {rel: md5(os.path.join(pkg, rel)) for rel in ("ipldt/ormir.py", "ipldt/params.py", "ipldt_ucsf/stages.py",
                                                         "ipldt/step1.py", "ipldt/__init__.py")}
    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} ipldt {ipldt.__version__}")
    log(f"    files md5 (LF line endings): {files}")
    log(f"    package: {pkg}")

    ipl = json.load(open(a.ipl, encoding="utf-8"))
    man = {r["log"]: r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}
    by_id = {man[k]["id"]: (k, man[k]) for k in ipl}
    meas = {}
    for m in vd.discover("patella"):
        meas[m.id] = m
    for root in OSLH_ROOTS:
        for m in vd.discover("oslh", root=root):
            meas[m.id] = m
    ids = sorted(by_id)
    if a.only:
        ids = [i for i in ids if i in set(a.only)]
    if a.limit:
        ids = ids[:a.limit]
    missing = [i for i in ids if i not in meas]
    if missing:
        raise SystemExit(f"no staged measurement for {missing[:5]} ({len(missing)})")
    log(f"    {len(ids)} scans; IPL logs {len(ipl)}")
    quiet = lambda s: None                                         # noqa: E731

    rows, failures, done = [], [], []                          # done: the records written by this run
    for k, sid in enumerate(ids, 1):
        t0 = time.time()
        logname, mrow = by_id[sid]
        m = meas[sid]
        try:
            L = ipl[logname]["regions"]
            inp = vd.Inputs(m)
            grey = inp.vol("grey")
            m.parse_grey_meta(grey)
            per = vd.build_periosteal(inp, m.L)
            inp.release()
            loaded = stages.load(m.files["grey"], log=quiet)
            g = loaded.grid
            if (tuple(int(x) for x in grey["dim"]), tuple(int(x) for x in grey["pos"])) != (tuple(g.dim), tuple(g.pos)):
                raise RuntimeError(f"the workflow grid {tuple(g.dim)} @ {tuple(g.pos)} is not the AIM's")
            if mrow["group"] == "patella":
                preset, rule, source = "tibia", "raw_cort", "patella: the tibia preset, as every patella of the validation"
            else:
                mr = main_record(sid)
                if mr is None:
                    raise RuntimeError("no record of the main validation for this scan")
                preset, rule, source = mr["preset"]["name"], mr["cort_object_rule"]["value"], "the main validation record"
            r = vd.cort_trab_separation(grey, per, vd.SITE_PARAMS[preset])
            cort_v, trab_v = vd.set_vol(r["cort"]), vd.set_vol(r["trab"])
            del r, grey
            Gt_v = vd.bvol(vd.render_volume(np.asarray(trab_v["data"]) != 0), trab_v["dim"], trab_v["pos"])
            if rule == "raw_cort":
                Gc_v = vd.bvol(vd.render_volume(np.asarray(cort_v["data"]) != 0), cort_v["dim"], cort_v["pos"])
            elif rule == "periosteal_minus_trab":
                cr = vd.cort_object_pm(per, Gt_v)
                Gc_v = vd.bvol(vd.render_volume(np.asarray(cr["data"]) != 0), cr["dim"], cr["pos"])
            else:
                raise RuntimeError(f"unknown cortical rule {rule!r}")

            def on_g(v):
                return np.asarray(ops.on_grid(dict(data=np.asarray(v["data"]) != 0, dim=tuple(v["dim"]), pos=tuple(v["pos"])),
                                              tuple(g.dim), tuple(g.pos))) != 0

            trab, cort, G_trab, G_cort = on_g(trab_v), on_g(cort_v), on_g(Gt_v), on_g(Gc_v)
            P = Parameters.defaults(preset)
            if P.bmd.method != "ipl" or P.bmd.masks != "raw":
                raise RuntimeError(f"the defaults are bmd.method {P.bmd.method!r}, bmd.masks {P.bmd.masks!r}")
            Pr = P.override({"bmd.masks": "rendered"})
            msgs = {}                       # each call's messages: stages.bmd logs a failure there and returns {}

            def bmd(which, pars, **masks):
                msgs[which] = []
                return stages.bmd(loaded, G_trab, G_cort, log=msgs[which].append, parameters=pars, **masks)

            ours = {"raw": bmd("ipl raw", P, trab=trab, cort=cort), "rendered": bmd("ipl rendered", Pr)}
            orm = ({} if a.no_ormir else
                   {"raw": bmd("ormir raw", P.override({"bmd.method": "ormir"}), trab=trab, cort=cort),
                    "rendered": bmd("ormir rendered", Pr.override({"bmd.method": "ormir"}))})
            for which, res in [(f"ipl {k}", v) for k, v in ours.items()] + [(f"ormir {k}", v) for k, v in orm.items()]:
                if any(res.get(f"{c}_BMD_mgHA_cm3") is None for c in ("Tb", "Ct")):
                    why = [str(x) for x in msgs[which] if "BMD skipped" in str(x)] or [str(x) for x in msgs[which][-3:]]
                    raise RuntimeError(f"BMD ({which}) was not computed: " + " | ".join(why))
            C = dict(preset=preset)
            density, dsrc = engine.step1_calibration(loaded.native, loaded.calib, P.calibration)
            rec = dict(id=sid, group=mrow["group"], preset=preset, preset_source=source, cortical_rule=rule,
                       ipldt_version=ipldt.__version__, ipl_version=ipl[logname].get("ipl_version"),
                       calibration=dict(density, source=dsrc),
                       periosteal_voxels_outside_grey=int(np.count_nonzero(per["data"])) - int(on_g(per).sum()),
                       mask_voxels_outside_grey=dict(trab=int(np.count_nonzero(trab_v["data"])) - int(trab.sum()),
                                                     cort=int(np.count_nonzero(cort_v["data"])) - int(cort.sum())),
                       regions={})
            row = dict(id=sid, group=mrow["group"], preset=C["preset"], preset_source=source)
            for name, (masks, comp, lab) in REGIONS.items():
                o, r = ours[masks], L[lab]
                v, n = o.get(f"{comp}_BMD_mgHA_cm3"), o.get(f"{comp}_BMD_voxels")
                d = dict(ours_voxels=n, ours_bmd=v, ours_sd=o.get(f"{comp}_BMD_sd_mgHA_cm3"),
                         ipl_voxels=int(r["n"]), ipl_mean_native=r.get("mean"), ipl_bmd=r["unit"],
                         voxels_equal=(n == int(r["n"])),
                         bmd_equal=(v is not None and f"{v:.4f}" == f"{r['unit']:.4f}"),
                         diff=(None if v is None else v - r["unit"]))
                if orm:
                    ov = orm[masks].get(f"{comp}_BMD_mgHA_cm3")
                    d.update(ormir_bmd=ov, ormir_minus_ipl=(None if ov is None else ov - r["unit"]))
                rec["regions"][name] = d
                row.update({f"{name}_ipl_voxels": d["ipl_voxels"], f"{name}_voxels": n,
                            f"{name}_ipl_bmd": f"{r['unit']:.4f}", f"{name}_bmd": (None if v is None else f"{v:.4f}"),
                            f"{name}_equal": d["voxels_equal"] and d["bmd_equal"]})
                if "ormir_bmd" in d:
                    row[f"{name}_ormir_bmd"] = None if d["ormir_bmd"] is None else f"{d['ormir_bmd']:.6f}"
            rec["time_s"] = round(time.time() - t0, 1)
            json.dump(rec, open(os.path.join(a.out, "records", sid.replace("/", "_") + ".json"), "w", encoding="utf-8"),
                      indent=1)
            rows.append(row)
            done.append(rec)
            ok = all(row[f"{n}_equal"] for n in REGIONS)
            log(f"[{k:3d}/{len(ids)}] {mrow['group']:18s} {C['preset']:6s} {'equal' if ok else 'DIFFERS'} | "
                + " | ".join(f"{n} {row[f'{n}_bmd']} vs {row[f'{n}_ipl_bmd']}" for n in REGIONS) + f" | {rec['time_s']}s")
        except Exception as exc:
            stale = os.path.join(a.out, "records", sid.replace("/", "_") + ".json")
            if os.path.exists(stale):                              # a record of an earlier run would be counted
                os.remove(stale)
            failures.append(dict(id=sid, error=f"{type(exc).__name__}: {exc}"))
            log(f"[{k:3d}/{len(ids)}] FAILED {sid}: {type(exc).__name__}: {exc}")
            log(traceback.format_exc())

    with open(os.path.join(a.out, "table.csv"), "w", newline="", encoding="utf-8") as fh:
        cols = list(dict.fromkeys(c for r in rows for c in r))
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["id"]))
    recs = sorted(done, key=lambda r: r["id"])                     # this run's records only
    S = dict(ipldt_version=ipldt.__version__, package_files_md5=files,
             package_files_md5_note="md5 of each file with LF line endings (the form git stores)",
             scans=len(recs), failures=failures, regions={})
    for name in REGIONS:
        R = [r["regions"][name] for r in recs]
        S["regions"][name] = dict(n=len(R), voxels_equal=sum(x["voxels_equal"] for x in R),
                                  bmd_equal=sum(x["bmd_equal"] for x in R),
                                  both_equal=sum(x["voxels_equal"] and x["bmd_equal"] for x in R),
                                  max_abs_diff=max((abs(x["diff"]) for x in R if x["diff"] is not None), default=None))
        D = [x["ormir_minus_ipl"] for x in R if x.get("ormir_minus_ipl") is not None]
        if D:
            S["regions"][name]["ormir"] = dict(n=len(D), mean=float(np.mean(D)), max_abs=float(np.max(np.abs(D))),
                                               equal_1dp=sum(f"{x['ormir_bmd']:.1f}" == f"{x['ipl_bmd']:.1f}" for x in R
                                                             if x.get("ormir_bmd") is not None))
    groups = sorted({r["group"] for r in recs})
    S["groups"] = {g: dict(scans=sum(r["group"] == g for r in recs),
                           all_equal=sum(r["group"] == g and all(r["regions"][n]["voxels_equal"] and r["regions"][n]["bmd_equal"]
                                                                 for n in REGIONS) for r in recs)) for g in groups}
    S["presets"] = {p: sum(r["preset"] == p for r in recs) for p in ("tibia", "radius")}
    S["cortical_rules"] = {c: sum(r.get("cortical_rule") == c for r in recs) for c in sorted({r.get("cortical_rule") for r in recs})}
    S["all_regions_equal"] = sum(all(r["regions"][n]["voxels_equal"] and r["regions"][n]["bmd_equal"] for n in REGIONS)
                                 for r in recs)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1)
    L = [f"# Tb.BMD and Ct.BMD: ipldt {ipldt.__version__} against the IPL density command", "",
         f"{len(recs)} scans; every region of every scan equal (the voxel count, and the mean density to the four decimals "
         f"IPL prints): {S['all_regions_equal']}/{len(recs)}; failures: {len(failures)}.  Presets (those of the main validation): "
         f"tibia {S['presets']['tibia']}, radius {S['presets']['radius']}.", "",
         "| Region | Scans | Voxel count equal | BMD equal (4 decimals) | Largest difference (mgHA/cm3) |", "|---|---|---|---|---|"]
    for name, s in S["regions"].items():
        mx = "" if s["max_abs_diff"] is None else "%.6f" % s["max_abs_diff"]
        L.append(f"| {name} | {s['n']} | {s['voxels_equal']} | {s['bmd_equal']} | {mx} |")
    L += ["", "Tb_raw / Ct_raw: the compartment masks (bmd.masks raw, the default since ipldt 1.0.2: the regions of IPL's own "
          "Tb.BMD and Ct.BMD); Tb_rendered / Ct_rendered: the rendered compartment contours (bmd.masks rendered, the default "
          "before).  The largest difference is that of the unrounded ipldt value from the four-decimal IPL value.", "",
          "ORMIR-XCT bmd_masked (bmd.method ormir, every release before ipldt 1.0.2) in the same regions:", ""]
    for name, s in S["regions"].items():
        if "ormir" in s:
            o = s["ormir"]
            L.append(f"- {name}: minus IPL, mean {o['mean']:+.4f}, largest {o['max_abs']:.4f} mgHA/cm3; equal to IPL at one "
                     f"decimal on {o['equal_1dp']}/{o['n']}")
    L += ["", "| Group | Scans | All four regions equal |", "|---|---|---|"]
    for g, s in S["groups"].items():
        L.append(f"| {g} | {s['scans']} | {s['all_equal']} |")
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log("\n".join(L))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
