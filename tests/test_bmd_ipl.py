"""IPL's arithmetic for the compartmental BMD (ipldt.ormir.ipl_density / step5_bmd, bmd.method 'ipl', the default since
ipldt 1.0.2).

WHAT IS PINNED HERE
  * against IPL: nine (mean, BMD) pairs that IPL's density command (/voxgobj_scanco_param, mean_unit) printed for regions
    of the validation scans, three for each of the three calibrations of the validation set.  The mean is the mean
    native value IPL prints (4 decimals), the BMD the mgHA/cm3 it prints (4 decimals).  fl32(slope) x
    (fl32(floor(mean)) / fl32(mu_scaling)) + fl32(intercept) gives every printed BMD; the same rule in double precision
    misses one pair per calibration, and without the rounding down it misses them all;
  * ipl_density: exact sums over a region spanning several slices (the voxel count, the exact mean, the mean rounded
    down, the SD), a mean of 1000.75 converted as 1000, an empty region, a mask of the wrong shape;
  * step5_bmd: method 'ipl' reads the native volume and the calibration given (or, given none, the processing log's),
    records the voxel counts and does not read the HU image; it refuses an unknown method and a missing native volume; method
    'ormir' is the earlier path (ORMIR-XCT bmd_masked), run when ormir_xct is installed;
  * the parameter: bmd.method defaults to 'ipl' and is IPL-verified only there; 'ormir' is accepted, anything else is
    refused; a complete parameter set written before the parameter existed is read with 'ormir' (what its run used), and
    so is a run report from before the parameter model; the statement names ORMIR-XCT's BMD only when it is in effect;
  * the region: bmd.masks defaults to 'raw', the compartment masks, the regions of IPL's own Tb.BMD and Ct.BMD (the
    result sheets IPL printed for 30 validation scans match the masks on 30, the rendered contours on 25 for Tb.BMD);
    on a phantom whose masks differ from their rendered contours, both workflows (ipldt-UCSF and
    ipldt.ormir.run_pipeline) measure BMD in the masks, and in the rendered contours with bmd.masks 'rendered', with
    ipl_density's values; a set written before ipldt 1.0.2 that names no bmd.masks, and a redo of a report from before
    the parameter model, use 'rendered', the default then.
"""
import math

import numpy as np
import pytest

from ipldt import ormir
from ipldt import params as pm
from ipldt.params import ParameterError, Parameters, read_params

F32 = np.float32

# (slope, intercept, mu_scaling) -> [(IPL's printed mean native, IPL's printed BMD)]; the second pair of each set is
# one whose double-precision conversion prints a different fourth decimal
IPL_PRINTED = {
    (1599.91699, -390.925995, 8192.0): [("2435.6951", "84.6353"), ("7429.4614", "1059.9752"), ("2435.4390", "84.6353")],
    (1619.07703, -394.095001, 8192.0): [("2692.0991", "137.9552"), ("5879.1660", "767.8379"), ("6105.8105", "812.5048")],
    (1626.85303, -394.984009, 8192.0): [("3187.7715", "237.9238"), ("5833.6636", "763.3942"), ("5246.2837", "646.8215")],
}


def _ipl(floor_mean, cal):
    s, i, m = cal
    return float(F32(s) * (F32(floor_mean) / F32(m)) + F32(i))


def test_the_rule_gives_ipls_printed_values():
    for cal, pairs in IPL_PRINTED.items():
        misses64 = misses_nofloor = 0
        for mean, printed in pairs:
            fm = math.floor(float(mean))
            assert f"{_ipl(fm, cal):.4f}" == printed, (cal, mean)
            # the same through ipl_density, on a region whose exact mean rounds down to fm
            data = np.full((1, 1, 2), fm, np.int16)
            data[0, 0, 1] += 1                                   # mean fm + 0.5
            r = ormir.ipl_density(data, np.ones_like(data, bool), dict(slope=cal[0], intercept=cal[1], mu_scaling=cal[2]))
            assert r["floor_mean"] == fm and f"{r['value']:.4f}" == printed
            misses64 += f"{cal[0] * fm / cal[2] + cal[1]:.4f}" != printed
            misses_nofloor += f"{_ipl(float(mean), cal):.4f}" != printed
        assert misses64 == 1 and misses_nofloor == len(pairs)


def test_ipl_density_sums_are_exact():
    rng = np.random.default_rng(7)
    data = rng.integers(-800, 32000, size=(6, 40, 50)).astype(np.int16)
    mask = np.zeros(data.shape, bool)
    mask[1:5, 3:37, 4:41] = True
    mask[2, 10:20, 10:20] = False
    cal = dict(slope=1619.07703, intercept=-394.095001, mu_scaling=8192.0)
    r = ormir.ipl_density(data, mask, cal)
    v = data[mask].astype(np.int64)
    assert r["voxels"] == v.size and r["floor_mean"] == int(v.sum()) // v.size
    assert r["mean_native"] == int(v.sum()) / v.size
    assert r["value"] == _ipl(r["floor_mean"], (cal["slope"], cal["intercept"], cal["mu_scaling"]))
    assert r["sd"] == pytest.approx(cal["slope"] * v.std() / cal["mu_scaling"], rel=1e-12)


def test_ipl_density_rounds_the_mean_down():
    data = np.array([[[1000, 1001, 1001, 1001]]], np.int16)          # mean 1000.75
    cal = dict(slope=1599.91699, intercept=-390.925995, mu_scaling=8192.0)
    r = ormir.ipl_density(data, np.ones_like(data, bool), cal)
    assert r["mean_native"] == 1000.75 and r["floor_mean"] == 1000
    assert r["value"] == _ipl(1000, (cal["slope"], cal["intercept"], cal["mu_scaling"]))
    assert r["value"] != _ipl(1001, (cal["slope"], cal["intercept"], cal["mu_scaling"]))


def test_ipl_density_empty_region_and_shape():
    data = np.ones((2, 3, 4), np.int16)
    cal = dict(slope=1.0, intercept=0.0, mu_scaling=1.0)
    r = ormir.ipl_density(data, np.zeros(data.shape, bool), cal)
    assert r == dict(voxels=0, mean_native=None, floor_mean=None, value=None, sd=None)
    with pytest.raises(ValueError):
        ormir.ipl_density(data, np.ones((2, 3, 5), bool), cal)


def test_step5_bmd_ipl_reads_the_native_volume():
    rng = np.random.default_rng(3)
    data = rng.integers(2000, 9000, size=(4, 20, 20)).astype(np.int16)
    Gt = np.zeros(data.shape, bool)
    Gt[:, 5:15, 5:15] = True
    Gc = np.zeros(data.shape, bool)
    Gc[:, 2:18, 2:18] = True
    Gc &= ~Gt
    cal = dict(slope=1626.85303, intercept=-394.984009, mu_scaling=8192.0)
    logs = []
    out = ormir.step5_bmd(None, Gt, Gc, None, logs.append, native={"data": data}, density=cal)    # no HU image read
    assert ormir.BMD_METHOD == "ipl"
    for name, G in (("Tb", Gt), ("Ct", Gc)):
        r = ormir.ipl_density(data, G, cal)
        assert out[f"{name}_BMD_mgHA_cm3"] == r["value"] and out[f"{name}_BMD_voxels"] == int(G.sum())
        assert out[f"{name}_BMD_sd_mgHA_cm3"] == r["sd"]
    assert any("IPL's arithmetic" in line for line in logs)
    assert ormir.step5_bmd(None, Gt, Gc, None, native=data, density=cal) == out        # the data array alone
    proclog = ("Mu_Scaling                                       8192\n"
               "Density: slope                         1.62685303e+03\n"
               "Density: intercept                    -3.94984009e+02\n")
    assert ormir.step5_bmd(None, Gt, Gc, None, native={"data": data, "proclog": proclog}) == out   # the log's calibration
    with pytest.raises(ValueError):
        ormir.step5_bmd(None, Gt, Gc, None, density=cal)                               # no native volume
    with pytest.raises(ValueError):
        ormir.step5_bmd(None, Gt, Gc, None, method="scanco", native=data, density=cal)


def test_step5_bmd_ormir_is_the_earlier_path():
    pytest.importorskip("ormir_xct")
    sitk = pytest.importorskip("SimpleITK")
    from ormir_xct.core.microarchitecture.bmd_masked import bmd_masked
    rng = np.random.default_rng(5)
    hu = rng.integers(0, 1500, size=(4, 16, 16)).astype(np.float32)
    img = sitk.GetImageFromArray(hu)
    G = np.zeros(hu.shape, bool)
    G[1:3, 4:12, 4:12] = True
    calib = dict(mu_scaling=8192.0, mu_water=0.2409, rescale_slope=1619.07703, rescale_intercept=-394.095001)
    out = ormir.step5_bmd(img, G, G, calib, method="ormir")
    m, s = bmd_masked(img, ormir.array_to_sitk(G.astype(np.uint8), img), "hu", calib["mu_scaling"], calib["mu_water"],
                      calib["rescale_slope"], calib["rescale_intercept"])
    assert out == {"Tb_BMD_mgHA_cm3": float(m), "Tb_BMD_sd_mgHA_cm3": float(s),
                   "Ct_BMD_mgHA_cm3": float(m), "Ct_BMD_sd_mgHA_cm3": float(s)}


def test_bmd_method_parameter():
    P = Parameters()
    assert P.bmd.method == "ipl" and P.unverified() == []
    Q = Parameters().override({"bmd.method": "ormir"})
    assert Q.bmd.method == "ormir" and any(n.startswith("bmd.method = ormir") for n in Q.unverified())
    with pytest.raises(ParameterError):
        Parameters().override({"bmd.method": "scanco"})


def test_bmd_masks_default_is_the_compartment_masks(tmp_path):
    assert Parameters().bmd.masks == "raw" and Parameters.defaults("radius").bmd.masks == "raw"
    assert Parameters().override({"bmd.masks": "rendered"}).bmd.masks == "rendered"
    with pytest.raises(ParameterError):
        Parameters().override({"bmd.masks": "contour"})

    # both workflows, on a phantom whose compartment masks differ from their rendered contours (a notch in the
    # periosteal disc): BMD is measured in the masks by default and in the rendered contours with bmd.masks 'rendered'
    pytest.importorskip("SimpleITK")
    pytest.importorskip("itk")
    pytest.importorskip("ormir_xct")
    import test_ipldt_ucsf_pipeline as tp
    from ipldt import io as aim_io
    from ipldt_ucsf.pipeline import run
    aim = tp.make_aim(str(tmp_path / "PHANTOM.AIM"))
    native = aim_io.read_aim(aim)
    density = ormir.step1_calibration(native)[0]
    yy, xx = np.mgrid[:tp.SHAPE[1], :tp.SHAPE[2]]
    r = np.hypot(yy - 44.5, xx - 44.5)
    notch = np.broadcast_to((r <= 40) & ~((np.abs(yy - 44.5) < 2.2) & (xx > 76)), tp.SHAPE).copy()
    for masks, (trab, cort) in (("raw", ("TRAB_MASK", "CORT_MASK")), ("rendered", ("TRAB_GOBJ", "CORT_GOBJ"))):
        pars = None if masks == "raw" else {"bmd.masks": masks}
        a = run(aim, str(tmp_path / f"ucsf_{masks}"), periosteal=notch, compute_porosity=False, preview=False,
                backend="cpu", log=ormir.Logger(echo=False), parameters=pars)
        b = ormir.run_pipeline(aim, str(tmp_path / f"rp_{masks}"), periosteal=notch, compute_porosity=False,
                               backend="cpu", log=ormir.Logger(echo=False), parameters=pars)
        c = a["compartments"]
        assert c["TRAB_MASK_voxels"] != c["TRAB_GOBJ_voxels"] and c["CORT_MASK_voxels"] != c["CORT_GOBJ_voxels"]
        assert a["bmd"] == b["bmd"], masks
        for name, region in (("Tb", trab), ("Ct", cort)):
            assert a["bmd"][f"{name}_BMD_voxels"] == c[f"{region}_voxels"], (masks, name)
            ref = ormir.ipl_density(native["data"], tp.mask(a["outputs"][region]), density)
            assert ref["voxels"] == c[f"{region}_voxels"] and a["bmd"][f"{name}_BMD_mgHA_cm3"] == ref["value"], (masks, name)

    # a calibration override reaches IPL's arithmetic in both workflows.  It also moves the STEP 1 thresholds and so the
    # masks: the reference is computed in the run's own masks, so a BMD stage that dropped the override cannot pass
    ov = {"calibration.slope": 1500.0}
    a = run(aim, str(tmp_path / "ucsf_slope"), periosteal=notch, compute_porosity=False, preview=False,
            backend="cpu", log=ormir.Logger(echo=False), parameters=ov)
    b = ormir.run_pipeline(aim, str(tmp_path / "rp_slope"), periosteal=notch, compute_porosity=False,
                           backend="cpu", log=ormir.Logger(echo=False), parameters=ov)
    assert a["bmd"] == b["bmd"]
    dens = ormir.step1_calibration(native, None, {"slope": 1500.0})[0]
    assert dens["slope"] == 1500.0 and dens != density
    for name, region in (("Tb", "TRAB_MASK"), ("Ct", "CORT_MASK")):
        m = tp.mask(a["outputs"][region])
        assert a["bmd"][f"{name}_BMD_mgHA_cm3"] == ormir.ipl_density(native["data"], m, dens)["value"], name
        assert a["bmd"][f"{name}_BMD_mgHA_cm3"] != ormir.ipl_density(native["data"], m, density)["value"], name


def test_old_complete_set_is_read_with_ormir_bmd():
    values = Parameters.defaults("tibia").to_dict()
    del values["bmd"]["method"]                                 # a set written before ipldt 1.0.2
    pf = read_params({"preset": "tibia", "values": values})
    P = Parameters.defaults(pf.preset).override(pf.overrides)
    assert P.bmd.method == "ormir" and P.bmd.masks == "raw"     # the masks it names
    assert read_params({"parameter_set": {"preset": "tibia", "values": values}}).overrides == pf.overrides
    del values["bmd"]["masks"]                                  # one that names no masks: the default then
    pf = read_params({"preset": "tibia", "values": values})
    P = Parameters.defaults(pf.preset).override(pf.overrides)
    assert P.bmd.method == "ormir" and P.bmd.masks == "rendered"
    pf = read_params({"preset": "tibia", "values": Parameters.defaults("tibia").to_dict()})
    P = Parameters.defaults(pf.preset).override(pf.overrides)
    assert P.bmd.method == "ipl" and P.bmd.masks == "raw"


def test_redo_of_an_older_report_uses_ormir_bmd():
    from ipldt_ucsf import redo
    P, preset = redo.run_parameters({"parameters": {"site": "radius"}})        # a report from before the parameter model
    assert preset == "radius" and P.bmd.method == "ormir" and P.lh.engine == "fft" and P.bmd.masks == "rendered"


def test_statement_names_ormir_bmd_only_when_in_effect():
    assert "BMD is" not in pm.resolve().statement and "BMD are" not in pm.resolve().statement
    R = pm.resolve(parameters={"bmd.method": "ormir"})
    assert R.non_default == ["bmd.method"] and "results are not the validated" in R.statement
    assert "BMD are ORMIR-XCT's" in R.statement or "BMD is ORMIR-XCT's" in R.statement

    # mu_water defines the HU image only: IPL's arithmetic (bmd.method ipl) converts the native mean and never reads it,
    # so in ipldt-pipeline with the periosteal contour given a mu_water override is applied only with bmd.method ormir
    steps = {"step1", "bmd", "porosity", "masks"}
    R = pm.resolve(parameters={"calibration.mu_water": 0.3}).in_context(steps)
    assert [n for n, *_ in R.not_applied] == ["calibration.mu_water"] and R.non_default == []
    assert "BMD with bmd.method ipl does not read it" in R.not_applied[0][3]
    R = pm.resolve(parameters={"calibration.mu_water": 0.3, "bmd.method": "ormir"}).in_context(steps)
    assert R.not_applied == () and "calibration.mu_water" in R.non_default
    R = pm.resolve(parameters={"calibration.mu_water": 0.3}).in_context(steps | {"autocontour"})
    assert R.not_applied == () and "calibration.mu_water" in R.non_default
