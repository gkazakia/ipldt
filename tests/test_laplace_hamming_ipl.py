"""IPL's own Laplace-Hamming arithmetic (ipldt.laplace_hamming, lh.engine 'ipl', the default since 2026-12-10).

WHAT IS PINNED HERE
  * against IPL: test run 21 fed 31 synthetic volumes (impulses, planes, a cube, a step, combs at the box faces; 62,
    63, 64, 33 and 34 voxels per axis) straight to IPL's /fft_laplace_hamming, /norm_max and /threshold and exported
    the float, short and thresholded outputs.  The volumes are rebuilt here in code and the engine's outputs must
    have the md5 digests of IPL's exports (tests/data/lh_ipl_golden.json): every float value, every short and every
    thresholded voxel equal to IPL's, on the machine the test runs on;
  * the pieces: the padding plan equals ipldt.ormir.lh_pad_plan; the twiddle factors are the cosine / sine of the
    transform's angles to the accuracy of the recurrence; the transform agrees with numpy's FFT to float32 accuracy
    and is undone by its inverse; the cut-off is the float32 product IPL's run transcript prints; the transfer
    function at the origin is fl32(4 pi^2) x (1 - eps);
  * the /sup support of an earlier version of the evaluation script: the kept range per axis, and ipl_seg_assembly drops what lies outside it and only
    that; (1, 1, 1) leaves the assembly as it was;
  * the plumbing: lh_filter_core's default engine is 'ipl', 'fft' is the scipy.fft path, 'ipl' refuses float64,
    lh.engine and seg.supdim reach the filter and the assembly, the parameter set refuses the impossible mixes;
    validation/validate_dataset.py's copy of the support rule equals the package's;
  * compatibility: a complete parameter set written before lh.engine existed (a run's <base>_parameters.json or a
    report's parameter_set) is read with lh.engine 'fft', the arithmetic its run used, so that a redo repeats the run
    (and a float64 set still loads); a report from before the parameter model is redone with 'fft' too; the earlier
    script's SEG assembly (gobj_first with supdim 4 4 1) is named as that in the report's statement.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

from ipldt import laplace_hamming as lhm
from ipldt import ormir
from ipldt.params import ParameterError, Parameters, read_params, statement

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(REPO, "tests", "data", "lh_ipl_golden.json")
EL = (0.0607, 0.0607, 0.0607)

# ------------------------------------------------------------------------------- the test-run-21 volumes, rebuilt
A_POINT, A_CORNER, A_PLANE, A_SLAB, A_CUBE = 25000, 10000, 5000, 4500, 3000
LAT = [(8, 8), (24, 24), (40, 40), (56, 56), (8, 40), (24, 56), (40, 8), (56, 24)]


def _blank(d):
    return np.zeros(d[::-1], np.int16)                    # d = (x, y, z); arrays are (z, y, x)


def _single(d, p, a=A_POINT):
    v = _blank(d)
    v[p[2], p[1], p[0]] = a
    return v


def _comb(d, axis, depths, lat0=0, a=A_POINT):
    v = _blank(d)
    for k, p in enumerate(depths):
        u, w = LAT[(lat0 + k) % 8]
        x, y, z = {"x": (p, u, w), "y": (u, p, w), "z": (u, w, p)}[axis]
        v[z, y, x] = a
    return v


def _plane(d, axis, i, a=A_PLANE):
    v = _blank(d)
    v[{"x": (..., i), "y": (slice(None), i), "z": (i,)}[axis]] = a
    return v


def _cube(d, c, h, a=A_CUBE):
    v = _blank(d)
    x, y, z = c
    v[z - h:z + h + 1, y - h:y + h + 1, x - h:x + h + 1] = a
    return v


def phantoms():
    C = (64, 64, 64)
    P = {"c64imp": _single(C, (32, 32, 32)), "c64plx": _plane(C, "x", 32), "c64plz": _plane(C, "z", 32),
         "c64f6": np.maximum(np.maximum(_comb(C, "x", (0, 1), 0), _comb(C, "y", (0, 1), 2)), _comb(C, "z", (0, 1), 4)),
         "c64mid": _cube(C, (32, 32, 32), 3)}
    for p in (0, 1, 61, 62):
        P[f"x63i{p:02d}"] = _single((63, 64, 64), (p, 32, 32))
        P[f"x63p{p:02d}"] = _plane((63, 64, 64), "x", p)
    for n, depths in ((63, (0, 1, 2, 60, 61, 62)), (62, (0, 1, 2, 59, 60, 61)), (33, (0, 1, 2, 16, 30, 31, 32)),
                      (34, (0, 1, 2, 17, 31, 32, 33))):
        for ax in ("xyz" if n == 63 else "xz"):
            P[f"{ax}{n}cmb"] = _comb(tuple(n if a == ax else 64 for a in "xyz"), ax, depths)
    P["a636462"] = np.maximum(_comb((63, 64, 62), "x", (0, 1, 61, 62), 0), _comb((63, 64, 62), "z", (0, 1, 60, 61), 4))
    P["a626364"] = np.maximum(_comb((62, 63, 64), "x", (0, 1, 60, 61), 0), _comb((62, 63, 64), "y", (0, 1, 61, 62), 4))
    for p in (62, 61, 0, 1):
        P[f"a63c{p:02d}"] = _single((63, 63, 63), (p, p, p), A_CORNER)
    s = _blank((63, 64, 64))
    s[:, :, 32:63] = A_SLAB
    P["x63step"] = s
    h = s.copy()
    h[:, 32:, 62] = 0
    P["x63sthf"] = h
    P["x63mid"] = _cube((63, 64, 64), (31, 32, 32), 3)
    return P


def _md5(a, dtype):
    a = np.ascontiguousarray(a)
    if np.dtype(dtype).kind == "f":
        a = a.astype(dtype) + np.asarray(0, dtype)        # +0.0: no negative zeros
    return hashlib.md5(np.ascontiguousarray(a, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def golden():
    with open(GOLDEN, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def outputs(golden):
    """the engine's float, short and thresholded outputs on every test-run-21 volume"""
    el = tuple(golden["el_size_mm"])
    P = phantoms()
    out = {}
    for row in golden["rows"]:
        v = P[row["name"]]
        lh, sh = ormir.lh_filter_core(v.astype(np.float32), el, "ceil")
        out[row["name"]] = (v, lh, sh, sh >= golden["threshold_short"])
    return out


def test_the_volumes_are_test_run_21s(golden):
    P = phantoms()
    assert sorted(P) == sorted(r["name"] for r in golden["rows"]) and len(P) == golden["volumes"] == 31
    for row in golden["rows"]:
        v = P[row["name"]]
        assert list(v.shape) == row["shape_zyx"] and _md5(v, np.int16) == row["input_md5"], row["name"]


def test_float_output_is_ipls(golden, outputs):
    bad = [r["name"] for r in golden["rows"] if _md5(outputs[r["name"]][1], np.float32) != r["lh_md5"]]
    assert not bad, f"float output differs from IPL's export on {bad}"


def test_short_and_threshold_are_ipls(golden, outputs):
    for r in golden["rows"]:
        _, _, sh, sg = outputs[r["name"]]
        assert _md5(sh, np.int16) == r["nm_md5"], r["name"]
        assert int(sg.sum()) == r["sg_voxels"], r["name"]
        assert hashlib.md5(np.packbits(np.ascontiguousarray(sg)).tobytes()).hexdigest() == r["sg_md5"], r["name"]


def test_fft_engine_is_not_ipls_float(golden):
    """the scipy.fft path sits at a rounding distance from IPL's float: the digests tell the engines apart"""
    el = tuple(golden["el_size_mm"])
    row = next(r for r in golden["rows"] if r["name"] == "c64imp")
    lh, _ = ormir.lh_filter_core(phantoms()["c64imp"].astype(np.float32), el, "ceil", engine="fft")
    assert _md5(lh, np.float32) != row["lh_md5"]


# ------------------------------------------------------------------------------------------------ the pieces
def test_pad_plan_is_ormirs():
    for shape in [(1, 2, 3), (62, 63, 64), (33, 34, 35), (170, 353, 748), (15, 32, 23)]:
        for rule in ("ceil", "floor"):
            assert lhm.pad_plan(shape, rule) == ormir.lh_pad_plan(shape, rule)
    assert [lhm.next_pow2(n) for n in (1, 2, 3, 63, 64, 65, 748)] == [1, 2, 4, 64, 64, 128, 1024]
    with pytest.raises(ValueError):
        lhm.pad_plan((63,), "left")


def test_twiddles_are_the_transforms_angles():
    for n in (2, 8, 64, 1024):
        for sign in (-1, 1):
            wr, wi = lhm.twiddles(n, sign)
            assert wr.shape == (n - 1,)
            h = 1
            while h < n:
                m = np.arange(h)
                theta = sign * lhm.TWO_PI_TRANSFORM / (2 * h) * m
                assert np.allclose(wr[h - 1:2 * h - 1], np.cos(theta), rtol=0, atol=1e-13)
                assert np.allclose(wi[h - 1:2 * h - 1], np.sin(theta), rtol=0, atol=1e-13)
                h *= 2
    assert lhm.twiddles(1, -1)[0].tolist() == [0.0]


def test_sine_seeds_are_correctly_rounded():
    import math
    for half in (1, 2, 4, 64, 512):
        a, b = lhm._sine_seeds(half, 1)
        theta = lhm.TWO_PI_TRANSFORM / (2 * half)
        assert abs(a - math.sin(theta / 2)) <= math.ulp(a) and abs(b - math.sin(theta)) <= math.ulp(b)
        assert lhm._sine_seeds(half, -1) == (-a, -b)


def test_transform_agrees_with_numpy_and_inverts():
    rng = np.random.default_rng(7)
    v = rng.standard_normal((8, 16, 32)).astype(np.float32)
    re, im = v.copy(), np.zeros_like(v)
    lhm.transform(re, im, -1)
    ref = np.fft.fftn(v.astype(np.float64))
    assert np.allclose(re, ref.real, atol=2e-4) and np.allclose(im, ref.imag, atol=2e-4)
    lhm.transform(re, im, 1)
    assert np.allclose(re / np.float32(v.size), v, atol=1e-5) and np.allclose(im / np.float32(v.size), 0, atol=1e-5)
    with pytest.raises(ValueError):
        lhm.transform(np.zeros((3, 4, 4), np.float32), np.zeros((3, 4, 4), np.float32), -1)
    with pytest.raises(ValueError):
        lhm.transform(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), -1)


def test_cutoff_is_the_float32_product_ipl_prints():
    el_z = 0.06069643050432205
    lp = lhm.cutoff_frequency(0.3, el_z)
    assert float(np.float32(lp)) == lp                       # a float32 value held in a double
    nyq = np.float32(np.float32(0.5) / np.float32(el_z))
    assert lp == float(np.float32(np.float32(2) * np.float32(0.3) * nyq))
    assert abs(lp - 4.942630) < 5e-6                         # IPL's transcript: lp_phys_freq 4.942630


def test_transfer_at_the_origin():
    h = lhm.transfer_slab((4, 8, 8), EL, 0, 1)
    s = 1.0 + float(np.float32(np.float32(0.45) * np.float32(-1.0)))
    assert h[0, 0, 0] == np.float32(float(np.float32(4.0 * np.pi ** 2)) * s * 1.0)
    full = lhm.transfer_slab((4, 8, 8), EL, 0, 4)
    assert full.dtype == np.float32 and full.shape == (4, 8, 8) and np.array_equal(full[:1], h)


def test_output_is_on_the_input_grid_and_deterministic():
    rng = np.random.default_rng(3)
    v = (rng.standard_normal((13, 30, 21)) * 2000).astype(np.int16)
    a = lhm.laplace_hamming(v, EL)
    assert a.shape == v.shape and a.dtype == np.float32 and a.flags.c_contiguous
    assert np.array_equal(a, lhm.laplace_hamming(v.astype(np.float32), EL))
    with pytest.raises(ValueError):
        lhm.laplace_hamming(v[0], EL)


# ------------------------------------------------------------------------------------------------ the /sup support
def test_sup_support_range():
    # bordered length n, blocks b: the inner n - 2 voxels cut to a multiple of b, centred, the odd voxel off the high side
    assert lhm.sup_support(10, 4) == (1, 9)                  # inner 8: nothing cut
    assert lhm.sup_support(11, 4) == (1, 9)                  # inner 9: 1 cut, on the high side
    assert lhm.sup_support(12, 4) == (2, 10)                 # inner 10: 1 off each side
    assert lhm.sup_support(13, 4) == (2, 10)                 # inner 11: 1 low, 2 high
    assert lhm.sup_support(13, 1) == (1, 12)                 # blocks 1: only the border
    with pytest.raises(ValueError):
        lhm.sup_support(1, 4)
    with pytest.raises(ValueError):
        lhm.sup_support(10, 0)
    # (z, y, x) = (12, 13, 14) with 4 4 1: z keeps all but the border, y (inner 11) loses 1 low and 2 high, x (inner 12)
    # only its border
    assert lhm.sup_box((12, 13, 14), (4, 4, 1)) == (slice(1, 11), slice(2, 10), slice(1, 13))


def test_apply_support_clears_the_border_and_the_rest():
    bm = np.ones((12, 13, 14), bool)
    out = lhm.apply_support(bm, (4, 4, 1))
    keep = lhm.sup_box(bm.shape, (4, 4, 1))
    assert out[keep].all() and int(out.sum()) == out[keep].size
    assert not out[0].any() and not out[-1].any() and not out[:, :2].any() and not out[:, :, 0].any()


def _assembly_phantom():
    rng = np.random.default_rng(11)
    bm = rng.random((10, 21, 23)) < 0.6
    per = np.ones_like(bm)
    Gc = np.zeros_like(bm)
    Gc[:, :, :11] = True
    Gt = ~Gc
    return bm, per, Gc, Gt


@pytest.mark.parametrize("order", ["periosteal_first", "gobj_first"])
def test_seg_assembly_support(order):
    bm, per, Gc, Gt = _assembly_phantom()
    kw = dict(min_cort=1, min_trab=1, order=order)
    c0, t0 = ormir.ipl_seg_assembly(bm, per, Gc, Gt, **kw)
    c1, t1 = ormir.ipl_seg_assembly(bm, per, Gc, Gt, supdim=(1, 1, 1), **kw)
    assert np.array_equal(c0, c1) and np.array_equal(t0, t1)          # (1, 1, 1): no /sup, as before
    c4, t4 = ormir.ipl_seg_assembly(bm, per, Gc, Gt, supdim=(4, 4, 1), **kw)
    inside = lhm.apply_support(np.pad(np.ones_like(bm), 1), (4, 4, 1))[1:-1, 1:-1, 1:-1]
    assert not (c4 | t4)[~inside].any()                                # nothing outside the support ...
    assert ((c0 | t0) & ~inside).any()                                 # ... where there was something before
    ref_c, ref_t = ormir.ipl_seg_assembly(bm & inside, per, Gc, Gt, **kw)
    assert np.array_equal(c4, ref_c) and np.array_equal(t4, ref_t)    # = the assembly of the supported threshold


# ------------------------------------------------------------------------------------------------ the plumbing
def test_engine_default_and_choices():
    assert ormir.LH_ENGINE == "ipl" and set(ormir.LH_ENGINES) == {"ipl", "fft"} and ormir.SEG_SUPDIM == (1, 1, 1)
    v = np.random.default_rng(5).standard_normal((13, 30, 21)).astype(np.float32) * 3000
    a = ormir.lh_filter_core(v, EL)
    b = ormir.lh_filter_core(v, EL, engine="ipl")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(a[0], lhm.laplace_hamming(v, EL))
    f = ormir.lh_filter_core(v, EL, engine="fft")
    d = np.abs(f[0].astype(np.float64) - a[0].astype(np.float64))
    assert 0 < float(d.max()) < 1e-4 * float(np.abs(a[0]).max())     # the two arithmetics differ by rounding only
    with pytest.raises(ValueError):
        ormir.lh_filter_core(v, EL, engine="numpy")
    with pytest.raises(ValueError):
        ormir.lh_filter_core(v, EL, dtype="float64")


def test_parameters_refuse_impossible_mixes():
    P = Parameters()
    assert P.lh.engine == "ipl" and tuple(P.seg.supdim) == (1, 1, 1)
    with pytest.raises(ParameterError):
        Parameters().override({"lh.dtype": "float64"})
    assert Parameters().override({"lh.engine": "fft", "lh.dtype": "float64"}).lh.dtype == "float64"
    with pytest.raises(ParameterError):
        Parameters().override({"lh.engine": "numpy"})
    with pytest.raises(ParameterError):
        Parameters().override({"seg.supdim": "4 0 1"})
    with pytest.raises(ParameterError):
        Parameters().override({"seg.supdim": "4 4"})
    Q = Parameters().override({"seg.supdim": "4 4 1", "seg.order": "gobj_first"})
    assert Q.seg.supdim == (4, 4, 1) and Q.unverified() == []


def _complete_set(**lh):
    values = Parameters.defaults("tibia").to_dict()
    values["lh"].update(lh)
    return {"preset": "tibia", "values": values}


def test_old_complete_set_is_read_with_the_fft_engine():
    old = _complete_set(dtype="float64")
    del old["values"]["lh"]["engine"]                      # a set written before 2026-12-10
    pf = read_params(old)
    P = Parameters.defaults(pf.preset).override(pf.overrides)
    assert P.lh.engine == "fft" and P.lh.dtype == "float64"
    assert read_params({"parameter_set": old}).overrides == pf.overrides      # a run report's parameter_set


def test_new_complete_set_keeps_its_engine():
    for eng in ("ipl", "fft"):
        pf = read_params(_complete_set(engine=eng))
        assert Parameters.defaults(pf.preset).override(pf.overrides).lh.engine == eng
    assert read_params({"lh.laplace_eps": 0.5}).overrides == {"lh.laplace_eps": 0.5}     # a partial file: no default added


def test_redo_of_an_older_report_uses_the_fft_engine():
    from ipldt_ucsf import redo
    P, preset = redo.run_parameters({"parameters": {"site": "radius"}})        # a report from before the parameter model
    assert preset == "radius" and P.lh.engine == "fft"


def test_statement_names_the_earlier_scripts_assembly():
    def say(over):
        P = Parameters.defaults("tibia").override(over)
        nd = P.diff(Parameters.defaults("tibia"))
        return statement(nd, "tibia", values=P.flat())
    s = say({"seg.order": "gobj_first", "seg.supdim": "4 4 1"})
    assert "an earlier version of IPL's evaluation script" in s and "not the validated IPL-equivalent" not in s
    assert "not the validated IPL-equivalent" in say({"seg.order": "gobj_first"})          # the order alone: a departure
    assert "not the validated IPL-equivalent" in say({"seg.supdim": "4 4 1"})
    assert "not the validated IPL-equivalent" in say({"lh.engine": "fft"})
    # its Tb.Th box (TRAB_SEG's own, the box the validation used on those scans) belongs to the same script
    box = {"morphometry.tbth_object": "trab_seg", "morphometry.tbth_grid": "tight"}
    s = say({"seg.order": "gobj_first", "seg.supdim": "4 4 1", **box})
    assert "the Tb.Th box of an earlier version" in s and "not the validated IPL-equivalent" not in s
    assert "not the validated IPL-equivalent" in say(box)                 # the box with Script 32's SEG: a departure


def test_engine_and_support_reach_the_stages(monkeypatch):
    rng = np.random.default_rng(2)
    grey = (rng.standard_normal((12, 24, 26)) * 3000).astype(np.int16)
    per = np.ones(grey.shape, bool)
    Gc = np.zeros(grey.shape, bool)
    Gc[:, :, :13] = True
    seen = {}
    real_core, real_asm = ormir.lh_filter_core, ormir.ipl_seg_assembly
    monkeypatch.setattr(ormir, "lh_filter_core", lambda *a, **k: seen.setdefault("engine", k.get("engine")) and real_core(*a, **k))
    monkeypatch.setattr(ormir, "ipl_seg_assembly", lambda *a, **k: seen.setdefault("supdim", k.get("supdim")) and real_asm(*a, **k))
    P = Parameters().override({"lh.engine": "fft", "seg.supdim": "4 4 1", "seg.order": "gobj_first"})
    ormir.lh_segment(grey, EL, per, Gc, ~Gc, P.lh, P.seg)
    assert seen == {"engine": "fft", "supdim": (4, 4, 1)}


def test_harness_support_rule_is_the_packages():
    validation = os.path.join(REPO, "validation")
    if validation not in sys.path:
        sys.path.insert(0, validation)
    vds = pytest.importorskip("validate_dataset", reason="validation/validate_dataset.py needs the validation extras")
    for n in range(3, 40):
        for b in (1, 2, 3, 4, 5):
            assert vds.sup_support(n, b) == lhm.sup_support(n, b)
    bm = np.random.default_rng(9).random((9, 18, 23)) < 0.5
    assert np.array_equal(vds.apply_support(bm, (4, 4, 1)), lhm.apply_support(bm, (4, 4, 1)))
    assert vds.supdim_for("gobj_first") == lhm.SUPDIM_2022 and vds.supdim_for("periosteal_first") == lhm.SUPDIM_NONE
    assert vds.supdim_for("periosteal_first", "4,4,1") == (4, 4, 1)
