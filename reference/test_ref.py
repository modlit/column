"""Checks the committed CADET fixtures against the published references.

Run:
  nice uv run -p 3.13 --no-project --with cadet-core==5.1.2 --with cadet-python==1.3.0 \
      --with h5py --with numpy --with addict --with packaging --with pytest pytest reference/test_ref.py -q

CASEMA and fine-grid CADET reference files are read from a local CADET-Verification
checkout ($CADET_VERIFICATION); they are never copied into this repo.
"""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
FIX = HERE.parent / "src" / "fixtures"
VER = Path(os.environ.get("CADET_VERIFICATION", "src/CADET-Verification"))

import sys

sys.path.insert(0, str(HERE))
from curves import area, crossing, moment1, peak  # noqa: E402


def f32(name):
    p = FIX / name
    assert p.exists(), f"missing fixture {name}"
    return np.fromfile(p, dtype="<f4").astype(np.float64)


def targets():
    p = FIX / "targets.json"
    assert p.exists(), "missing targets.json"
    return json.loads(p.read_text())


def ref_outlet(path, unit):
    with h5py.File(path) as h:
        t = h["output/solution/SOLUTION_TIMES"][()]
        y = np.squeeze(h[f"output/solution/{unit}/SOLUTION_OUTLET"][()])
    return t, y


TA = np.linspace(0, 1500, 6001)
TB = np.linspace(0, 1500, 1501)


def test_fixture_size():
    tot = sum(p.stat().st_size for p in FIX.iterdir())
    assert tot < 300_000, tot


@pytest.mark.parametrize("model", ["LRM", "LRMP"])
def test_case_a_dg_matches_casema(model):
    tr, yr = ref_outlet(VER / "data/CASEMA_reference" / f"{model}_dynLin_1comp_benchmark1.h5", "unit_001")
    y = f32(f"A_{model}_pulse.f32")
    pr, _ = peak(tr, yr)
    p, _ = peak(TA, y)
    assert abs(p / pr - 1) < 1e-6
    assert np.max(np.abs(np.interp(tr, TA, y) - yr)) / pr < 1e-6


def test_case_b_dg_matches_fine_grid():
    tr, yr = ref_outlet(VER / "data/CADET-Core_reference/chromatography/axial_LRMP_reqSMA_4comp_benchmark1_DG_P5Z256.h5", "unit_000")
    y = f32("B_LRMP.f32").reshape(4, -1)
    for k in range(1, 4):
        _, tp = peak(TB, y[k])
        _, tpr = peak(tr, yr[:, k])
        assert abs(tp - tpr) < 0.01


def test_targets_reproduced():
    T = targets()
    for model in ["LRM", "LRMP"]:
        a = T["caseA"][model]
        y = f32(f"A_{model}_pulse.f32")
        p, tp = peak(TA, y)
        assert abs(p - a["peak"]) < 1e-6 * a["peak"] + 1e-9
        assert abs(tp - a["tpeak"]) < 0.01
        assert abs(moment1(TA, y) / area(TA, y) - a["mean_t"]) < 0.01
        assert abs(area(TA, y) / 10.0 - a["mass"]) < 1e-5
        s = f32(f"A_{model}_step.f32")
        for k in ["t1", "t10", "t50", "t90", "t99"]:
            assert abs(crossing(TA, s, int(k[1:]) / 100) - a[k]) < 0.01
        # the spec's hand-read CASEMA values (0.25 s grid) agree to within one sample
        for k, v in zip(["t1", "t10", "t50", "t90", "t99"], a["spec_steps"]):
            assert abs(a[k] - v) <= 0.26
    b = T["caseB"]["LRMP"]
    y = f32("B_LRMP.f32").reshape(4, -1)
    for k in range(3):
        p, tp = peak(TB, y[k + 1])
        assert abs(tp - b["tpeak"][k]) < 0.01
        assert abs(p / b["peak"][k] - 1) < 1e-5
        assert abs(area(TB, y[k + 1]) - b["area"][k]) < 1e-3
    assert abs(y[0, -1] - b["salt_end"]) < 1e-3
    for model in ["LRMPLDF", "GRM"]:
        for rt, d in T["capture"][model].items():
            c = f32(f"capture_{model}_rt{rt}.f32")
            t = np.linspace(0, T["capture"]["t_end_cv"] * float(rt) * 60.0, len(c))
            cfeed = T["capture"]["cfeed"]
            t10 = crossing(t, c / cfeed, 0.1)
            assert abs(cfeed * t10 / (float(rt) * 60.0) - d["dbc10"]) < 1e-3
            assert abs(d["ebc"] - 57.30) < 0.01
