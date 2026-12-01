"""Reference fixtures for the column app, from our own CADET-Core 5.1.2 runs.

Run (from the repo root, under nice):
  nice uv run -p 3.13 --no-project --with cadet-core==5.1.2 --with cadet-python==1.3.0 \
      --with h5py --with numpy --with addict --with packaging python -I reference/ref.py

CADET-Core (AGPL-3) is only run as a program here; none of its code is used by the app.
The configurations follow the published benchmarks:
  Case A  Breuer et al. 2023, Comput. Chem. Eng. 177:108340 (linear, 1 component)
  Case B  von Lieres and Andersson 2010, Comput. Chem. Eng. 34:1180 (SMA load-wash-elute)
  Capture Langmuir q_max 55.6 mg/mL, K 268 mL/mg after Zhang et al. 2025; transport assumed.
Writes f32 little-endian outlet curves and targets.json to ../src/fixtures.
Fine-grid / CASEMA reference files (CADET-Verification, GPL-3) are read only for the
scalar targets of Case B and are never copied.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
from addict import Dict
from cadet import Cadet
from cadet_core._paths import get_cadet_binary

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from curves import area, crossing, moment1, peak  # noqa: E402

FIX = HERE.parent / "src" / "fixtures"
VER = Path(os.environ.get("CADET_VERIFICATION", "src/CADET-Verification"))
WORK = Path(tempfile.mkdtemp(prefix="column_ref_"))
Cadet.cadet_path = str(get_cadet_binary())

UTYPE = {"LRM": "LUMPED_RATE_MODEL_WITHOUT_PORES", "LRMP": "LUMPED_RATE_MODEL_WITH_PORES", "GRM": "GENERAL_RATE_MODEL"}


def disc(c, dg, ncol):
    d = c.discretization
    if dg:
        d.SPATIAL_METHOD, d.POLYDEG, d.NELEM, d.EXACT_INTEGRATION = "DG", 3, ncol, 0
    else:
        d.SPATIAL_METHOD, d.NCOL, d.RECONSTRUCTION = "FV", ncol, "WENO"
        d.weno.BOUNDARY_MODEL, d.weno.WENO_EPS, d.weno.WENO_ORDER = 0, 1e-10, 3
    d.GS_TYPE, d.MAX_KRYLOV, d.MAX_RESTARTS, d.SCHUR_SAFETY = 1, 0, 10, 1e-8
    d.USE_ANALYTIC_JACOBIAN = 1
    d.NBOUND = c.NBOUND
    return d


def bench_column(model, ncomp, dg, ncol):
    c = Dict()
    c.UNIT_TYPE = UTYPE[model]
    c.NCOMP = ncomp
    c.NBOUND = [1] * ncomp
    c.COL_LENGTH, c.COL_POROSITY, c.COL_DISPERSION, c.VELOCITY = 0.014, 0.37, 5.75e-8, 5.75e-4
    if model == "LRM":
        # The benchmark writes flux terms with eps_b; the v5 LRM divides by total porosity,
        # so the velocity is rescaled by eps_b/eps_t (dispersion unchanged).
        c.TOTAL_POROSITY = 0.37 + 0.63 * 0.75
        c.VELOCITY = 5.75e-4 * 0.37 / c.TOTAL_POROSITY
    else:
        c.PAR_POROSITY, c.PAR_RADIUS, c.PAR_CORERADIUS, c.PAR_GEOM = 0.75, 4.5e-5, 0.0, "SPHERE"
        c.FILM_DIFFUSION = [6.9e-6] * ncomp
    disc(c, dg, ncol)
    return c


def inlet(ncomp, secs):
    u = Dict()
    u.UNIT_TYPE, u.INLET_TYPE, u.NCOMP = "INLET", "PIECEWISE_CUBIC_POLY", ncomp
    for i, (c0, c1) in enumerate(secs):
        g = u[f"sec_{i:03d}"]
        g.CONST_COEFF, g.LIN_COEFF, g.QUAD_COEFF, g.CUBE_COEFF = c0, c1, [0.0] * ncomp, [0.0] * ncomp
    return u


def finish(m, col, inl, times, sections, rtol, atol):
    m.input.model.unit_000 = col
    m.input.model.unit_001 = inl
    m.input.model.NUNITS = 2
    cn = m.input.model.connections
    cn.NSWITCHES, cn.CONNECTIONS_INCLUDE_PORTS = 1, 1
    cn.switch_000.SECTION, cn.switch_000.CONNECTIONS = 0, [1, 0, -1, -1, -1, -1, 1e-6]
    s = m.input.model.solver
    s.GS_TYPE, s.MAX_KRYLOV, s.MAX_RESTARTS, s.SCHUR_SAFETY = 1, 0, 10, 1e-8
    so = m.input.solver
    so.NTHREADS = 1
    so.USER_SOLUTION_TIMES = times
    so.sections.NSEC = len(sections) - 1
    so.sections.SECTION_TIMES = sections
    so.sections.SECTION_CONTINUITY = [0] * (len(sections) - 2)
    ti = so.time_integrator
    ti.ABSTOL, ti.RELTOL, ti.ALGTOL, ti.INIT_STEP_SIZE, ti.MAX_STEPS = atol, rtol, rtol, 1e-10, 1000000
    r = m.input["return"]
    r.WRITE_SOLUTION_TIMES, r.SPLIT_COMPONENTS_DATA, r.SPLIT_PORTS_DATA = 1, 0, 0
    r.unit_000.WRITE_SOLUTION_OUTLET = 1
    return m


def case_a(model, dg, step):
    c = bench_column(model, 1, dg, 64)
    c.ADSORPTION_MODEL = "LINEAR"
    c.adsorption.IS_KINETIC, c.adsorption.LIN_KA, c.adsorption.LIN_KD = 1, [3.55], [0.1]
    c.INIT_C, c.INIT_Q = [0.0], [0.0]
    if model != "LRM":
        c.INIT_CP = [0.0]
    inl = inlet(1, [([1.0], [0.0]), ([1.0 if step else 0.0], [0.0])])
    return finish(Dict(), c, inl, np.linspace(0, 1500, 6001), [0.0, 10.0, 1500.0], 1e-10, 1e-12)


def case_b(dg):
    c = bench_column("LRMP", 4, dg, 64)
    c.ADSORPTION_MODEL = "STERIC_MASS_ACTION"
    a = c.adsorption
    a.IS_KINETIC, a.SMA_LAMBDA = 1, 1200.0
    a.SMA_KA, a.SMA_KD = [0.0, 35.5, 1.59, 7.7], [0.0, 1000.0, 1000.0, 1000.0]
    a.SMA_NU, a.SMA_SIGMA = [0.0, 4.7, 5.29, 3.7], [0.0, 11.83, 10.6, 10.0]
    c.INIT_C, c.INIT_CP, c.INIT_Q = [50.0, 0, 0, 0], [50.0, 0, 0, 0], [1200.0, 0, 0, 0]
    z = [0.0] * 4
    inl = inlet(4, [([50.0, 1, 1, 1], z), ([50.0, 0, 0, 0], z), ([100.0, 0, 0, 0], [0.2, 0, 0, 0])])
    return finish(Dict(), c, inl, np.linspace(0, 1500, 1501), [0.0, 10.0, 90.0, 1500.0], 1e-10, 1e-12)


# Capture: 10 cm bed, MabSelect SuRe-like Langmuir, assumed transport values.
CAP = dict(L=0.10, eps_b=0.35, eps_p=0.85, rp=42.5e-6, Dp=4e-12, kf=1e-5, qmax=55.6, K=268.0, cfeed=2.0, t_end_cv=120.0, n=2401)


def capture(model, rt_min):
    P = CAP
    tres = rt_min * 60.0
    u = P["L"] / (tres * P["eps_b"])
    c = Dict()
    c.UNIT_TYPE = UTYPE["LRMP" if model == "LRMPLDF" else "GRM"]
    c.NCOMP, c.NBOUND = 1, [1]
    c.COL_LENGTH, c.COL_POROSITY, c.VELOCITY = P["L"], P["eps_b"], u
    c.COL_DISPERSION = 2 * P["rp"] * u / 0.5  # particle Peclet number 0.5
    c.PAR_POROSITY, c.PAR_RADIUS, c.FILM_DIFFUSION = P["eps_p"], P["rp"], [P["kf"]]
    c.PAR_CORERADIUS, c.PAR_GEOM = 0.0, "SPHERE"
    qmax_s = P["qmax"] / ((1 - P["eps_b"]) * (1 - P["eps_p"]))  # per mL solid
    c.adsorption.IS_KINETIC = 1
    if model == "GRM":
        c.PAR_DIFFUSION, c.PAR_SURFDIFFUSION = [P["Dp"]], [0.0]
        c.ADSORPTION_MODEL = "MULTI_COMPONENT_LANGMUIR"
        c.adsorption.MCL_KA, c.adsorption.MCL_KD, c.adsorption.MCL_QMAX = [P["K"] * 10.0], [10.0], [qmax_s]
    else:
        c.ADSORPTION_MODEL = "MULTI_COMPONENT_LANGMUIR_LDF"
        qpart = qmax_s * (1 - P["eps_p"]) * P["K"] * P["cfeed"] / (1 + P["K"] * P["cfeed"])
        c.adsorption.MCLLDF_KEQ, c.adsorption.MCLLDF_QMAX = [P["K"]], [qmax_s]
        c.adsorption.MCLLDF_KKIN = [15 * P["eps_p"] * P["Dp"] * P["cfeed"] / (P["rp"] ** 2 * qpart)]
    c.INIT_C, c.INIT_CP, c.INIT_Q = [0.0], [0.0], [0.0]
    d = disc(c, False, 64)
    if model == "GRM":
        d.NPAR, d.PAR_DISC_TYPE, d.FV_BOUNDARY_ORDER = 16, "EQUIDISTANT_PAR", 2
    tend = P["t_end_cv"] * tres
    inl = inlet(1, [([P["cfeed"]], [0.0])])
    return finish(Dict(), c, inl, np.linspace(0, tend, P["n"]), [0.0, tend], 1e-8, 1e-10)


def run(m, name):
    sim = Cadet()
    sim.root = m
    sim.filename = str(WORK / f"{name}.h5")
    sim.save()
    t0 = time.perf_counter()
    ret = sim.run_simulation()
    if ret.return_code != 0:
        raise RuntimeError(f"{name}: {ret.error_message}")
    t = np.asarray(sim.root.output.solution.solution_times)
    y = np.squeeze(np.asarray(sim.root.output.solution.unit_000.solution_outlet))
    return t, y, time.perf_counter() - t0


def save(name, y):
    np.asarray(y, dtype="<f4").tofile(FIX / name)


def ref_outlet(path, unit):
    with h5py.File(path) as h:
        t = h["output/solution/SOLUTION_TIMES"][()]
        y = np.squeeze(h[f"output/solution/{unit}/SOLUTION_OUTLET"][()])
    return t, y


def main():
    FIX.mkdir(parents=True, exist_ok=True)
    T = {"_sources": {
        "caseA": "our CADET-Core 5.1.2 DG P3 Z64 runs at rtol 1e-10 (match CASEMA, Breuer et al. 2023, to 1e-9); "
                 "spec_steps are the spec's values read from CASEMA on a 0.25 s grid",
        "caseB": "fine-grid CADET reference axial_LRMP_reqSMA_4comp_benchmark1_DG_P5Z256 (CADET-Verification), scalars only",
        "capture": "our CADET-Core 5.1.2 FV 64-cell runs at rtol 1e-8; GRM with 16 particle shells",
    }, "caseA": {}, "caseB": {}, "capture": {k: v for k, v in CAP.items()}}
    spec_steps = {"LRM": [199.75, 284.25, 414.00, 574.75, 731.00], "LRMP": [122.50, 227.50, 406.75, 641.00, 873.25]}
    rows = []
    for model in ["LRM", "LRMP"]:
        t, y, w = run(case_a(model, True, False), f"A_{model}_pulse")
        save(f"A_{model}_pulse.f32", y)
        _, s, _ = run(case_a(model, True, True), f"A_{model}_step")
        save(f"A_{model}_step.f32", s)
        _, yfv, wfv = run(case_a(model, False, False), f"A_{model}_FV64_pulse")
        save(f"A_{model}_FV64_pulse.f32", yfv)
        y = y.astype("<f4").astype(float)
        s = s.astype("<f4").astype(float)
        p, tp = peak(t, y)
        a = dict(peak=p, tpeak=tp, mean_t=moment1(t, y) / area(t, y), mass=area(t, y) / 10.0,
                 spec_steps=spec_steps[model])
        for f in [1, 10, 50, 90, 99]:
            a[f"t{f}"] = crossing(t, s, f / 100)
        pf, tpf = peak(t, yfv)
        a["fv64"] = dict(peak=pf, tpeak=tpf, wall_s=wfv)
        T["caseA"][model] = a
        rows.append(f"A {model:5s} peak {p:.6f} at {tp:.2f} s  mean {a['mean_t']:.2f}  steps "
                    + " / ".join(f"{a[f't{f}']:.2f}" for f in [1, 10, 50, 90, 99])
                    + f"   FV64 peak err {pf / p - 1:+.2%}  ({w:.2f} s DG, {wfv:.2f} s FV)")

    t, y, w = run(case_b(True), "B_LRMP")
    save("B_LRMP.f32", y.T.copy())  # component-major
    tr, yr = ref_outlet(VER / "data/CADET-Core_reference/chromatography/axial_LRMP_reqSMA_4comp_benchmark1_DG_P5Z256.h5", "unit_000")
    pk = [peak(tr, yr[:, k]) for k in range(1, 4)]
    T["caseB"]["LRMP"] = dict(tpeak=[p[1] for p in pk], peak=[p[0] for p in pk],
                              area=[area(tr, yr[:, k]) for k in range(1, 4)], salt_end=float(yr[-1, 0]))
    ours = [peak(t, y[:, k]) for k in range(1, 4)]
    rows.append("B LRMP ref peaks " + " / ".join(f"{p[1]:.2f} s {p[0]:.6f}" for p in pk)
                + "  ours " + " / ".join(f"{p[1]:.2f}" for p in ours) + f"  salt_end {yr[-1, 0]:.2f}  ({w:.2f} s)")

    for model in ["LRMPLDF", "GRM"]:
        T["capture"][model] = {}
        for rt in [2, 3, 4, 6, 8]:
            t, y, w = run(capture(model, rt), f"capture_{model}_rt{rt}")
            save(f"capture_{model}_rt{rt}.f32", y)
            y = y.astype("<f4").astype(float)
            cf = CAP["cfeed"]
            t10 = crossing(t, y / cf, 0.1)
            dbc10 = cf * t10 / (rt * 60.0)
            P = CAP
            eps_t = P["eps_b"] + (1 - P["eps_b"]) * P["eps_p"]
            ebc = P["qmax"] * P["K"] * cf / (1 + P["K"] * cf) + eps_t * cf
            T["capture"][model][str(rt)] = dict(dbc10=dbc10, ebc=ebc, wall_s=w)
            rows.append(f"capture {model:7s} rt {rt} min  DBC10 {dbc10:6.2f}  EBC {ebc:.2f}  ({w:.2f} s)")
    (FIX / "targets.json").write_text(json.dumps(T, indent=1))
    print("\n".join(rows))
    print("fixtures total", sum(p.stat().st_size for p in FIX.iterdir()), "bytes")


if __name__ == "__main__":
    main()
