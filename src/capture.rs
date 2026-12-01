//! Capture preset: antibody breakthrough on a Protein A column (LRMP with solid-phase
//! LDF Langmuir), and its readouts.
//!
//! Isotherm: q_max 55.6 mg/mL and K 268 mL/mg (Zhang et al. 2025, MabSelect SuRe), used
//! without their pH model. Transport values are typical assumed values, not fitted.
//! Units: mg/mL (= kg/m3), m, s.

use crate::binding::Binding;
use crate::cases::crossing;
use crate::column::{Column, Init, Inlet, Kind};

pub const LEN: f64 = 0.10; // 10 cm bed
pub const EPS_B: f64 = 0.35;
pub const EPS_P: f64 = 0.85;
pub const R_P: f64 = 42.5e-6;
pub const D_P: f64 = 4e-12; // effective pore diffusivity (assumed)
pub const K_F: f64 = 1e-5; // film coefficient (assumed)
pub const QMAX: f64 = 55.6; // mg per mL bed
pub const KEQ: f64 = 268.0; // mL/mg
pub const CFEED: f64 = 2.0; // mg/mL titre
pub const PE_P: f64 = 0.5; // particle Peclet number for axial dispersion
pub const T_END_CV: f64 = 120.0; // load length, column volumes
pub const OVERHEAD_CV: f64 = 30.0; // wash, elution and re-equilibration (assumed)

pub fn eps_t() -> f64 {
    EPS_B + (1.0 - EPS_B) * EPS_P
}

/// q_max per mL solid skeleton (the model's q is per solid volume).
pub fn qmax_solid() -> f64 {
    QMAX / ((1.0 - EPS_B) * (1.0 - EPS_P))
}

/// Glueckauf LDF coefficient for pore diffusion with a favourable isotherm
/// (constant pattern): k = 15 eps_p D_p c_feed / (r_p^2 q_p(c_feed)), q_p per particle.
pub fn k_ldf() -> f64 {
    let qp = qmax_solid() * (1.0 - EPS_P) * KEQ * CFEED / (1.0 + KEQ * CFEED);
    15.0 * EPS_P * D_P * CFEED / (R_P * R_P * qp)
}

/// Column, inlet (feed held at c_feed) and empty initial state for a residence time
/// (column volume / flow) of rt_min minutes; t_end = 120 residence times.
pub fn capture(rt_min: f64, ncol: usize) -> (Column, Inlet, Init, f64) {
    let tres = rt_min * 60.0;
    let u = LEN / (tres * EPS_B);
    let col = Column {
        kind: Kind::Lrmp { eps_b: EPS_B, eps_p: EPS_P, r_p: R_P, k_f: vec![K_F] },
        len: LEN,
        u,
        d_ax: 2.0 * R_P * u / PE_P,
        ncol,
        ncomp: 1,
        binding: Binding::LangmuirLdf { k: vec![k_ldf()], keq: vec![KEQ], qmax: vec![qmax_solid()] },
    };
    let t_end = T_END_CV * tres;
    let inlet = Inlet { sections: vec![0.0, t_end], coeffs: vec![[vec![CFEED], vec![0.0], vec![0.0], vec![0.0]]] };
    let init = Init { c: vec![0.0], cp: vec![0.0], q: vec![0.0] };
    (col, inlet, init, t_end)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CaptureStats {
    /// dynamic binding capacity at 10% breakthrough, mg per mL bed
    pub dbc10: f64,
    /// equilibrium capacity incl. liquid hold-up, mg per mL bed
    pub ebc: f64,
    /// time to 10% breakthrough, s
    pub t10: f64,
    /// stoichiometric time, integral of (1 - c/c_feed), s
    pub t_stoich: f64,
    /// unused bed fraction at 10% breakthrough, 1 - DBC10/EBC
    pub unused: f64,
    /// mg antibody per mL bed per hour of cycle (load to 10% + 30 CV overhead)
    pub productivity: f64,
}

pub fn ebc() -> f64 {
    QMAX * KEQ * CFEED / (1.0 + KEQ * CFEED) + eps_t() * CFEED
}

/// Readouts from an outlet curve c(t) in mg/mL.
pub fn capture_stats(rt_min: f64, t: &[f64], c: &[f64]) -> CaptureStats {
    let tres = rt_min * 60.0;
    let rel: Vec<f64> = c.iter().map(|v| v / CFEED).collect();
    let t10 = crossing(t, &rel, 0.1);
    let t_stoich: f64 = (1..t.len()).map(|i| (1.0 - 0.5 * (rel[i] + rel[i - 1])) * (t[i] - t[i - 1])).sum();
    let dbc10 = CFEED * t10 / tres;
    let ebc = ebc();
    CaptureStats {
        dbc10,
        ebc,
        t10,
        t_stoich,
        unused: 1.0 - dbc10 / ebc,
        productivity: dbc10 / ((t10 + OVERHEAD_CV * tres) / 3600.0),
    }
}
