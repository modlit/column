//! Preset builders shared by the tests and the WASM interface, plus curve readouts.

use crate::binding::Binding;
use crate::column::{Column, Init, Inlet, Kind};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    Lrm,
    Lrmp,
}

fn sec(c: &[f64], lin: &[f64]) -> [Vec<f64>; 4] {
    let z = vec![0.0; c.len()];
    [c.to_vec(), lin.to_vec(), z.clone(), z]
}

/// Case A (Breuer et al. 2023, linear benchmark 1): 10 s pulse (or held step) of
/// 1 mol/m3, kinetic linear binding, 0-1500 s.
pub fn case_a(model: Model, step: bool, ncol: usize) -> (Column, Inlet, Init) {
    let (eps_b, eps_p) = (0.37, 0.75);
    let binding = Binding::Linear { ka: vec![3.55], kd: vec![0.1] };
    let col = match model {
        Model::Lrm => {
            // the benchmark's flux terms carry eps_b; with total porosity the
            // equivalent LRM velocity is u*eps_b/eps_t (dispersion unchanged)
            let eps_t = eps_b + (1.0 - eps_b) * eps_p;
            Column { kind: Kind::Lrm { eps_t }, len: 0.014, u: 5.75e-4 * eps_b / eps_t, d_ax: 5.75e-8, ncol, ncomp: 1, binding }
        }
        Model::Lrmp => Column {
            kind: Kind::Lrmp { eps_b, eps_p, r_p: 4.5e-5, k_f: vec![6.9e-6] },
            len: 0.014,
            u: 5.75e-4,
            d_ax: 5.75e-8,
            ncol,
            ncomp: 1,
            binding,
        },
    };
    let inlet = Inlet {
        sections: vec![0.0, 10.0, 1500.0],
        coeffs: vec![sec(&[1.0], &[0.0]), sec(&[if step { 1.0 } else { 0.0 }], &[0.0])],
    };
    let init = Init { c: vec![0.0], cp: vec![0.0], q: vec![0.0] };
    (col, inlet, init)
}

/// Case B (von Lieres and Andersson 2010): LRMP, kinetic SMA, salt + three proteins.
/// Load 1 mol/m3 of each protein at 50 mM salt for 10 s, wash at 50 mM to 90 s, then
/// a linear salt gradient 100 + slope*(t-90) mM. t_end = 90 + 1410*(0.2/slope), so
/// every run ends at 382 mM.
pub fn case_b(slope_mm_per_s: f64, ncol: usize) -> (Column, Inlet, Init, f64) {
    let col = Column {
        kind: Kind::Lrmp { eps_b: 0.37, eps_p: 0.75, r_p: 4.5e-5, k_f: vec![6.9e-6; 4] },
        len: 0.014,
        u: 5.75e-4,
        d_ax: 5.75e-8,
        ncol,
        ncomp: 4,
        binding: Binding::Sma {
            ka: vec![35.5, 1.59, 7.7],
            kd: vec![1000.0; 3],
            nu: vec![4.7, 5.29, 3.7],
            sigma: vec![11.83, 10.6, 10.0],
            lambda: 1200.0,
        },
    };
    let t_end = 90.0 + 1410.0 * (0.2 / slope_mm_per_s);
    let z = [0.0; 4];
    let inlet = Inlet {
        sections: vec![0.0, 10.0, 90.0, t_end],
        coeffs: vec![
            sec(&[50.0, 1.0, 1.0, 1.0], &z),
            sec(&[50.0, 0.0, 0.0, 0.0], &z),
            sec(&[100.0, 0.0, 0.0, 0.0], &[slope_mm_per_s, 0.0, 0.0, 0.0]),
        ],
    };
    let init = Init { c: vec![50.0, 0.0, 0.0, 0.0], cp: vec![50.0, 0.0, 0.0, 0.0], q: vec![0.0; 3] };
    (col, inlet, init, t_end)
}

/// Full width at half maximum of the main peak (linear interpolation).
pub fn half_width(t: &[f64], c: &[f64]) -> f64 {
    let (p, tp) = peak(t, c);
    let half = 0.5 * p;
    let mut i = 0;
    for k in 1..c.len() {
        if c[k] > c[i] {
            i = k;
        }
    }
    let mut l = i;
    while l > 0 && c[l - 1] >= half {
        l -= 1;
    }
    let tl = if l == 0 { t[0] } else { t[l - 1] + (half - c[l - 1]) / (c[l] - c[l - 1]) * (t[l] - t[l - 1]) };
    let mut r = i;
    while r + 1 < c.len() && c[r + 1] >= half {
        r += 1;
    }
    let tr = if r + 1 == c.len() { t[r] } else { t[r] + (c[r] - half) / (c[r] - c[r + 1]) * (t[r + 1] - t[r]) };
    let _ = tp;
    tr - tl
}

/// Resolution between two peaks, Rs = 1.18 * dt / (w_half,a + w_half,b).
pub fn resolution(t: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let (_, ta) = peak(t, a);
    let (_, tb) = peak(t, b);
    1.18 * (tb - ta).abs() / (half_width(t, a) + half_width(t, b))
}

/// Parabolic interpolation around the sample maximum: (height, time).
pub fn peak(t: &[f64], c: &[f64]) -> (f64, f64) {
    let mut i = 0;
    for k in 1..c.len() {
        if c[k] > c[i] {
            i = k;
        }
    }
    if i > 0 && i + 1 < c.len() {
        let (a, b, d) = (c[i - 1], c[i], c[i + 1]);
        let den = a - 2.0 * b + d;
        let off = if den != 0.0 { 0.5 * (a - d) / den } else { 0.0 };
        (b - 0.25 * (a - d) * off, t[i] + off * (t[i + 1] - t[i]))
    } else {
        (c[i], t[i])
    }
}

/// Linear interpolation at the first upward crossing of `level` (NaN if none).
pub fn crossing(t: &[f64], c: &[f64], level: f64) -> f64 {
    for j in 0..c.len() {
        if c[j] >= level {
            if j == 0 {
                return t[0];
            }
            return t[j - 1] + (level - c[j - 1]) / (c[j] - c[j - 1]) * (t[j] - t[j - 1]);
        }
    }
    f64::NAN
}

pub fn area(t: &[f64], c: &[f64]) -> f64 {
    (1..t.len()).map(|i| 0.5 * (c[i] + c[i - 1]) * (t[i] - t[i - 1])).sum()
}

pub fn moment1(t: &[f64], c: &[f64]) -> f64 {
    (1..t.len()).map(|i| 0.5 * (c[i] * t[i] + c[i - 1] * t[i - 1]) * (t[i] - t[i - 1])).sum()
}
pub use crate::capture::capture;
