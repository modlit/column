//! Kinetic binding models, rate dq/dt = f(c_p, q), with analytic Jacobians.
//! q is per unit solid volume. For SMA, component 0 is salt; bound salt is not a
//! state (q_0 = Lambda - sum nu_j q_j) and the reference concentrations are 1.

#[derive(Clone, Debug)]
pub enum Binding {
    /// dq_i = ka_i c_i - kd_i q_i
    Linear { ka: Vec<f64>, kd: Vec<f64> },
    /// dq_i = ka_i c_i qmax_i (1 - sum_j q_j/qmax_j) - kd_i q_i
    Langmuir { ka: Vec<f64>, kd: Vec<f64>, qmax: Vec<f64> },
    /// Solid-phase linear driving force (Glueckauf): dq_i = k_i (q*_i(c) - q_i),
    /// q*_i = qmax_i K_i c_i / (1 + sum_j K_j c_j)
    LangmuirLdf { k: Vec<f64>, keq: Vec<f64>, qmax: Vec<f64> },
    /// Steric mass action; ka, kd, nu, sigma are per protein (components 1..).
    Sma { ka: Vec<f64>, kd: Vec<f64>, nu: Vec<f64>, sigma: Vec<f64>, lambda: f64 },
}

const QMIN: f64 = 1e-12;

impl Binding {
    pub fn n_bound(&self, ncomp: usize) -> usize {
        match self {
            Binding::Sma { .. } => ncomp - 1,
            _ => ncomp,
        }
    }

    /// Index of the liquid component that bound state i belongs to.
    pub fn comp_of(&self, i: usize) -> usize {
        match self {
            Binding::Sma { .. } => i + 1,
            _ => i,
        }
    }

    pub fn rate(&self, cp: &[f64], q: &[f64], dq: &mut [f64]) {
        match self {
            Binding::Linear { ka, kd } => {
                for i in 0..q.len() {
                    dq[i] = ka[i] * cp[i] - kd[i] * q[i];
                }
            }
            Binding::Langmuir { ka, kd, qmax } => {
                let s = 1.0 - q.iter().zip(qmax).map(|(a, b)| a / b).sum::<f64>();
                for i in 0..q.len() {
                    dq[i] = ka[i] * cp[i] * qmax[i] * s - kd[i] * q[i];
                }
            }
            Binding::LangmuirLdf { k, keq, qmax } => {
                let den = 1.0 + keq.iter().zip(cp).map(|(a, b)| a * b).sum::<f64>();
                for i in 0..q.len() {
                    dq[i] = k[i] * (qmax[i] * keq[i] * cp[i] / den - q[i]);
                }
            }
            Binding::Sma { ka, kd, nu, sigma, lambda } => {
                let qbar = lambda - (0..q.len()).map(|j| (nu[j] + sigma[j]) * q[j]).sum::<f64>();
                let lq = qbar.max(QMIN).ln();
                let lc = cp[0].max(QMIN).ln();
                for i in 0..q.len() {
                    dq[i] = ka[i] * cp[i + 1] * (nu[i] * lq).exp() - kd[i] * q[i] * (nu[i] * lc).exp();
                }
            }
        }
    }

    /// dcp: n_bound x ncomp row-major (d rate_i / d cp_j); dq: n_bound x n_bound.
    pub fn jac(&self, cp: &[f64], q: &[f64], dcp: &mut [f64], dq: &mut [f64]) {
        let nb = q.len();
        let nc = cp.len();
        dcp.iter_mut().for_each(|v| *v = 0.0);
        dq.iter_mut().for_each(|v| *v = 0.0);
        match self {
            Binding::Linear { ka, kd } => {
                for i in 0..nb {
                    dcp[i * nc + i] = ka[i];
                    dq[i * nb + i] = -kd[i];
                }
            }
            Binding::Langmuir { ka, kd, qmax } => {
                let s = 1.0 - q.iter().zip(qmax).map(|(a, b)| a / b).sum::<f64>();
                for i in 0..nb {
                    dcp[i * nc + i] = ka[i] * qmax[i] * s;
                    for j in 0..nb {
                        dq[i * nb + j] = -ka[i] * cp[i] * qmax[i] / qmax[j];
                    }
                    dq[i * nb + i] -= kd[i];
                }
            }
            Binding::LangmuirLdf { k, keq, qmax } => {
                let den = 1.0 + keq.iter().zip(cp).map(|(a, b)| a * b).sum::<f64>();
                for i in 0..nb {
                    for j in 0..nc {
                        let d = if i == j { 1.0 / den } else { 0.0 } - cp[i] * keq[j] / (den * den);
                        dcp[i * nc + j] = k[i] * qmax[i] * keq[i] * d;
                    }
                    dq[i * nb + i] = -k[i];
                }
            }
            Binding::Sma { ka, kd, nu, sigma, lambda } => {
                let qbar = lambda - (0..nb).map(|j| (nu[j] + sigma[j]) * q[j]).sum::<f64>();
                let clamped_q = qbar < QMIN;
                let qb = qbar.max(QMIN);
                let c0 = cp[0].max(QMIN);
                let clamped_c = cp[0] < QMIN;
                for i in 0..nb {
                    let pw = (nu[i] * qb.ln()).exp();
                    let cs = (nu[i] * c0.ln()).exp();
                    dcp[i * nc + i + 1] = ka[i] * pw;
                    if !clamped_c {
                        dcp[i * nc] = -kd[i] * q[i] * nu[i] * cs / c0;
                    }
                    if !clamped_q {
                        let dpw = ka[i] * cp[i + 1] * nu[i] * pw / qb;
                        for j in 0..nb {
                            dq[i * nb + j] = -dpw * (nu[j] + sigma[j]);
                        }
                    }
                    dq[i * nb + i] -= kd[i] * cs;
                }
            }
        }
    }

    /// Bound-phase equilibrium with liquid c_p (per solid volume), n_bound values.
    pub fn equilibrium(&self, cp: &[f64]) -> Vec<f64> {
        match self {
            Binding::Linear { ka, kd } => (0..ka.len()).map(|i| ka[i] / kd[i] * cp[i]).collect(),
            Binding::Langmuir { ka, kd, qmax } => {
                let den = 1.0 + (0..ka.len()).map(|j| ka[j] / kd[j] * cp[j]).sum::<f64>();
                (0..ka.len()).map(|i| qmax[i] * ka[i] / kd[i] * cp[i] / den).collect()
            }
            Binding::LangmuirLdf { keq, qmax, .. } => {
                let den = 1.0 + keq.iter().zip(cp).map(|(a, b)| a * b).sum::<f64>();
                (0..keq.len()).map(|i| qmax[i] * keq[i] * cp[i] / den).collect()
            }
            Binding::Sma { ka, kd, nu, sigma, lambda } => {
                let nb = ka.len();
                let c0 = cp[0].max(QMIN);
                let qi = |qbar: f64, i: usize| ka[i] / kd[i] * cp[i + 1] * (nu[i] * (qbar / c0).max(QMIN).ln()).exp();
                // g(qbar) = qbar + sum (nu+sigma) q_i(qbar) - lambda is increasing in qbar
                let (mut lo, mut hi) = (0.0f64, *lambda);
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    let g = mid + (0..nb).map(|i| (nu[i] + sigma[i]) * qi(mid, i)).sum::<f64>() - lambda;
                    if g > 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let qbar = 0.5 * (lo + hi);
                (0..nb).map(|i| if cp[i + 1] == 0.0 { 0.0 } else { qi(qbar, i) }).collect()
            }
        }
    }
}
