//! Variable-step, variable-order BDF (orders 1-5) in backward-difference form, after
//! Shampine and Reichelt (1997), "The MATLAB ODE suite": quasi-constant step size,
//! simplified Newton with a banded iteration matrix, interpolated output.

use crate::band::Band;
use crate::linsolve::IterMatrix;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolveError {
    NewtonFailed { t: f64 },
    StepTooSmall { t: f64 },
    TooManySteps,
    Singular,
}

impl SolveError {
    pub fn code(&self) -> i32 {
        match self {
            SolveError::NewtonFailed { .. } => 1,
            SolveError::StepTooSmall { .. } => 2,
            SolveError::TooManySteps => 3,
            SolveError::Singular => 4,
        }
    }
    pub fn t(&self) -> f64 {
        match self {
            SolveError::NewtonFailed { t } | SolveError::StepTooSmall { t } => *t,
            _ => f64::NAN,
        }
    }
}

/// A right-hand side y' = f(t, y) with a banded Jacobian. `sec` is the index of the
/// current inlet section, so a value at a section boundary is taken from the section
/// being integrated.
pub trait Rhs {
    fn n(&self) -> usize;
    /// (kl, ku) of the Jacobian.
    fn bands(&self) -> (usize, usize);
    fn f(&self, sec: usize, t: f64, y: &[f64], dy: &mut [f64]);
    /// Adds the Jacobian into `j` (which arrives zeroed).
    fn jac(&self, sec: usize, t: f64, y: &[f64], j: &mut Band);
    /// Some((block, main)) if the state is in blocks whose first `main` entries are the
    /// only ones coupled across blocks; the Newton matrix is then condensed per block.
    fn split(&self) -> Option<(usize, usize)> {
        None
    }
}

#[derive(Clone, Debug)]
pub struct BdfOpts {
    pub rtol: f64,
    pub atol: Vec<f64>,
    /// Upper bound on the first step of each section (0 = automatic).
    pub h0: f64,
    pub max_steps: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub steps: usize,
    pub rejected: usize,
    pub newton_fails: usize,
    pub f_evals: usize,
    pub jac_evals: usize,
    pub lu: usize,
    pub max_newton_iters: usize,
}

const MAX_ORDER: usize = 5;
const NEWTON_MAXITER: usize = 4;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

fn rms(v: &[f64], scale: &[f64]) -> f64 {
    let s: f64 = v.iter().zip(scale).map(|(a, b)| (a / b) * (a / b)).sum();
    (s / v.len() as f64).sqrt()
}

/// R matrix of Shampine-Reichelt for changing the step by `factor` at `order`.
fn compute_r(order: usize, factor: f64) -> Vec<f64> {
    let m = order + 1;
    let mut r = vec![0.0; m * m];
    for j in 0..m {
        r[j] = 1.0;
    }
    for i in 1..m {
        for j in 0..m {
            let mij = if j == 0 { 0.0 } else { (i as f64 - 1.0 - factor * j as f64) / i as f64 };
            r[i * m + j] = r[(i - 1) * m + j] * mij;
        }
    }
    r
}

fn change_d(d: &mut [Vec<f64>], order: usize, factor: f64) {
    let m = order + 1;
    let r = compute_r(order, factor);
    let u = compute_r(order, 1.0);
    let mut ru = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut s = 0.0;
            for k in 0..m {
                s += r[i * m + k] * u[k * m + j];
            }
            ru[i * m + j] = s;
        }
    }
    let n = d[0].len();
    let mut tmp = vec![0.0; m];
    for c in 0..n {
        for i in 0..m {
            let mut s = 0.0;
            for j in 0..m {
                s += ru[j * m + i] * d[j][c];
            }
            tmp[i] = s;
        }
        for i in 0..m {
            d[i][c] = tmp[i];
        }
    }
}

/// Integrates y' = f over sections[0]..sections[last], restarting at order 1 at each
/// section boundary. Calls on_out(k, y(out_t[k])) for each output time, in order.
pub fn integrate(
    rhs: &impl Rhs,
    y0: &[f64],
    sections: &[f64],
    out_t: &[f64],
    opts: &BdfOpts,
    mut on_out: impl FnMut(usize, &[f64]),
) -> Result<Stats, SolveError> {
    let n = rhs.n();
    assert_eq!(y0.len(), n);
    assert_eq!(opts.atol.len(), n);
    let (kl, ku) = rhs.bands();
    let rtol = opts.rtol;
    let atol = &opts.atol;
    let newton_tol = (10.0 * f64::EPSILON / rtol).max(0.03f64.min(rtol.sqrt()));

    // BDF coefficients (kappa = 0)
    let mut gamma = [0.0; MAX_ORDER + 2];
    for k in 1..=MAX_ORDER + 1 {
        gamma[k] = gamma[k - 1] + 1.0 / k as f64;
    }
    let alpha = gamma;
    let mut error_const = [0.0; MAX_ORDER + 2];
    for k in 0..=MAX_ORDER + 1 {
        error_const[k] = 1.0 / (k as f64 + 1.0);
    }

    let mut st = Stats::default();
    let mut y = y0.to_vec();
    let mut jm = Band::zeros(n, kl, ku);
    let mut lu = IterMatrix::new(n, kl, ku, rhs.split());
    let mut d: Vec<Vec<f64>> = vec![vec![0.0; n]; MAX_ORDER + 3];
    let mut f0 = vec![0.0; n];
    let mut fy = vec![0.0; n];
    let mut ypred = vec![0.0; n];
    let mut psi = vec![0.0; n];
    let mut ynew = vec![0.0; n];
    let mut dd = vec![0.0; n];
    let mut dy = vec![0.0; n];
    let mut scale = vec![0.0; n];
    let mut yout = vec![0.0; n];
    let mut next_out = 0usize;
    while next_out < out_t.len() && out_t[next_out] < sections[0] {
        next_out += 1;
    }

    for sec in 0..sections.len() - 1 {
        let (t0, t1) = (sections[sec], sections[sec + 1]);
        let mut t = t0;
        if next_out < out_t.len() && out_t[next_out] == t0 {
            on_out(next_out, &y);
            next_out += 1;
        }
        // ---- initial step (Hairer-Wanner style estimate)
        rhs.f(sec, t, &y, &mut f0);
        st.f_evals += 1;
        for i in 0..n {
            scale[i] = atol[i] + rtol * y[i].abs();
        }
        let d0 = rms(&y, &scale);
        let d1 = rms(&f0, &scale);
        let mut h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 };
        h0 = h0.min(t1 - t);
        for i in 0..n {
            ynew[i] = y[i] + h0 * f0[i];
        }
        rhs.f(sec, t + h0, &ynew, &mut fy);
        st.f_evals += 1;
        for i in 0..n {
            dd[i] = (fy[i] - f0[i]) / h0;
        }
        let d2 = rms(&dd, &scale);
        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 { (h0 * 1e-3).max(1e-6) } else { (0.01 / d1.max(d2)).powf(0.5) };
        // The explicit-style estimate collapses for stiff kinetics that sit near
        // equilibrium (SMA rates are differences of ~1e18 terms); an implicit step this
        // small is never needed, so floor it and let the error test shrink it if not.
        let floor = (1e-9 * (t1 - t0)).max(1e-10);
        let mut h = (100.0 * h0).min(h1).max(floor).min(t1 - t);
        if opts.h0 > 0.0 {
            h = h.min(opts.h0);
        }

        let mut order = 1usize;
        let mut n_equal = 0usize;
        for row in d.iter_mut() {
            row.iter_mut().for_each(|v| *v = 0.0);
        }
        d[0].copy_from_slice(&y);
        for i in 0..n {
            d[1][i] = f0[i] * h;
        }
        jm.clear();
        rhs.jac(sec, t, &y, &mut jm);
        st.jac_evals += 1;
        if jm.a.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::Singular);
        }
        let mut jac_current = true;
        let mut lu_valid = false;
        let mut lu_c = 0.0;
        let mut last_newton_fail = false;

        while t < t1 {
            // ---------------- one step
            let min_step = 1e-12f64.max(16.0 * f64::EPSILON * t.abs());
            let (tnew, newton_iters) = loop {
                if h < min_step {
                    return Err(if last_newton_fail { SolveError::NewtonFailed { t } } else { SolveError::StepTooSmall { t } });
                }
                if st.steps + st.rejected >= opts.max_steps {
                    return Err(SolveError::TooManySteps);
                }
                let mut tnew = t + h;
                if tnew >= t1 || t1 - tnew < 1e-9 * h {
                    tnew = t1;
                    let f = (tnew - t) / h;
                    change_d(&mut d, order, f);
                    n_equal = 0;
                    lu_valid = false;
                    h = tnew - t;
                }
                for i in 0..n {
                    let mut s = 0.0;
                    for k in 0..=order {
                        s += d[k][i];
                    }
                    ypred[i] = s;
                    scale[i] = atol[i] + rtol * s.abs();
                }
                for i in 0..n {
                    let mut s = 0.0;
                    for k in 1..=order {
                        s += d[k][i] * gamma[k];
                    }
                    psi[i] = s / alpha[order];
                }
                let c = h / alpha[order];
                let mut converged = false;
                let mut iters = 0;
                loop {
                    if !lu_valid || (c / lu_c - 1.0).abs() > 0.3 {
                        st.lu += 1;
                        match lu.factor(c, &jm) {
                            Ok(()) => {
                                lu_valid = true;
                                lu_c = c;
                            }
                            Err(_) => {
                                lu_valid = false;
                                break;
                            }
                        }
                    }
                    // simplified Newton
                    ynew.copy_from_slice(&ypred);
                    dd.iter_mut().for_each(|v| *v = 0.0);
                    let mut dy_norm_old = f64::NAN;
                    converged = false;
                    iters = 0;
                    for k in 0..NEWTON_MAXITER {
                        iters = k + 1;
                        rhs.f(sec, tnew, &ynew, &mut fy);
                        st.f_evals += 1;
                        if fy.iter().any(|v| !v.is_finite()) {
                            break;
                        }
                        for i in 0..n {
                            dy[i] = c * fy[i] - psi[i] - dd[i];
                        }
                        lu.solve(&mut dy);
                        let dy_norm = rms(&dy, &scale);
                        if !dy_norm.is_finite() {
                            break;
                        }
                        let rate = if dy_norm_old.is_nan() { f64::NAN } else { dy_norm / dy_norm_old };
                        if !rate.is_nan()
                            && (rate >= 1.0 || rate.powi((NEWTON_MAXITER - k) as i32) / (1.0 - rate) * dy_norm > newton_tol)
                        {
                            break;
                        }
                        for i in 0..n {
                            ynew[i] += dy[i];
                            dd[i] += dy[i];
                        }
                        if dy_norm == 0.0 || (!rate.is_nan() && rate / (1.0 - rate) * dy_norm < newton_tol) {
                            converged = true;
                            break;
                        }
                        dy_norm_old = dy_norm;
                    }
                    if converged || jac_current {
                        break;
                    }
                    jm.clear();
                    rhs.jac(sec, tnew, &ypred, &mut jm);
                    st.jac_evals += 1;
                    if jm.a.iter().any(|v| !v.is_finite()) {
                        return Err(SolveError::Singular);
                    }
                    jac_current = true;
                    lu_valid = false;
                }
                if !converged {
                    st.newton_fails += 1;
                    last_newton_fail = true;
                    h *= 0.5;
                    change_d(&mut d, order, 0.5);
                    n_equal = 0;
                    lu_valid = false;
                    continue;
                }
                last_newton_fail = false;
                let safety = 0.9 * (2 * NEWTON_MAXITER + 1) as f64 / (2 * NEWTON_MAXITER + iters) as f64;
                for i in 0..n {
                    scale[i] = atol[i] + rtol * ynew[i].abs();
                    dy[i] = error_const[order] * dd[i];
                }
                let err = rms(&dy, &scale);
                if err > 1.0 {
                    st.rejected += 1;
                    let f = MIN_FACTOR.max(safety * err.powf(-1.0 / (order as f64 + 1.0)));
                    h *= f;
                    change_d(&mut d, order, f);
                    n_equal = 0;
                    // LU kept unless c moved by more than 30%
                    continue;
                }
                break (tnew, iters);
            };
            // ---------------- accepted
            st.steps += 1;
            st.max_newton_iters = st.max_newton_iters.max(newton_iters);
            n_equal += 1;
            t = tnew;
            y.copy_from_slice(&ynew);
            jac_current = false;
            for i in 0..n {
                d[order + 2][i] = dd[i] - d[order + 1][i];
                d[order + 1][i] = dd[i];
            }
            for k in (0..=order).rev() {
                for i in 0..n {
                    d[k][i] += d[k + 1][i];
                }
            }
            // interpolated output on (told, t]
            while next_out < out_t.len() && out_t[next_out] <= t {
                let to = out_t[next_out];
                if to == t {
                    yout.copy_from_slice(&y);
                } else {
                    yout.copy_from_slice(&d[0]);
                    let mut p = 1.0;
                    for j in 0..order {
                        p *= (to - (t - h * j as f64)) / (h * (j as f64 + 1.0));
                        for i in 0..n {
                            yout[i] += d[j + 1][i] * p;
                        }
                    }
                }
                on_out(next_out, &yout);
                next_out += 1;
            }
            if t >= t1 {
                break;
            }
            if n_equal < order + 1 {
                continue;
            }
            // order and step-size change
            let em = if order > 1 {
                for i in 0..n {
                    dy[i] = error_const[order - 1] * d[order][i];
                }
                rms(&dy, &scale)
            } else {
                f64::INFINITY
            };
            let ep = if order < MAX_ORDER {
                for i in 0..n {
                    dy[i] = error_const[order + 1] * d[order + 2][i];
                }
                rms(&dy, &scale)
            } else {
                f64::INFINITY
            };
            for i in 0..n {
                dy[i] = error_const[order] * dd[i];
            }
            let ec = rms(&dy, &scale);
            let norms = [em, ec, ep];
            let mut best = 0usize;
            let mut fbest = -1.0;
            for (k, e) in norms.iter().enumerate() {
                let f = if *e == 0.0 { f64::INFINITY } else { e.powf(-1.0 / (order + k) as f64) };
                if f > fbest {
                    fbest = f;
                    best = k;
                }
            }
            order = order + best - 1;
            let safety = 0.9 * (2 * NEWTON_MAXITER + 1) as f64 / (2 * NEWTON_MAXITER + newton_iters) as f64;
            let f = MAX_FACTOR.min(safety * fbest);
            h *= f;
            change_d(&mut d, order, f);
            n_equal = 0;
            // the LU is kept while c = h/alpha stays within 30% (see the factor test)
        }
    }
    Ok(st)
}
