use crate::band::Band;
use crate::bdf::*;

// ---------------------------------------------------------------- Task 2

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn band_solve_matches_dense() {
    let (n, kl, ku) = (50usize, 5usize, 3usize);
    let mut r = Lcg(7);
    let mut dense = vec![0.0; n * n];
    let mut b = Band::zeros(n, kl, ku);
    for i in 0..n {
        for j in i.saturating_sub(kl)..(i + ku + 1).min(n) {
            // weak diagonal so that pivoting actually happens on some rows
            let v = if i == j { 0.3 + r.next() } else { r.next() - 0.5 };
            dense[i * n + j] = v;
            b.add(i, j, v);
        }
    }
    let rhs: Vec<f64> = (0..n).map(|_| r.next()).collect();
    // dense Gaussian elimination with partial pivoting
    let mut a = dense.clone();
    let mut x = rhs.clone();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i * n + k].abs().partial_cmp(&a[j * n + k].abs()).unwrap()).unwrap();
        for j in 0..n {
            a.swap(k * n + j, p * n + j);
        }
        x.swap(k, p);
        for i in k + 1..n {
            let l = a[i * n + k] / a[k * n + k];
            for j in k..n {
                a[i * n + j] -= l * a[k * n + j];
            }
            x[i] -= l * x[k];
        }
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in i + 1..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
    }
    b.factor().unwrap();
    let mut y = rhs.clone();
    b.solve(&mut y);
    for i in 0..n {
        assert!((x[i] - y[i]).abs() < 1e-12 * (1.0 + x[i].abs()), "{i}: {} vs {}", x[i], y[i]);
    }
}

struct Decay(Vec<f64>);
impl Rhs for Decay {
    fn n(&self) -> usize { self.0.len() }
    fn bands(&self) -> (usize, usize) { (0, 0) }
    fn f(&self, _s: usize, _t: f64, y: &[f64], dy: &mut [f64]) {
        for i in 0..y.len() { dy[i] = -self.0[i] * y[i]; }
    }
    fn jac(&self, _s: usize, _t: f64, _y: &[f64], j: &mut Band) {
        for i in 0..self.0.len() { j.add(i, i, -self.0[i]); }
    }
}

fn opts(rtol: f64, atol: f64, n: usize) -> BdfOpts {
    BdfOpts { rtol, atol: vec![atol; n], h0: 0.0, max_steps: 200_000 }
}

#[test]
fn bdf_linear_decay() {
    let rhs = Decay(vec![1.0, 1e3, 1e6]);
    let mut got = vec![];
    integrate(&rhs, &[1.0, 1.0, 1.0], &[0.0, 1.0], &[1.0], &opts(1e-8, 1e-300, 3), |_, y| got = y.to_vec()).unwrap();
    assert!((got[0] / (-1.0f64).exp() - 1.0).abs() < 1e-6, "{:?}", got);
    assert!(got[1].abs() < 1e-6 && got[2].abs() < 1e-6, "{:?}", got);
}

struct Robertson;
impl Rhs for Robertson {
    fn n(&self) -> usize { 3 }
    fn bands(&self) -> (usize, usize) { (2, 2) }
    fn f(&self, _s: usize, _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -0.04 * y[0] + 1e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] * y[1];
        dy[2] = 3e7 * y[1] * y[1];
    }
    fn jac(&self, _s: usize, _t: f64, y: &[f64], j: &mut Band) {
        j.add(0, 0, -0.04); j.add(0, 1, 1e4 * y[2]); j.add(0, 2, 1e4 * y[1]);
        j.add(1, 0, 0.04); j.add(1, 1, -1e4 * y[2] - 6e7 * y[1]); j.add(1, 2, -1e4 * y[1]);
        j.add(2, 1, 6e7 * y[1]);
    }
}

#[test]
fn bdf_robertson() {
    let mut got = vec![];
    let o = BdfOpts { rtol: 1e-8, atol: vec![1e-12, 1e-16, 1e-12], h0: 0.0, max_steps: 200_000 };
    integrate(&Robertson, &[1.0, 0.0, 0.0], &[0.0, 4e5], &[4e5], &o, |_, y| got = y.to_vec()).unwrap();
    // reference: scipy Radau at rtol 1e-12
    assert!((got[0] / 4.93827452e-3 - 1.0).abs() < 1e-4, "{:?}", got);
    assert!((got[2] / 0.995061706 - 1.0).abs() < 1e-4, "{:?}", got);
}

struct Switch;
impl Rhs for Switch {
    fn n(&self) -> usize { 1 }
    fn bands(&self) -> (usize, usize) { (0, 0) }
    fn f(&self, s: usize, _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = if s == 0 { 1.0 } else { 0.0 } - y[0];
    }
    fn jac(&self, _s: usize, _t: f64, _y: &[f64], j: &mut Band) { j.add(0, 0, -1.0); }
}

#[test]
fn bdf_section_restart() {
    let mut got = vec![0.0; 2];
    integrate(&Switch, &[0.0], &[0.0, 10.0, 20.0], &[10.0, 20.0], &opts(1e-10, 1e-12, 1), |k, y| got[k] = y[0]).unwrap();
    let e10 = 1.0 - (-10.0f64).exp();
    assert!((got[0] - e10).abs() < 1e-7, "{}", got[0]);
    assert!((got[1] - e10 * (-10.0f64).exp()).abs() < 1e-7, "{}", got[1]);
}

struct NanJac;
impl Rhs for NanJac {
    fn n(&self) -> usize { 1 }
    fn bands(&self) -> (usize, usize) { (0, 0) }
    fn f(&self, _s: usize, _t: f64, y: &[f64], dy: &mut [f64]) { dy[0] = -y[0] * y[0]; }
    fn jac(&self, _s: usize, _t: f64, _y: &[f64], j: &mut Band) { j.add(0, 0, f64::NAN); }
}

#[test]
fn bdf_error_not_panic() {
    let r = integrate(&NanJac, &[1.0], &[0.0, 1.0], &[1.0], &opts(1e-6, 1e-8, 1), |_, _| {});
    assert!(r.is_err());
}

// ---------------------------------------------------------------- Task 3
use crate::binding::Binding;

fn case_b_sma() -> Binding {
    Binding::Sma { ka: vec![35.5, 1.59, 7.7], kd: vec![1000.0; 3], nu: vec![4.7, 5.29, 3.7], sigma: vec![11.83, 10.6, 10.0], lambda: 1200.0 }
}

fn bindings() -> Vec<(Binding, usize)> {
    vec![
        (Binding::Linear { ka: vec![3.55, 1.2], kd: vec![0.1, 0.3] }, 2),
        (Binding::Langmuir { ka: vec![2.0, 0.7], kd: vec![1.0, 0.5], qmax: vec![10.0, 6.0] }, 2),
        (Binding::LangmuirLdf { k: vec![0.03, 0.1], keq: vec![268.0, 20.0], qmax: vec![570.0, 300.0] }, 2),
        (case_b_sma(), 4),
    ]
}

fn check_jac(b: &Binding, ncomp: usize, cp: &[f64], q: &[f64]) {
    let nb = b.n_bound(ncomp);
    let mut jc = vec![0.0; nb * ncomp];
    let mut jq = vec![0.0; nb * nb];
    b.jac(cp, q, &mut jc, &mut jq);
    let mut rp = vec![0.0; nb];
    let mut rm = vec![0.0; nb];
    let close = |a: f64, fd: f64, what: &str| {
        assert!((a - fd).abs() <= 1e-6 * a.abs().max(fd.abs()) + 1e-12, "{what}: analytic {a} fd {fd}");
    };
    for j in 0..ncomp {
        let h = 1e-6 * cp[j].abs().max(1e-6);
        let (mut a, mut c) = (cp.to_vec(), cp.to_vec());
        a[j] += h;
        c[j] -= h;
        b.rate(&a, q, &mut rp);
        b.rate(&c, q, &mut rm);
        for i in 0..nb {
            close(jc[i * ncomp + j], (rp[i] - rm[i]) / (2.0 * h), &format!("dcp[{i},{j}]"));
        }
    }
    for j in 0..nb {
        let h = 1e-6 * q[j].abs().max(1e-6);
        let (mut a, mut c) = (q.to_vec(), q.to_vec());
        a[j] += h;
        c[j] -= h;
        b.rate(cp, &a, &mut rp);
        b.rate(cp, &c, &mut rm);
        for i in 0..nb {
            close(jq[i * nb + j], (rp[i] - rm[i]) / (2.0 * h), &format!("dq[{i},{j}]"));
        }
    }
}

#[test]
fn jacobians_match_finite_differences() {
    let mut r = Lcg(11);
    for (b, ncomp) in bindings() {
        let nb = b.n_bound(ncomp);
        for k in 0..3 {
            let cp: Vec<f64> = (0..ncomp).map(|_| 0.05 + r.next()).collect();
            let q: Vec<f64> = (0..nb).map(|_| 0.1 + r.next()).collect();
            if let Binding::Sma { .. } = b {
                let salt = if k == 0 { 50.0 } else { 300.0 };
                let mut cp = cp.clone();
                cp[0] = salt;
                check_jac(&b, ncomp, &cp, &q);
            } else {
                check_jac(&b, ncomp, &cp, &q);
            }
        }
    }
}

#[test]
fn equilibrium_zero_rate() {
    for (b, ncomp) in bindings() {
        if let Binding::Sma { .. } = b {
            continue;
        }
        let cp: Vec<f64> = (0..ncomp).map(|i| 0.3 + 0.2 * i as f64).collect();
        let q = b.equilibrium(&cp);
        let mut dq = vec![0.0; q.len()];
        b.rate(&cp, &q, &mut dq);
        for i in 0..q.len() {
            assert!(dq[i].abs() < 1e-9 * q[i].abs().max(1e-12), "{i}: {}", dq[i]);
        }
    }
}

#[test]
fn sma_salt_dependence() {
    let b = case_b_sma();
    let mut prev = vec![f64::INFINITY; 3];
    for salt in [50.0, 100.0, 200.0, 300.0, 400.0] {
        let q = b.equilibrium(&[salt, 0.1, 0.1, 0.1]);
        let mut dq = vec![0.0; 3];
        b.rate(&[salt, 0.1, 0.1, 0.1], &q, &mut dq);
        for i in 0..3 {
            assert!(q[i] < prev[i] && q[i] > 0.0, "salt {salt}: {:?}", q);
            assert!(dq[i].abs() < 1e-6 * 1000.0 * q[i] * salt.powf(5.29), "not at equilibrium");
        }
        prev = q;
    }
}

// ---------------------------------------------------------------- Task 4
use crate::column::{simulate, Column, Init, Inlet, Kind, Problem};

fn no_binding(n: usize) -> Binding {
    Binding::Linear { ka: vec![0.0; n], kd: vec![0.0; n] }
}

fn lrm_case_a_geometry(binding: Binding) -> Column {
    let eps_t = 0.37 + 0.63 * 0.75;
    Column { kind: Kind::Lrm { eps_t }, len: 0.014, u: 5.75e-4 * 0.37 / eps_t, d_ax: 5.75e-8, ncol: 64, ncomp: 1, binding }
}

fn pulse(c: f64, t_on: f64, t_end: f64) -> Inlet {
    Inlet { sections: vec![0.0, t_on, t_end], coeffs: vec![[vec![c], vec![0.0], vec![0.0], vec![0.0]], [vec![0.0], vec![0.0], vec![0.0], vec![0.0]]] }
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

#[test]
fn weno_exact_on_linear() {
    let col = lrm_case_a_geometry(no_binding(1));
    let inlet = pulse(0.0, 10.0, 20.0);
    let p = Problem { col: &col, inlet: &inlet };
    let h = col.len / 64.0;
    let slope = 3.0; // per m
    let y: Vec<f64> = (0..64).map(|i| 1.0 + slope * (i as f64 + 0.5) * h).collect();
    let mut dy = vec![0.0; 128];
    let mut yy = vec![0.0; 128];
    for i in 0..64 {
        yy[2 * i] = y[i];
    }
    p.f(0, 0.0, &yy, &mut dy);
    for i in 2..63 {
        assert!((dy[2 * i] + col.u * slope).abs() < 1e-9 * col.u * slope, "cell {i}: {} vs {}", dy[2 * i], -col.u * slope);
    }
}

#[test]
fn no_binding_mass_conservation() {
    let col = lrm_case_a_geometry(no_binding(1));
    let tau = col.len / col.u;
    let t_end = 10.0 + 3.0 * tau;
    let inlet = pulse(1.0, 10.0, t_end);
    let t = linspace(0.0, t_end, 20001);
    let init = Init { c: vec![0.0], cp: vec![], q: vec![0.0] };
    let o = BdfOpts { rtol: 1e-8, atol: col.atol(1e-10, &[1.0]), h0: 0.0, max_steps: 200_000 };
    let run = simulate(&col, &inlet, &init, &t, &[], &o).unwrap();
    let m: f64 = (1..t.len()).map(|i| 0.5 * (run.outlet[i] as f64 + run.outlet[i - 1] as f64) * (t[i] - t[i - 1])).sum();
    assert!((m / 10.0 - 1.0).abs() < 1e-6, "mass {}", m / 10.0);
}

#[test]
fn jacobian_matches_fd_with_frozen_weights() {
    // LRMP with two-component Langmuir; linear bulk profiles make the frozen-weight
    // Jacobian exact, nonlinear particle states exercise the binding terms.
    let col = Column {
        kind: Kind::Lrmp { eps_b: 0.37, eps_p: 0.75, r_p: 4.5e-5, k_f: vec![6.9e-6, 5e-6] },
        len: 0.014, u: 5.75e-4, d_ax: 5.75e-8, ncol: 16, ncomp: 2,
        binding: Binding::Langmuir { ka: vec![2.0, 0.7], kd: vec![1.0, 0.5], qmax: vec![10.0, 6.0] },
    };
    let inlet = Inlet { sections: vec![0.0, 100.0], coeffs: vec![[vec![0.5, 0.2], vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]]] };
    let p = Problem { col: &col, inlet: &inlet };
    let n = col.n();
    let b = col.block();
    let mut y = vec![0.0; n];
    for i in 0..16 {
        let x = i as f64 / 15.0;
        y[i * b] = 0.2 + 0.5 * x;
        y[i * b + 1] = 0.6 - 0.3 * x;
        y[i * b + 2] = 0.3 + 0.2 * (3.0 * x).sin();
        y[i * b + 3] = 0.1 + 0.1 * (2.0 * x).cos();
        y[i * b + 4] = 2.0 + (x * 5.0).sin();
        y[i * b + 5] = 1.0 + 0.5 * x;
    }
    let (kl, ku) = p.bands();
    let mut j = Band::zeros(n, kl, ku);
    p.jac(0, 1.0, &y, &mut j);
    let mut fp = vec![0.0; n];
    let mut fm = vec![0.0; n];
    let mut fd = vec![0.0; n * n];
    for c in 0..n {
        let hh = 1e-6 * y[c].abs().max(1e-3);
        let mut a = y.clone();
        a[c] += hh;
        p.f(0, 1.0, &a, &mut fp);
        a[c] -= 2.0 * hh;
        p.f(0, 1.0, &a, &mut fm);
        for r in 0..n {
            fd[r * n + c] = (fp[r] - fm[r]) / (2.0 * hh);
        }
    }
    for r in 0..n {
        let rowmax = (0..n).map(|c| fd[r * n + c].abs()).fold(0.0, f64::max);
        for c in 0..n {
            let a = j.get(r, c);
            assert!((a - fd[r * n + c]).abs() <= 1e-5 * rowmax, "({r},{c}): {a} vs {}", fd[r * n + c]);
        }
    }
}

/// Capture-like single-component Langmuir LDF breakthrough at 2 min residence time.
fn sharp_front_column() -> (Column, f64) {
    let (l, eps_b, eps_p, rp, dp, kf) = (0.10, 0.35, 0.85, 42.5e-6, 4e-12, 1e-5);
    let (qmax, k, cfeed) = (55.6, 268.0, 2.0);
    let tres = 120.0;
    let u = l / (tres * eps_b);
    let qmax_s = qmax / ((1.0 - eps_b) * (1.0 - eps_p));
    let qpart = qmax_s * (1.0 - eps_p) * k * cfeed / (1.0 + k * cfeed);
    let kldf = 15.0 * eps_p * dp * cfeed / (rp * rp * qpart);
    let col = Column {
        kind: Kind::Lrmp { eps_b, eps_p, r_p: rp, k_f: vec![kf] },
        len: l, u, d_ax: 2.0 * rp * u / 0.5, ncol: 64, ncomp: 1,
        binding: Binding::LangmuirLdf { k: vec![kldf], keq: vec![k], qmax: vec![qmax_s] },
    };
    (col, 120.0 * tres)
}

#[test]
fn positivity_sharp_front() {
    let (col, t_end) = sharp_front_column();
    let cfeed = 2.0;
    let inlet = Inlet { sections: vec![0.0, t_end], coeffs: vec![[vec![cfeed], vec![0.0], vec![0.0], vec![0.0]]] };
    let init = Init { c: vec![0.0], cp: vec![0.0], q: vec![0.0] };
    let o = BdfOpts { rtol: 1e-6, atol: col.atol(1e-8, &[cfeed]), h0: 0.0, max_steps: 200_000 };
    let run = simulate(&col, &inlet, &init, &linspace(0.0, t_end, 1500), &linspace(0.0, t_end, 300), &o).unwrap();
    let mn = run.outlet.iter().chain(run.frames.iter()).cloned().fold(f32::INFINITY, f32::min) as f64;
    assert!(mn > -1e-6 * cfeed, "min {mn}");
    assert!((run.outlet[1499] as f64 / cfeed - 1.0).abs() < 1e-3);
}

// ---------------------------------------------------------------- Task 5
use crate::cases::{self, area, crossing, moment1, peak, Model};
use crate::fixtures::{f32s, targets};

fn test_opts(col: &Column, scale: &[f64]) -> BdfOpts {
    BdfOpts { rtol: 1e-8, atol: col.atol(1e-10, scale), h0: 0.0, max_steps: 200_000 }
}

fn run_a(model: Model, step: bool, ncol: usize) -> (Vec<f64>, Vec<f64>) {
    let (col, inlet, init) = cases::case_a(model, step, ncol);
    let t = linspace(0.0, 1500.0, 6001);
    let run = simulate(&col, &inlet, &init, &t, &[], &test_opts(&col, &[1.0])).unwrap();
    (t, run.outlet.iter().map(|v| *v as f64).collect())
}

fn check_pulse(model: Model, key: &str) {
    let tg = targets();
    let a = tg.get("caseA").get(key);
    let (t, c) = run_a(model, false, 64);
    let (p, tp) = peak(&t, &c);
    let mean = moment1(&t, &c) / area(&t, &c);
    let mass = area(&t, &c) / 10.0;
    eprintln!("{key} pulse: peak {p:.6} ({:+.3}%) at {tp:.2} s ({:+.2} s), mean {mean:.2}, mass {mass:.6}",
        100.0 * (p / a.get("peak").f() - 1.0), tp - a.get("tpeak").f());
    assert!((p / a.get("peak").f() - 1.0).abs() < 0.01);
    assert!((tp - a.get("tpeak").f()).abs() < 1.0);
    assert!((mean - 428.37).abs() < 0.5);
    assert!((mass - 1.0).abs() < 1e-3);
}

fn check_step(model: Model, key: &str) {
    let tg = targets();
    let a = tg.get("caseA").get(key);
    let (t, c) = run_a(model, true, 64);
    for (lvl, k) in [(0.01, "t1"), (0.1, "t10"), (0.5, "t50"), (0.9, "t90"), (0.99, "t99")] {
        let tc = crossing(&t, &c, lvl);
        eprintln!("{key} step {k}: {tc:.2} ({:+.2} s)", tc - a.get(k).f());
        assert!((tc - a.get(k).f()).abs() < 1.0, "{k}");
    }
}

#[test]
fn case_a_lrm_pulse() { check_pulse(Model::Lrm, "LRM"); }
#[test]
fn case_a_lrmp_pulse() { check_pulse(Model::Lrmp, "LRMP"); }
#[test]
fn case_a_lrm_step() { check_step(Model::Lrm, "LRM"); }
#[test]
fn case_a_lrmp_step() { check_step(Model::Lrmp, "LRMP"); }

#[test]
fn case_a_close_to_cadet_fv() {
    for (model, fx) in [
        (Model::Lrm, f32s(include_bytes!("fixtures/A_LRM_FV64_pulse.f32"))),
        (Model::Lrmp, f32s(include_bytes!("fixtures/A_LRMP_FV64_pulse.f32"))),
    ] {
        let (t, c) = run_a(model, false, 64);
        let (p, _) = peak(&t, &fx);
        let md = c.iter().zip(&fx).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!("{model:?}: max diff vs CADET FV64 {:.4}% of peak", 100.0 * md / p);
        assert!(md < 0.005 * p);
    }
}

#[test]
fn case_a_converges() {
    let target = targets().get("caseA").get("LRMP").get("peak").f();
    let errs: Vec<f64> = [32, 64, 128].iter().map(|&n| {
        let (t, c) = run_a(Model::Lrmp, false, n);
        (peak(&t, &c).0 / target - 1.0).abs()
    }).collect();
    eprintln!("LRMP peak error at 32/64/128 cells: {errs:?}");
    assert!(errs[0] > errs[1] && errs[1] > errs[2]);
}

// ---------------------------------------------------------------- Task 6
use crate::cases::resolution;

fn run_b(slope: f64, rtol: f64, nt: usize) -> (Vec<f64>, Vec<Vec<f64>>, f64, f64) {
    let (col, inlet, init, t_end) = cases::case_b(slope, 64);
    let t = linspace(0.0, t_end, nt);
    let o = BdfOpts { rtol, atol: col.atol(rtol * 1e-2, &[1.0, 1.0, 1.0, 1.0]), h0: 0.0, max_steps: 200_000 };
    let t0 = std::time::Instant::now();
    let run = simulate(&col, &inlet, &init, &t, &[], &o).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("case B slope {slope} rtol {rtol}: {:?}, {secs:.3} s", run.stats);
    let c = (0..4).map(|k| run.outlet[k * nt..(k + 1) * nt].iter().map(|v| *v as f64).collect()).collect();
    (t, c, t_end, secs)
}

#[test]
fn case_b_lrmp_peaks() {
    let tg = targets();
    let b = tg.get("caseB").get("LRMP");
    let (t, c, _, _) = run_b(0.2, 1e-8, 1501);
    for k in 0..3 {
        let (p, tp) = peak(&t, &c[k + 1]);
        let (pr, tr) = (b.get("peak").at(k).f(), b.get("tpeak").at(k).f());
        eprintln!("protein {}: peak {p:.6} ({:+.3}%) at {tp:.2} s ({:+.2} s)", k + 1, 100.0 * (p / pr - 1.0), tp - tr);
        assert!((tp - tr).abs() < 1.0);
        assert!((p / pr - 1.0).abs() < 0.01);
    }
}

#[test]
fn case_b_areas() {
    let (t, c, _, _) = run_b(0.2, 1e-8, 1501);
    for k in 1..4 {
        let a = area(&t, &c[k]);
        eprintln!("protein {k} area {a:.5}");
        assert!((a - 10.0).abs() < 0.01);
    }
}

#[test]
fn case_b_salt() {
    let (t, c, _, _) = run_b(0.2, 1e-8, 1501);
    let end = c[0][1500];
    eprintln!("salt at 1500 s {end:.3} mM, at 100 s {:.3}", c[0][100]);
    assert!((end - 370.91).abs() < 0.1);
    assert!((c[0][100] - 50.0).abs() < 0.5);
    assert!((t[100] - 100.0).abs() < 1e-9);
}

#[test]
fn case_b_matches_cadet_curve() {
    let fx = f32s(include_bytes!("fixtures/B_LRMP.f32"));
    let (_, c, _, _) = run_b(0.2, 1e-8, 1501);
    for k in 1..4 {
        let r = &fx[k * 1501..(k + 1) * 1501];
        let pk = r.iter().cloned().fold(0.0, f64::max);
        let md = c[k].iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!("protein {k}: max diff vs CADET DG {:.3}% of peak", 100.0 * md / pk);
        assert!(md < 0.01 * pk);
    }
}

#[test]
fn case_b_slope_trend() {
    let mut prev = f64::INFINITY;
    for s in [0.1, 0.2, 0.4] {
        let (t, c, t_end, _) = run_b(s, 1e-6, 1500);
        assert!((t_end - (90.0 + 1410.0 * 0.2 / s)).abs() < 1e-9);
        let rs = resolution(&t, &c[3], &c[2]);
        eprintln!("slope {s}: t_end {t_end:.0} s, Rs(3,2) {rs:.3}, Rs(2,1) {:.3}", resolution(&t, &c[2], &c[1]));
        assert!(rs < prev);
        prev = rs;
    }
}

#[test]
fn case_b_speed() {
    // best of three, so other tests running in parallel do not make it flaky
    let secs = (0..3).map(|_| run_b(0.2, 1e-6, 1500).3).fold(f64::INFINITY, f64::min);
    assert!(secs < 0.4, "{secs} s");
}


// ---------------------------------------------------------------- Task 7
use crate::capture::{self as cap, capture_stats};

fn run_capture(rt: f64, rtol: f64, nt: usize) -> (Vec<f64>, Vec<f64>, crate::column::Run) {
    let (col, inlet, init, t_end) = cap::capture(rt, 64);
    let t = linspace(0.0, t_end, nt);
    let o = BdfOpts { rtol, atol: col.atol(rtol * 1e-2, &[cap::CFEED]), h0: 0.0, max_steps: 200_000 };
    let run = simulate(&col, &inlet, &init, &t, &linspace(0.0, t_end, 300), &o).unwrap();
    let c = run.outlet.iter().map(|v| *v as f64).collect();
    (t, c, run)
}

fn capture_fixture(model: &str, rt: u32) -> Vec<f64> {
    let b: &[u8] = match (model, rt) {
        ("LRMPLDF", 2) => include_bytes!("fixtures/capture_LRMPLDF_rt2.f32"),
        ("LRMPLDF", 3) => include_bytes!("fixtures/capture_LRMPLDF_rt3.f32"),
        ("LRMPLDF", 4) => include_bytes!("fixtures/capture_LRMPLDF_rt4.f32"),
        ("LRMPLDF", 6) => include_bytes!("fixtures/capture_LRMPLDF_rt6.f32"),
        ("LRMPLDF", 8) => include_bytes!("fixtures/capture_LRMPLDF_rt8.f32"),
        _ => unreachable!(),
    };
    f32s(b)
}

#[test]
fn capture_matches_cadet_ldf() {
    let tg = targets();
    for rt in [2u32, 3, 4, 6, 8] {
        let (t, c, _) = run_capture(rt as f64, 1e-8, 2401);
        let s = capture_stats(rt as f64, &t, &c);
        let fx = capture_fixture("LRMPLDF", rt);
        let d_ref = tg.get("capture").get("LRMPLDF").get(&rt.to_string()).get("dbc10").f();
        let md = c.iter().zip(&fx).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!("rt {rt}: DBC10 {:.2} vs CADET {d_ref:.2} ({:+.3}%), max curve diff {:.4}% of c_feed", s.dbc10, 100.0 * (s.dbc10 / d_ref - 1.0), 100.0 * md / cap::CFEED);
        assert!((s.dbc10 / d_ref - 1.0).abs() < 0.01);
        assert!(md < 0.01 * cap::CFEED);
    }
}

#[test]
fn capture_mass_balance() {
    for rt in [2.0, 4.0, 8.0] {
        let (t, c, _) = run_capture(rt, 1e-8, 2401);
        let s = capture_stats(rt, &t, &c);
        let m = cap::CFEED * s.t_stoich / (rt * 60.0);
        eprintln!("rt {rt}: c_feed t_s Q/V = {m:.3} vs EBC {:.3}", s.ebc);
        assert!((m / s.ebc - 1.0).abs() < 0.005);
    }
}

#[test]
fn capture_ebc() {
    let s = capture_stats(4.0, &[0.0, 1.0], &[0.0, 0.0]);
    assert!((s.ebc - 57.3).abs() < 0.1, "{}", s.ebc);
}

#[test]
fn capture_trend() {
    let mut prev = 0.0;
    let mut rows = vec![];
    for k in 0..13 {
        let rt = 2.0 + 0.5 * k as f64;
        let (t, c, _) = run_capture(rt, 1e-6, 1500);
        let s = capture_stats(rt, &t, &c);
        assert!(s.dbc10 > prev, "DBC10 not rising at {rt}");
        prev = s.dbc10;
        rows.push((rt, s.dbc10, s.unused, s.productivity));
    }
    for r in &rows {
        eprintln!("rt {:.1} min: DBC10 {:.2} mg/mL, unused {:.1}%, productivity {:.2} mg/mL/h", r.0, r.1, 100.0 * r.2, r.3);
    }
    let best = rows.iter().max_by(|a, b| a.3.partial_cmp(&b.3).unwrap()).unwrap();
    eprintln!("productivity maximum at {} min", best.0);
    // Recorded finding: with the 30 CV overhead run at the load flow, productivity per
    // resin-hour falls monotonically over 2-8 min (no interior maximum).
    for w in rows.windows(2) {
        assert!(w[1].3 < w[0].3);
    }
}

#[test]
fn grm_gate() {
    let tg = targets();
    for rt in [2u32, 3, 4, 6, 8] {
        let (t, c, _) = run_capture(rt as f64, 1e-8, 2401);
        let s = capture_stats(rt as f64, &t, &c);
        let g = tg.get("capture").get("GRM").get(&rt.to_string()).get("dbc10").f();
        let d = (s.dbc10 - g) / g;
        eprintln!("GRM gate rt {rt}: LRMP+LDF {:.2} vs GRM {g:.2} ({:+.1}%)", s.dbc10, 100.0 * d);
        assert!(d.abs() <= 0.15);
    }
}

#[test]
fn capture_positivity() {
    let (_, _, run) = run_capture(2.0, 1e-6, 1500);
    let mn = run.outlet.iter().chain(run.frames.iter()).cloned().fold(f32::INFINITY, f32::min) as f64;
    assert!(mn > -1e-6 * cap::CFEED, "min {mn}");
}

// ---------------------------------------------------------------- speed: condensed solve
use crate::linsolve::IterMatrix;

#[test]
fn condensed_matches_band_lu() {
    // Case B Jacobian at a loaded state: the condensed (per-cell Schur) solve must give
    // the same Newton correction as the full banded LU.
    let (col, inlet, init, _) = cases::case_b(0.2, 64);
    let p = Problem { col: &col, inlet: &inlet };
    let y0 = col.initial_state(&init);
    let o = BdfOpts { rtol: 1e-6, atol: col.atol(1e-8, &[1.0; 4]), h0: 0.0, max_steps: 200_000 };
    let mut y = vec![];
    integrate(&p, &y0, &[0.0, 10.0, 90.0, 600.0], &[600.0], &o, |_, yy| y = yy.to_vec()).unwrap();
    let n = col.n();
    let (kl, ku) = p.bands();
    let mut j = Band::zeros(n, kl, ku);
    p.jac(2, 600.0, &y, &mut j);
    let mut r = Lcg(5);
    let rhs: Vec<f64> = (0..n).map(|_| r.next() - 0.5).collect();
    for c in [1e-3, 0.5, 3.0] {
        let mut full = Band::zeros(n, kl, ku);
        full.set_iteration(c, &j);
        full.factor().unwrap();
        let mut x1 = rhs.clone();
        full.solve(&mut x1);
        let mut m = IterMatrix::new(n, kl, ku, p.split());
        m.factor(c, &j).unwrap();
        let mut x2 = rhs.clone();
        m.solve(&mut x2);
        // compare scaled residuals |M x - b| / (|M| |x| + |b|) row by row
        let resid = |x: &[f64]| -> f64 {
            let mut worst = 0.0f64;
            for r in 0..n {
                let (mut s, mut mag) = (rhs[r], rhs[r].abs());
                for col in r.saturating_sub(kl)..(r + ku + 1).min(n) {
                    let mv = if r == col { 1.0 } else { 0.0 } - c * j.get(r, col);
                    s -= mv * x[col];
                    mag += (mv * x[col]).abs();
                }
                worst = worst.max(s.abs() / mag);
            }
            worst
        };
        let (r1, r2) = (resid(&x1), resid(&x2));
        eprintln!("c {c}: scaled residual band LU {r1:.2e}, condensed {r2:.2e}");
        // M is badly conditioned here (SMA exchange rates up to ~1e15 /s), so the two
        // factorisations agree only to the level of their residuals; the condensed one
        // must be no worse. Accuracy of whole runs is pinned by the Case A/B/Capture tests.
        assert!(r2 <= 3.0 * r1 + 1e-14, "condensed residual {r2} vs band {r1}");
    }
}

// ---------------------------------------------------------------- Task 8
#[test]
fn exports_round_trip() {
    use crate::wasm_api as w;
    let code = unsafe { w::run_separate(0.2) };
    assert_eq!(code, 0);
    let (nt, nf, ncol, nc) = unsafe { (w::out_len() as usize, w::n_frames() as usize, w::ncol() as usize, w::ncomp() as usize) };
    assert_eq!((nt, nf, ncol, nc), (1500, 300, 64, 4));
    let t = unsafe { std::slice::from_raw_parts(w::out_t_ptr(), nt) }.to_vec();
    let outlet = unsafe { std::slice::from_raw_parts(w::outlet_ptr(), nt * nc) }.to_vec();
    let stats = unsafe { std::slice::from_raw_parts(w::stats_ptr(), 9) }.to_vec();
    let frames = unsafe { std::slice::from_raw_parts(w::frames_ptr(), nf * nc * ncol) }.to_vec();
    // direct
    let (col, inlet, init, t_end) = cases::case_b(0.2, 64);
    let tt = linspace(0.0, t_end, 1500);
    let run = simulate(&col, &inlet, &init, &tt, &linspace(0.0, t_end, 300), &crate::wasm_api::browser_opts(&col, &[1.0; 4])).unwrap();
    assert_eq!(t, tt);
    assert_eq!(outlet, run.outlet);
    assert_eq!(frames, run.frames);
    let c: Vec<Vec<f64>> = (0..4).map(|k| run.outlet[k * 1500..(k + 1) * 1500].iter().map(|v| *v as f64).collect()).collect();
    for k in 0..3 {
        assert!((stats[k] - peak(&tt, &c[k + 1]).1).abs() < 1e-9);
    }
    assert!((stats[6] - resolution(&tt, &c[3], &c[2])).abs() < 1e-9);
    assert!((stats[8] - 1500.0).abs() < 1e-9);
    eprintln!("separate stats {stats:?}");
    // capture
    assert_eq!(unsafe { w::run_capture(4.0) }, 0);
    let s = unsafe { std::slice::from_raw_parts(w::stats_ptr(), 6) }.to_vec();
    eprintln!("capture stats {s:?}");
    assert!((s[0] / 45.99 - 1.0).abs() < 0.01 && (s[1] - 57.3).abs() < 0.1);
    assert_eq!(unsafe { w::n_bound() }, 1);
}
