//! Packed column: lumped rate model with pores (LRMP) or without (LRM), finite volumes
//! on an equidistant axial grid. Convection uses WENO face values (WENO5 inside,
//! reduced order near the ends, see weno.rs); dispersion uses central differences. The
//! inlet face carries the Danckwerts total flux u*c_in; the outlet face is pure
//! convection (zero gradient).
//!
//! LRMP state per cell: bulk c (ncomp), total particle amount p (ncomp) and bound q
//! (n_bound). p_k = eps_p*c_p,k + (1-eps_p)*b_k(q) where b_k is the bound amount of
//! component k (bound salt in SMA is Lambda - sum nu_j q_j); c_p is recovered from p and
//! q. With p as the state, dp/dt is the film flux alone, so the very fast binding rates
//! (SMA exchange runs at up to ~1e15 /s) only appear in the q rows of the Jacobian.
//! Written with c_p as the state, those rates would also sit in the c_p rows and cancel
//! against the q rows when the Newton matrix is formed, wiping out the O(1) entries.
//! The LRM keeps c as its state and is meant for non-stiff binding (Case A).

use crate::band::Band;
use crate::bdf::{integrate, BdfOpts, Rhs, SolveError, Stats};
use crate::binding::Binding;
use crate::weno;

#[derive(Clone, Debug)]
pub enum Kind {
    /// Total porosity; the caller passes the matching interstitial velocity.
    Lrm { eps_t: f64 },
    Lrmp { eps_b: f64, eps_p: f64, r_p: f64, k_f: Vec<f64> },
}

#[derive(Clone, Debug)]
pub struct Column {
    pub kind: Kind,
    pub len: f64,
    pub u: f64,
    pub d_ax: f64,
    pub ncol: usize,
    pub ncomp: usize,
    pub binding: Binding,
}

/// Piecewise-cubic inlet: in section s, c_k(t) = a + b*tau + c*tau^2 + d*tau^3 with
/// tau = t - sections[s]; coeffs[s] = [a, b, c, d], each a per-component vector.
#[derive(Clone, Debug)]
pub struct Inlet {
    pub sections: Vec<f64>,
    pub coeffs: Vec<[Vec<f64>; 4]>,
}

impl Inlet {
    pub fn value(&self, sec: usize, t: f64, k: usize) -> f64 {
        let tau = t - self.sections[sec];
        let c = &self.coeffs[sec];
        c[0][k] + tau * (c[1][k] + tau * (c[2][k] + tau * c[3][k]))
    }
}

/// Uniform initial state: bulk c, pore c_p (LRMP only) and bound q (n_bound values).
#[derive(Clone, Debug)]
pub struct Init {
    pub c: Vec<f64>,
    pub cp: Vec<f64>,
    pub q: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Run {
    pub t: Vec<f64>,
    /// component-major, ncomp x nt
    pub outlet: Vec<f32>,
    pub frames_t: Vec<f64>,
    /// bulk c, nframes x ncomp x ncol
    pub frames: Vec<f32>,
    /// bound q, nframes x n_bound x ncol
    pub qframes: Vec<f32>,
    pub stats: Stats,
}

/// A column with its inlet: the right-hand side handed to the integrator.
pub struct Problem<'a> {
    pub col: &'a Column,
    pub inlet: &'a Inlet,
}

impl Column {
    pub fn n_bound(&self) -> usize {
        self.binding.n_bound(self.ncomp)
    }
    pub fn block(&self) -> usize {
        match self.kind {
            Kind::Lrm { .. } => self.ncomp + self.n_bound(),
            Kind::Lrmp { .. } => 2 * self.ncomp + self.n_bound(),
        }
    }
    pub fn n(&self) -> usize {
        self.ncol * self.block()
    }
    /// Offset of the bound states within a cell block.
    pub fn q_off(&self) -> usize {
        match self.kind {
            Kind::Lrm { .. } => self.ncomp,
            Kind::Lrmp { .. } => 2 * self.ncomp,
        }
    }

    pub fn initial_state(&self, init: &Init) -> Vec<f64> {
        let b = self.block();
        let mut y = vec![0.0; self.n()];
        for i in 0..self.ncol {
            let o = i * b;
            y[o..o + self.ncomp].copy_from_slice(&init.c);
            let qo = o + self.q_off();
            y[qo..qo + self.n_bound()].copy_from_slice(&init.q);
            if let Kind::Lrmp { eps_p, .. } = self.kind {
                for k in 0..self.ncomp {
                    y[o + self.ncomp + k] = eps_p * init.cp[k] + (1.0 - eps_p) * self.bound_total(&init.q, k);
                }
            }
        }
        y
    }

    /// Absolute tolerances: `abs * scale[k]` for every liquid state of component k and
    /// for every bound state of component k.
    pub fn atol(&self, abs: f64, scale: &[f64]) -> Vec<f64> {
        let b = self.block();
        let mut a = vec![0.0; self.n()];
        for i in 0..self.ncol {
            let o = i * b;
            for k in 0..self.ncomp {
                a[o + k] = abs * scale[k];
                if let Kind::Lrmp { .. } = self.kind {
                    a[o + self.ncomp + k] = abs * scale[k];
                }
            }
            for j in 0..self.n_bound() {
                a[o + self.q_off() + j] = abs * scale[self.binding.comp_of(j)];
            }
        }
        a
    }

    /// Bound-phase source per liquid component, as a matrix nc x nb mapping dq/dt to
    /// the rate of change of total bound amount of each component (bound salt in SMA
    /// is -sum nu_j q_j).
    fn bound_map(&self) -> Vec<f64> {
        let nc = self.ncomp;
        let nb = self.n_bound();
        let mut m = vec![0.0; nc * nb];
        match &self.binding {
            Binding::Sma { nu, .. } => {
                for j in 0..nb {
                    m[j] = -nu[j];
                    m[(j + 1) * nb + j] = 1.0;
                }
            }
            _ => {
                for j in 0..nb {
                    m[j * nb + j] = 1.0;
                }
            }
        }
        m
    }

    /// Bound amount of liquid component k (per solid volume) for bound states q.
    pub fn bound_total(&self, q: &[f64], k: usize) -> f64 {
        match &self.binding {
            Binding::Sma { nu, lambda, .. } => {
                if k == 0 {
                    lambda - (0..q.len()).map(|j| nu[j] * q[j]).sum::<f64>()
                } else {
                    q[k - 1]
                }
            }
            _ => q[k],
        }
    }

    /// Pore liquid c_p of one LRMP cell block [c, p, q].
    pub fn pore_liquid(&self, cell: &[f64], cp: &mut [f64]) {
        if let Kind::Lrmp { eps_p, .. } = self.kind {
            let nc = self.ncomp;
            let q = &cell[2 * nc..];
            for k in 0..nc {
                cp[k] = (cell[nc + k] - (1.0 - eps_p) * self.bound_total(q, k)) / eps_p;
            }
        }
    }

    /// Frozen-weight coefficients on c_{j-2}..c_{j+2} of the convective value at the
    /// right face of cell j (j = ncol-1 is the outlet face), for component k.
    #[inline]
    fn face_w(&self, y: &[f64], j: usize, k: usize) -> [f64; 5] {
        let b = self.block();
        let o = weno::face_order(j, self.ncol);
        let mut c = [0.0; 5];
        for m in 0..5 {
            let cell = j as isize + m as isize - 2;
            if cell >= 0 && (cell as usize) < self.ncol {
                c[m] = y[cell as usize * b + k];
            }
        }
        weno::coeffs(o, c)
    }

    pub fn simulate(&self, inlet: &Inlet, init: &Init, out_t: &[f64], frame_t: &[f64], opts: &BdfOpts) -> Result<Run, SolveError> {
        simulate(self, inlet, init, out_t, frame_t, opts)
    }
}

impl<'a> Rhs for Problem<'a> {
    fn n(&self) -> usize {
        self.col.n()
    }
    fn bands(&self) -> (usize, usize) {
        let b = self.col.block();
        // cell i couples to cells i-3 ..= i+2 (WENO5 stencils of both faces)
        (4 * b - 1, 3 * b - 1)
    }
    fn split(&self) -> Option<(usize, usize)> {
        Some((self.col.block(), self.col.ncomp))
    }

    fn f(&self, sec: usize, t: f64, y: &[f64], dy: &mut [f64]) {
        let col = self.col;
        let (nc, nb, ncol, b) = (col.ncomp, col.n_bound(), col.ncol, col.block());
        let h = col.len / ncol as f64;
        let (u, d) = (col.u, col.d_ax);
        let at = |i: usize, k: usize| y[i * b + k];
        // transport
        for k in 0..nc {
            let mut fl = u * self.inlet.value(sec, t, k); // left face of cell 0
            for i in 0..ncol {
                let w = col.face_w(y, i, k);
                let mut v = 0.0;
                for m in 0..5 {
                    if w[m] != 0.0 {
                        v += w[m] * at(i + m - 2, k);
                    }
                }
                let fr = if i + 1 < ncol { u * v - d * (at(i + 1, k) - at(i, k)) / h } else { u * v };
                dy[i * b + k] = -(fr - fl) / h;
                fl = fr;
            }
        }
        // particles and binding
        let bm = col.bound_map();
        let mut dq = vec![0.0; nb];
        let mut cpv = vec![0.0; nc];
        let qo = col.q_off();
        for i in 0..ncol {
            let o = i * b;
            match &col.kind {
                Kind::Lrm { eps_t } => {
                    let q = &y[o + qo..o + qo + nb];
                    col.binding.rate(&y[o..o + nc], q, &mut dq);
                    dy[o + qo..o + qo + nb].copy_from_slice(&dq);
                    for k in 0..nc {
                        let bf: f64 = (0..nb).map(|j| bm[k * nb + j] * dq[j]).sum();
                        dy[o + k] -= (1.0 - eps_t) / eps_t * bf;
                    }
                }
                Kind::Lrmp { eps_b, r_p, k_f, .. } => {
                    col.pore_liquid(&y[o..o + b], &mut cpv);
                    let q = &y[o + qo..o + qo + nb];
                    col.binding.rate(&cpv, q, &mut dq);
                    dy[o + qo..o + qo + nb].copy_from_slice(&dq);
                    for k in 0..nc {
                        let film = 3.0 / r_p * k_f[k] * (y[o + k] - cpv[k]);
                        dy[o + k] -= (1.0 - eps_b) / eps_b * film;
                        dy[o + nc + k] = film;
                    }
                }
            }
        }
    }

    fn jac(&self, _sec: usize, _t: f64, y: &[f64], jm: &mut Band) {
        let col = self.col;
        let (nc, nb, ncol, b) = (col.ncomp, col.n_bound(), col.ncol, col.block());
        let h = col.len / ncol as f64;
        let (u, d) = (col.u, col.d_ax);
        // transport: face between cell j and j+1 (j = ncol-1 is the outlet)
        for k in 0..nc {
            for j in 0..ncol {
                // dF/dc over cells j-2 .. j+2
                let w = col.face_w(y, j, k);
                let mut g = [0.0f64; 5];
                for m in 0..5 {
                    g[m] = u * w[m];
                }
                if j + 1 < ncol {
                    g[2] += d / h;
                    g[3] -= d / h;
                }
                // F_{j+1/2} enters cell j with -1/h and cell j+1 with +1/h
                for (m, gm) in g.iter().enumerate() {
                    if *gm == 0.0 {
                        continue;
                    }
                    let cell = j + m - 2;
                    jm.add(j * b + k, cell * b + k, -gm / h);
                    if j + 1 < ncol {
                        jm.add((j + 1) * b + k, cell * b + k, gm / h);
                    }
                }
            }
        }
        // particles and binding
        let bm = col.bound_map();
        let mut dcp = vec![0.0; nb * nc];
        let mut dq = vec![0.0; nb * nb];
        let mut cpv = vec![0.0; nc];
        let qo = col.q_off();
        for i in 0..ncol {
            let o = i * b;
            match &col.kind {
                Kind::Lrm { eps_t } => {
                    let q = &y[o + qo..o + qo + nb];
                    col.binding.jac(&y[o..o + nc], q, &mut dcp, &mut dq);
                    for r in 0..nb {
                        for m in 0..nc {
                            jm.add(o + qo + r, o + m, dcp[r * nc + m]);
                        }
                        for m in 0..nb {
                            jm.add(o + qo + r, o + qo + m, dq[r * nb + m]);
                        }
                    }
                    let f = -(1.0 - eps_t) / eps_t;
                    for k in 0..nc {
                        for j in 0..nb {
                            let w = bm[k * nb + j];
                            if w == 0.0 {
                                continue;
                            }
                            for m in 0..nc {
                                jm.add(o + k, o + m, f * w * dcp[j * nc + m]);
                            }
                            for m in 0..nb {
                                jm.add(o + k, o + qo + m, f * w * dq[j * nb + m]);
                            }
                        }
                    }
                }
                Kind::Lrmp { eps_b, eps_p, r_p, k_f } => {
                    col.pore_liquid(&y[o..o + b], &mut cpv);
                    let q = &y[o + qo..o + qo + nb];
                    col.binding.jac(&cpv, q, &mut dcp, &mut dq);
                    // c_p = (p - (1-eps_p) b(q)) / eps_p:  dc_p,k/dp_k = 1/eps_p,
                    // dc_p,k/dq_m = g(k, m) = -(1-eps_p)/eps_p * B[k][m]
                    let g = |k: usize, m: usize| -(1.0 - eps_p) / eps_p * bm[k * nb + m];
                    for r in 0..nb {
                        for m in 0..nc {
                            jm.add(o + qo + r, o + nc + m, dcp[r * nc + m] / eps_p);
                        }
                        for m in 0..nb {
                            let mut v = dq[r * nb + m];
                            for k in 0..nc {
                                v += dcp[r * nc + k] * g(k, m);
                            }
                            jm.add(o + qo + r, o + qo + m, v);
                        }
                    }
                    for k in 0..nc {
                        let kk = 3.0 / r_p * k_f[k];
                        let fb = (1.0 - eps_b) / eps_b * kk;
                        jm.add(o + k, o + k, -fb);
                        jm.add(o + k, o + nc + k, fb / eps_p);
                        jm.add(o + nc + k, o + k, kk);
                        jm.add(o + nc + k, o + nc + k, -kk / eps_p);
                        for m in 0..nb {
                            let gm = g(k, m);
                            if gm != 0.0 {
                                jm.add(o + k, o + qo + m, fb * gm);
                                jm.add(o + nc + k, o + qo + m, -kk * gm);
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn simulate(col: &Column, inlet: &Inlet, init: &Init, out_t: &[f64], frame_t: &[f64], opts: &BdfOpts) -> Result<Run, SolveError> {
    let prob = Problem { col, inlet };
    let y0 = col.initial_state(init);
    // merged output grid
    let mut all: Vec<f64> = out_t.iter().chain(frame_t.iter()).cloned().collect();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    all.dedup();
    let (nc, ncol, b) = (col.ncomp, col.ncol, col.block());
    let nt = out_t.len();
    let mut outlet = vec![0.0f32; nc * nt];
    let mut frames = vec![0.0f32; frame_t.len() * nc * ncol];
    let nb = col.n_bound();
    let qo = col.q_off();
    let mut qframes = vec![0.0f32; frame_t.len() * nb * ncol];
    let (mut io, mut iframe) = (0usize, 0usize);
    let stats = integrate(&prob, &y0, &inlet.sections, &all, opts, |k, y| {
        let t = all[k];
        while io < nt && out_t[io] == t {
            for c in 0..nc {
                outlet[c * nt + io] = y[(ncol - 1) * b + c] as f32;
            }
            io += 1;
        }
        while iframe < frame_t.len() && frame_t[iframe] == t {
            for c in 0..nc {
                for i in 0..ncol {
                    frames[(iframe * nc + c) * ncol + i] = y[i * b + c] as f32;
                }
            }
            for j in 0..nb {
                for i in 0..ncol {
                    qframes[(iframe * nb + j) * ncol + i] = y[i * b + qo + j] as f32;
                }
            }
            iframe += 1;
        }
    })?;
    Ok(Run { t: out_t.to_vec(), outlet, frames_t: frame_t.to_vec(), frames, qframes, stats })
}
