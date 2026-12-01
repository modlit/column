//! The Newton iteration matrix M = I - c*J and its factorisation.
//!
//! Plain: banded LU of M. Condensed: when the state is laid out in cell blocks of size
//! `block` whose first `main` entries are the only ones coupled to other cells (the
//! bulk liquid) and the rest are coupled only within their own cell (particle and
//! bound states), each cell's local unknowns are eliminated with a small dense LU and
//! only the banded Schur complement over the bulk unknowns is factorised.

use crate::band::Band;
use crate::bdf::SolveError;

pub enum IterMatrix {
    Plain(Band),
    Condensed(Condensed),
}

pub struct Condensed {
    ncell: usize,
    block: usize,
    main: usize,
    /// per cell: dense LU of the local block (l x l), row-major, with pivots
    all: Vec<f64>,
    piv: Vec<usize>,
    /// per cell: A_lm (l x m) and A_ml (m x l)
    alm: Vec<f64>,
    aml: Vec<f64>,
    red: Band,
    tmp: Vec<f64>,
}

impl IterMatrix {
    /// `split` = Some((block, main)) selects the condensed form.
    pub fn new(n: usize, kl: usize, ku: usize, split: Option<(usize, usize)>) -> Self {
        match split {
            Some((block, main)) if main < block => {
                let ncell = n / block;
                let l = block - main;
                // cell i's bulk rows reach cells i-3 ..= i+2 (from the full band)
                let reach_l = kl / block;
                let reach_u = ku / block;
                let rkl = reach_l * main + main - 1;
                let rku = reach_u * main + main - 1;
                IterMatrix::Condensed(Condensed {
                    ncell,
                    block,
                    main,
                    all: vec![0.0; ncell * l * l],
                    piv: vec![0; ncell * l],
                    alm: vec![0.0; ncell * l * main],
                    aml: vec![0.0; ncell * main * l],
                    red: Band::zeros(ncell * main, rkl, rku),
                    tmp: vec![0.0; l],
                })
            }
            _ => IterMatrix::Plain(Band::zeros(n, kl, ku)),
        }
    }

    pub fn factor(&mut self, c: f64, j: &Band) -> Result<(), SolveError> {
        match self {
            IterMatrix::Plain(b) => {
                b.set_iteration(c, j);
                b.factor()
            }
            IterMatrix::Condensed(m) => m.factor(c, j),
        }
    }

    pub fn solve(&mut self, x: &mut [f64]) {
        match self {
            IterMatrix::Plain(b) => b.solve(x),
            IterMatrix::Condensed(m) => m.solve(x),
        }
    }
}

fn dense_lu(a: &mut [f64], piv: &mut [usize], n: usize) -> Result<(), SolveError> {
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].abs();
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if !best.is_finite() || best == 0.0 {
            return Err(SolveError::Singular);
        }
        piv[k] = p;
        if p != k {
            for jj in 0..n {
                a.swap(k * n + jj, p * n + jj);
            }
        }
        let inv = 1.0 / a[k * n + k];
        for i in k + 1..n {
            let l = a[i * n + k] * inv;
            a[i * n + k] = l;
            if l != 0.0 {
                for jj in k + 1..n {
                    a[i * n + jj] -= l * a[k * n + jj];
                }
            }
        }
    }
    Ok(())
}

fn dense_solve(a: &[f64], piv: &[usize], n: usize, b: &mut [f64]) {
    for k in 0..n {
        b.swap(k, piv[k]);
    }
    for i in 0..n {
        let mut s = b[i];
        for jj in 0..i {
            s -= a[i * n + jj] * b[jj];
        }
        b[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for jj in i + 1..n {
            s -= a[i * n + jj] * b[jj];
        }
        b[i] = s / a[i * n + i];
    }
}

impl Condensed {
    fn factor(&mut self, c: f64, j: &Band) -> Result<(), SolveError> {
        let (bs, m) = (self.block, self.main);
        let l = bs - m;
        let ident = |r: usize, s: usize| if r == s { 1.0 } else { 0.0 };
        self.red.clear();
        let (rkl, rku) = (self.red.kl, self.red.ku);
        let nred = self.ncell * m;
        for cell in 0..self.ncell {
            let o = cell * bs;
            let all = &mut self.all[cell * l * l..(cell + 1) * l * l];
            let alm = &mut self.alm[cell * l * m..(cell + 1) * l * m];
            let aml = &mut self.aml[cell * m * l..(cell + 1) * m * l];
            for r in 0..l {
                for s in 0..l {
                    all[r * l + s] = ident(r, s) - c * j.get(o + m + r, o + m + s);
                }
                for s in 0..m {
                    alm[r * m + s] = -c * j.get(o + m + r, o + s);
                }
            }
            for r in 0..m {
                for s in 0..l {
                    aml[r * l + s] = -c * j.get(o + r, o + m + s);
                }
            }
            // bulk-bulk entries of M
            for r in 0..m {
                let row = cell * m + r;
                let lo = row.saturating_sub(rkl);
                let hi = (row + rku).min(nred - 1);
                for col in lo..=hi {
                    let (cc, s) = (col / m, col % m);
                    let v = ident(row, col) - c * j.get(o + r, cc * bs + s);
                    if v != 0.0 {
                        self.red.add(row, col, v);
                    }
                }
            }
            let piv = &mut self.piv[cell * l..(cell + 1) * l];
            dense_lu(all, piv, l)?;
            // Schur: subtract A_ml * A_ll^-1 * A_lm from the diagonal block
            let tmp = &mut self.tmp;
            for s in 0..m {
                for r in 0..l {
                    tmp[r] = alm[r * m + s];
                }
                dense_solve(all, piv, l, tmp);
                for r in 0..m {
                    let mut v = 0.0;
                    for k in 0..l {
                        v += aml[r * l + k] * tmp[k];
                    }
                    if v != 0.0 {
                        self.red.add(cell * m + r, cell * m + s, -v);
                    }
                }
            }
        }
        self.red.factor()
    }

    fn solve(&mut self, x: &mut [f64]) {
        let (bs, m) = (self.block, self.main);
        let l = bs - m;
        let mut xr = vec![0.0; self.ncell * m];
        for cell in 0..self.ncell {
            let o = cell * bs;
            let all = &self.all[cell * l * l..(cell + 1) * l * l];
            let piv = &self.piv[cell * l..(cell + 1) * l];
            let aml = &self.aml[cell * m * l..(cell + 1) * m * l];
            let tmp = &mut self.tmp;
            tmp.copy_from_slice(&x[o + m..o + bs]);
            dense_solve(all, piv, l, tmp);
            for r in 0..m {
                let mut v = x[o + r];
                for k in 0..l {
                    v -= aml[r * l + k] * tmp[k];
                }
                xr[cell * m + r] = v;
            }
        }
        self.red.solve(&mut xr);
        for cell in 0..self.ncell {
            let o = cell * bs;
            let all = &self.all[cell * l * l..(cell + 1) * l * l];
            let piv = &self.piv[cell * l..(cell + 1) * l];
            let alm = &self.alm[cell * l * m..(cell + 1) * l * m];
            let tmp = &mut self.tmp;
            for r in 0..l {
                let mut v = x[o + m + r];
                for s in 0..m {
                    v -= alm[r * m + s] * xr[cell * m + s];
                }
                tmp[r] = v;
            }
            dense_solve(all, piv, l, tmp);
            x[o..o + m].copy_from_slice(&xr[cell * m..(cell + 1) * m]);
            x[o + m..o + bs].copy_from_slice(tmp);
        }
    }
}
