//! Banded matrix with LU factorisation (partial pivoting inside the band).
//!
//! Storage is row-major: row i keeps columns i-kl ..= i+ku+kl (the extra kl columns
//! hold the fill-in that row interchanges create), so the width is 2*kl+ku+1.

use crate::bdf::SolveError;

#[derive(Clone, Debug)]
pub struct Band {
    pub n: usize,
    pub kl: usize,
    pub ku: usize,
    pub a: Vec<f64>,
    piv: Vec<usize>,
}

impl Band {
    pub fn zeros(n: usize, kl: usize, ku: usize) -> Self {
        let w = 2 * kl + ku + 1;
        Band { n, kl, ku, a: vec![0.0; n * w], piv: vec![0; n] }
    }

    #[inline]
    fn w(&self) -> usize {
        2 * self.kl + self.ku + 1
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        debug_assert!(j + self.kl >= i && j <= i + self.ku + self.kl);
        i * self.w() + (j + self.kl - i)
    }

    /// Adds v to entry (i, j); entries outside the declared band are a caller bug.
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        debug_assert!(j + self.kl >= i && j <= i + self.ku, "({i},{j}) outside band");
        let k = self.idx(i, j);
        self.a[k] += v;
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        if j + self.kl < i || j > i + self.ku + self.kl {
            0.0
        } else {
            self.a[self.idx(i, j)]
        }
    }

    pub fn clear(&mut self) {
        self.a.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Sets self = I - c*J (same shape as J).
    pub fn set_iteration(&mut self, c: f64, j: &Band) {
        debug_assert!(self.n == j.n && self.kl == j.kl && self.ku == j.ku);
        for (d, s) in self.a.iter_mut().zip(&j.a) {
            *d = -c * s;
        }
        for i in 0..self.n {
            let k = self.idx(i, i);
            self.a[k] += 1.0;
        }
    }

    /// In-place LU with partial pivoting restricted to the band.
    pub fn factor(&mut self) -> Result<(), SolveError> {
        let n = self.n;
        let (kl, ku) = (self.kl, self.ku);
        let w = self.w();
        for k in 0..n {
            let last = (k + kl).min(n - 1);
            let mut p = k;
            let mut best = self.a[self.idx(k, k)].abs();
            for i in k + 1..=last {
                let v = self.a[self.idx(i, k)].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if !(best.is_finite()) || best == 0.0 {
                return Err(SolveError::Singular);
            }
            self.piv[k] = p;
            let jmax = (k + ku + kl).min(n - 1);
            if p != k {
                for j in k..=jmax {
                    let (a, b) = (self.idx(k, j), self.idx(p, j));
                    self.a.swap(a, b);
                }
            }
            let kk = self.idx(k, k);
            let inv = 1.0 / self.a[kk];
            let rowk = k * w + kl - k; // a[rowk + j] == (k, j)
            for i in k + 1..=last {
                let ik = self.idx(i, k);
                let l = self.a[ik] * inv;
                self.a[ik] = l;
                if l != 0.0 {
                    let rowi = i * w + kl - i;
                    for j in k + 1..=jmax {
                        self.a[rowi + j] -= l * self.a[rowk + j];
                    }
                }
            }
        }
        Ok(())
    }

    /// Solves A x = b in place after `factor`.
    pub fn solve(&self, b: &mut [f64]) {
        let n = self.n;
        let (kl, ku) = (self.kl, self.ku);
        let w = self.w();
        for k in 0..n {
            let p = self.piv[k];
            if p != k {
                b.swap(k, p);
            }
            let bk = b[k];
            if bk != 0.0 {
                for i in k + 1..=(k + kl).min(n - 1) {
                    b[i] -= self.a[i * w + kl + k - i] * bk;
                }
            }
        }
        for i in (0..n).rev() {
            let row = i * w + kl - i;
            let mut s = b[i];
            for j in i + 1..=(i + ku + kl).min(n - 1) {
                s -= self.a[row + j] * b[j];
            }
            b[i] = s / self.a[row + i];
        }
    }
}
