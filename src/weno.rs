//! WENO face reconstruction with Jiang and Shu (1996) weights, flow in +z.
//!
//! Interior faces use WENO5; near the ends the order is reduced so that the stencil
//! stays inside the column (WENO3 one cell in, first-order upwind at the first and
//! last faces). This is the same scheme as CADET's FV default (WENO_ORDER 3).

pub const WENO_EPS: f64 = 1e-10;

/// Order (1, 2 or 3 sub-stencils) used at the right face of cell j of n.
#[inline]
pub fn face_order(j: usize, n: usize) -> usize {
    (j + 1).min(n - j).min(3)
}

/// Coefficients on c_{j-2} .. c_{j+2} of the reconstructed value at the right face of
/// cell j, with the nonlinear weights evaluated at `c` (c[0] = c_{j-2}, ...) and then
/// held fixed. Entries outside the stencil of the given order are 0 and their `c`
/// values are ignored.
#[inline]
pub fn coeffs(order: usize, c: [f64; 5]) -> [f64; 5] {
    let e = WENO_EPS;
    match order {
        1 => [0.0, 0.0, 1.0, 0.0, 0.0],
        2 => {
            let (cm, c0, cp) = (c[1], c[2], c[3]);
            let b0 = (c0 - cm) * (c0 - cm);
            let b1 = (cp - c0) * (cp - c0);
            let a0 = (1.0 / 3.0) / ((e + b0) * (e + b0));
            let a1 = (2.0 / 3.0) / ((e + b1) * (e + b1));
            let s = a0 + a1;
            let (w0, w1) = (a0 / s, a1 / s);
            // stencil {j-1, j}: -1/2, 3/2 ; stencil {j, j+1}: 1/2, 1/2
            [0.0, -0.5 * w0, 1.5 * w0 + 0.5 * w1, 0.5 * w1, 0.0]
        }
        _ => {
            let [m2, m1, c0, p1, p2] = c;
            let sq = |x: f64| x * x;
            let b0 = 13.0 / 12.0 * sq(m2 - 2.0 * m1 + c0) + 0.25 * sq(m2 - 4.0 * m1 + 3.0 * c0);
            let b1 = 13.0 / 12.0 * sq(m1 - 2.0 * c0 + p1) + 0.25 * sq(m1 - p1);
            let b2 = 13.0 / 12.0 * sq(c0 - 2.0 * p1 + p2) + 0.25 * sq(3.0 * c0 - 4.0 * p1 + p2);
            let a0 = 0.1 / sq(e + b0);
            let a1 = 0.6 / sq(e + b1);
            let a2 = 0.3 / sq(e + b2);
            let s = a0 + a1 + a2;
            let (w0, w1, w2) = (a0 / s, a1 / s, a2 / s);
            // q0 = 1/3 m2 - 7/6 m1 + 11/6 c0 ; q1 = -1/6 m1 + 5/6 c0 + 1/3 p1 ;
            // q2 = 1/3 c0 + 5/6 p1 - 1/6 p2
            [
                w0 / 3.0,
                -7.0 / 6.0 * w0 - w1 / 6.0,
                11.0 / 6.0 * w0 + 5.0 / 6.0 * w1 + w2 / 3.0,
                w1 / 3.0 + 5.0 / 6.0 * w2,
                -w2 / 6.0,
            ]
        }
    }
}
