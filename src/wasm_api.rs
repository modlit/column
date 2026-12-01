//! WASM interface: one run at a time, results kept in static buffers that the worker
//! copies out through the pointer exports.

use crate::bdf::{BdfOpts, SolveError};
use crate::capture::{self, capture_stats};
use crate::cases::{self, peak, resolution};
use crate::column::{simulate, Column, Run};

pub const NCOL: usize = 64;
pub const N_OUT: usize = 1500;
pub const N_FRAMES: usize = 300;

struct Last {
    t: Vec<f64>,
    frames_t: Vec<f64>,
    run: Option<Run>,
    stats: Vec<f64>,
    ncomp: usize,
    n_bound: usize,
    err_t: f64,
}

static mut LAST: Last = Last { t: Vec::new(), frames_t: Vec::new(), run: None, stats: Vec::new(), ncomp: 0, n_bound: 0, err_t: f64::NAN };

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

/// Browser tolerances: rtol 1e-6, atol 1e-8 x the feed scale of each component.
pub fn browser_opts(col: &Column, scale: &[f64]) -> BdfOpts {
    BdfOpts { rtol: 1e-6, atol: col.atol(1e-8, scale), h0: 0.0, max_steps: 200_000 }
}

unsafe fn last() -> &'static mut Last {
    &mut *std::ptr::addr_of_mut!(LAST)
}

unsafe fn finish(col: &Column, res: Result<Run, SolveError>, t: Vec<f64>, ft: Vec<f64>, stats: impl FnOnce(&Run) -> Vec<f64>) -> i32 {
    let l = last();
    l.ncomp = col.ncomp;
    l.n_bound = col.n_bound();
    match res {
        Ok(run) => {
            l.stats = stats(&run);
            l.run = Some(run);
            l.t = t;
            l.frames_t = ft;
            l.err_t = f64::NAN;
            0
        }
        Err(e) => {
            l.run = None;
            l.stats.clear();
            l.err_t = e.t();
            e.code()
        }
    }
}

/// Capture at a residence time of rt_min minutes. Stats: [dbc10, ebc, t10, t_stoich,
/// unused, productivity].
#[no_mangle]
pub unsafe extern "C" fn run_capture(rt_min: f64) -> i32 {
    let (col, inlet, init, t_end) = capture::capture(rt_min, NCOL);
    let t = linspace(0.0, t_end, N_OUT);
    let ft = linspace(0.0, t_end, N_FRAMES);
    let res = simulate(&col, &inlet, &init, &t, &ft, &browser_opts(&col, &[capture::CFEED]));
    let tt = t.clone();
    finish(&col, res, t, ft, |run| {
        let c: Vec<f64> = run.outlet.iter().map(|v| *v as f64).collect();
        let s = capture_stats(rt_min, &tt, &c);
        vec![s.dbc10, s.ebc, s.t10, s.t_stoich, s.unused, s.productivity]
    })
}

/// Separate (Case B) at a gradient slope in mM/s. Stats: [tpeak 1..3, salt at each
/// peak, Rs(3,2), Rs(2,1), t_end].
#[no_mangle]
pub unsafe extern "C" fn run_separate(slope: f64) -> i32 {
    let (col, inlet, init, t_end) = cases::case_b(slope, NCOL);
    let t = linspace(0.0, t_end, N_OUT);
    let ft = linspace(0.0, t_end, N_FRAMES);
    let res = simulate(&col, &inlet, &init, &t, &ft, &browser_opts(&col, &[1.0; 4]));
    let tt = t.clone();
    finish(&col, res, t, ft, |run| {
        let c: Vec<Vec<f64>> = (0..4).map(|k| run.outlet[k * N_OUT..(k + 1) * N_OUT].iter().map(|v| *v as f64).collect()).collect();
        let tp: Vec<f64> = (1..4).map(|k| peak(&tt, &c[k]).1).collect();
        let salt_at = |x: f64| {
            let i = tt.partition_point(|v| *v < x).clamp(1, N_OUT - 1);
            let f = (x - tt[i - 1]) / (tt[i] - tt[i - 1]);
            c[0][i - 1] + f * (c[0][i] - c[0][i - 1])
        };
        vec![tp[0], tp[1], tp[2], salt_at(tp[0]), salt_at(tp[1]), salt_at(tp[2]), resolution(&tt, &c[3], &c[2]), resolution(&tt, &c[2], &c[1]), t_end]
    })
}

#[no_mangle]
pub unsafe extern "C" fn out_t_ptr() -> *const f64 {
    last().t.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn out_len() -> u32 {
    last().t.len() as u32
}
#[no_mangle]
pub unsafe extern "C" fn outlet_ptr() -> *const f32 {
    last().run.as_ref().map_or(std::ptr::null(), |r| r.outlet.as_ptr())
}
#[no_mangle]
pub unsafe extern "C" fn frames_ptr() -> *const f32 {
    last().run.as_ref().map_or(std::ptr::null(), |r| r.frames.as_ptr())
}
/// Bound q per frame, n_frames x n_bound x ncol (per solid volume).
#[no_mangle]
pub unsafe extern "C" fn qframes_ptr() -> *const f32 {
    last().run.as_ref().map_or(std::ptr::null(), |r| r.qframes.as_ptr())
}
#[no_mangle]
pub unsafe extern "C" fn frames_t_ptr() -> *const f64 {
    last().frames_t.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn n_frames() -> u32 {
    last().frames_t.len() as u32
}
#[no_mangle]
pub unsafe extern "C" fn ncol() -> u32 {
    NCOL as u32
}
#[no_mangle]
pub unsafe extern "C" fn ncomp() -> u32 {
    last().ncomp as u32
}
#[no_mangle]
pub unsafe extern "C" fn n_bound() -> u32 {
    last().n_bound as u32
}
#[no_mangle]
pub unsafe extern "C" fn stats_ptr() -> *const f64 {
    last().stats.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn stats_len() -> u32 {
    last().stats.len() as u32
}
#[no_mangle]
pub unsafe extern "C" fn error_t() -> f64 {
    last().err_t
}
/// Equilibrium bound q at the feed (per solid volume), for scaling the Capture strip.
#[no_mangle]
pub unsafe extern "C" fn capture_q_feed() -> f64 {
    capture::qmax_solid() * capture::KEQ * capture::CFEED / (1.0 + capture::KEQ * capture::CFEED)
}
