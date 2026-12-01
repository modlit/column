//! column: packed-bed chromatography (lumped rate models) solved with WENO3 finite
//! volumes and a variable-order BDF integrator. Written from the published equations.

pub mod band;
pub mod bdf;
pub mod binding;
pub mod capture;
pub mod cases;
pub mod column;
pub mod linsolve;
pub mod wasm_api;
pub mod weno;

pub use bdf::{integrate, BdfOpts, Rhs, SolveError, Stats};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod fixtures;
