# column

Packed-bed chromatography (lumped rate models) with WENO3 finite volumes and a variable-order BDF integrator, written from the published equations.

This is the engine behind [column](https://modlit.io/column/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/column](https://modlit.io/projects/column/): *Pump four times faster, catch a third less antibody per cycle*.

Checked against [CADET](https://github.com/cadet/CADET-Core).

## How it's checked

Checked against CADET: benchmark peaks within 0.25 s and 0.17% of the published references. The scripts in `reference/` reproduce the comparison; `page_check.py` tests the app's page on the site and needs the site's files, the rest run from this repository.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/column.wasm`, the file the page loads.

## Licence

MIT, see [LICENSE](LICENSE).
