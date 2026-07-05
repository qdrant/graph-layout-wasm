#!/usr/bin/env bash
# Reproducible pkg/ build.
#
# Dependency panic locations embed absolute paths under CARGO_HOME into the
# wasm binary, which differ between machines (/home/<user>/.cargo vs CI's
# /home/runner/.cargo) and break the byte-identity check of the committed
# pkg/. Remapping CARGO_HOME to a fixed prefix makes builds byte-identical
# on any machine, together with the toolchain pin in rust-toolchain.toml.
# (`trim-paths` would replace this once stabilized in Cargo.)
set -euo pipefail
cd "$(dirname "$0")"

export RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo-home ${RUSTFLAGS:-}"

wasm-pack build --target web --release
rm -f pkg/.gitignore
