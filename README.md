# graph-layout-wasm

UMAP and Barnes-Hut t-SNE 2D layouts from a sparse knn graph, compiled to
WebAssembly.

This implements the *optimization phase* of both algorithms:

- **UMAP** — fuzzy simplicial set construction from knn distances + SGD
  layout with negative sampling, following
  [umap-learn](https://github.com/lmcinnes/umap).
- **t-SNE** — perplexity-calibrated sparse affinities from knn distances +
  Barnes-Hut (quadtree) gradient descent with early exaggeration, following
  van der Maaten's bhtsne. The knn graph should carry ~3× perplexity
  neighbors per point.

Neither implements nearest-neighbor search — the knn graph is expected to be
precomputed elsewhere, e.g. by the
[Qdrant Distance Matrix API](https://qdrant.tech/documentation/concepts/explore/#distance-matrix),
whose `matrix/offsets` response maps directly onto the input of this crate.

Raw vectors never enter the picture: the input is `n` points and a list of
directed knn edges `(row, col, distance)`.

## Usage (JS)

```js
import init, { UmapLayout, LayoutParams } from '@qdrant/graph-layout-wasm';

await init(); // or init(wasmUrl) with a bundler

// From a Qdrant matrix/offsets response:
const { offsets_row, offsets_col, scores, ids } = matrixResponse;
// ...convert scores to distances according to the collection metric...

const layout = new UmapLayout(
  ids.length,
  new Uint32Array(offsets_row),
  new Uint32Array(offsets_col),
  new Float32Array(distances),
  undefined // default params
);

// Iterate in chunks, rendering intermediate states for animation:
while (!layout.step(10)) {
  render(layout.embedding()); // Float32Array [x0, y0, x1, y1, ...]
}
render(layout.embedding());
```

Parameters (all optional, `new LayoutParams()` then override fields):
`min_dist`, `spread`, `n_epochs` (0 = auto: 500 small / 200 above 10k points),
`negative_sample_rate`, `repulsion_strength`, `initial_alpha`, `seed`.
The layout is deterministic for a given seed.

t-SNE has the same shape with `TsneLayout` / `TsneParams` (`perplexity`,
`n_epochs` (0 = auto), `theta`, `learning_rate` (0 = auto),
`early_exaggeration`, `seed`).

## Usage (Rust)

```rust
use graph_layout_wasm::{KnnGraph, LayoutParams, UmapLayout};

let graph = KnnGraph { n, rows, cols, dists };
let mut layout = UmapLayout::new(&graph, LayoutParams::default())?;
while !layout.step(50) {}
let coords: &[f32] = layout.embedding();
```

## Performance

Single-threaded (no SharedArrayBuffer requirement, works without
cross-origin isolation headers). Native reference numbers:

| points | edges | init | layout |
|--------|-------|------|--------|
| 20 000 | 300k  | 73 ms | 4.0 s (200 epochs) |
| 100 000 | 1.5M | 440 ms | 21 s (200 epochs) |

Run `cargo run --release --example bench [n]` to reproduce.

## Development

```bash
cargo test   # native tests
./build.sh   # build pkg/ (reproducible wasm-pack build)
```

The built `pkg/` is committed so the package can be consumed as a git
dependency without a Rust toolchain. Always rebuild it with `./build.sh`:
together with the toolchain pin in `rust-toolchain.toml` it produces
byte-identical wasm on any machine (it remaps `CARGO_HOME` paths that
would otherwise be embedded into panic locations), and CI verifies the
committed `pkg/` matches.

## License

Apache-2.0
