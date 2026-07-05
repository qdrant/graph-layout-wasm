//! Rough layout speed benchmark: `cargo run --release --example bench [n]`

use graph_layout_wasm::{KnnGraph, LayoutParams, TsneLayout, TsneParams, UmapLayout};

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);
    let k = 15;
    let n_clusters = 20;

    // Synthetic knn graph: neighbors within the same cluster, occasional
    // cross-cluster edge. Structure does not matter much for speed, the
    // dominant cost is the SGD loop over edges.
    let mut rows = Vec::with_capacity(n * k);
    let mut cols = Vec::with_capacity(n * k);
    let mut dists = Vec::with_capacity(n * k);
    let mut state = 0x12345678u64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for i in 0..n {
        let cluster = i % n_clusters;
        for _ in 0..k {
            let j = if rand() % 100 < 95 {
                // same cluster
                let offset = (rand() as usize) % (n / n_clusters);
                cluster + offset * n_clusters
            } else {
                (rand() as usize) % n
            };
            if j == i || j >= n {
                continue;
            }
            rows.push(i as u32);
            cols.push(j as u32);
            dists.push(0.1 + (rand() % 1000) as f32 / 1000.0);
        }
    }

    let graph = KnnGraph {
        n,
        rows,
        cols,
        dists,
    };

    let start = std::time::Instant::now();
    let mut layout = UmapLayout::new(&graph, LayoutParams::default()).unwrap();
    let init_time = start.elapsed();

    let start = std::time::Instant::now();
    while !layout.step(50) {}
    let opt_time = start.elapsed();

    println!(
        "UMAP n = {}, edges = {}: init {:?}, {} epochs {:?}",
        n,
        graph.dists.len(),
        init_time,
        layout.n_epochs(),
        opt_time
    );

    let start = std::time::Instant::now();
    let mut tsne = TsneLayout::new(&graph, TsneParams::default()).unwrap();
    let init_time = start.elapsed();

    let start = std::time::Instant::now();
    while !tsne.step(50) {}
    let opt_time = start.elapsed();

    println!(
        "TSNE n = {}, edges = {}: init {:?}, {} iterations {:?}",
        n,
        graph.dists.len(),
        init_time,
        tsne.n_epochs(),
        opt_time
    );
}
