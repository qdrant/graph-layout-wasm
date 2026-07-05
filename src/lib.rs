//! UMAP-style graph layout from a sparse knn graph, for WebAssembly.
//!
//! Designed to consume the output of the Qdrant Distance Matrix API
//! (`points/search/matrix/offsets`) directly: CSR-style `offsets_row`,
//! `offsets_col` and per-edge distances, without ever touching raw vectors.

mod rng;
pub mod tsne;
pub mod umap;

pub use tsne::{TsneLayout, TsneParams};
pub use umap::{find_ab_params, KnnGraph, LayoutParams, UmapLayout};

#[cfg(target_arch = "wasm32")]
mod wasm {
    use crate::tsne::{TsneLayout, TsneParams};
    use crate::umap::{KnnGraph, LayoutParams, UmapLayout};
    use wasm_bindgen::prelude::*;

    /// Layout parameters. Construct with `new WasmLayoutParams()` and
    /// override fields as needed.
    #[wasm_bindgen(js_name = LayoutParams)]
    #[derive(Clone)]
    pub struct WasmLayoutParams {
        pub min_dist: f32,
        pub spread: f32,
        pub n_epochs: u32,
        pub negative_sample_rate: u32,
        pub repulsion_strength: f32,
        pub initial_alpha: f32,
        pub seed: u32,
    }

    #[wasm_bindgen(js_class = LayoutParams)]
    impl WasmLayoutParams {
        #[wasm_bindgen(constructor)]
        pub fn new() -> WasmLayoutParams {
            let d = LayoutParams::default();
            WasmLayoutParams {
                min_dist: d.min_dist,
                spread: d.spread,
                n_epochs: d.n_epochs,
                negative_sample_rate: d.negative_sample_rate,
                repulsion_strength: d.repulsion_strength,
                initial_alpha: d.initial_alpha,
                seed: d.seed as u32,
            }
        }
    }

    impl Default for WasmLayoutParams {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Iterative UMAP layout over a sparse knn graph.
    #[wasm_bindgen(js_name = UmapLayout)]
    pub struct WasmUmapLayout {
        inner: UmapLayout,
    }

    #[wasm_bindgen(js_class = UmapLayout)]
    impl WasmUmapLayout {
        /// `n` — number of points; `rows`/`cols` — edge endpoints as indices
        /// into the point list; `dists` — edge distances (non-negative,
        /// lower = closer).
        #[wasm_bindgen(constructor)]
        pub fn new(
            n: u32,
            rows: &[u32],
            cols: &[u32],
            dists: &[f32],
            params: Option<WasmLayoutParams>,
        ) -> Result<WasmUmapLayout, JsError> {
            let p = params.unwrap_or_default();
            let graph = KnnGraph {
                n: n as usize,
                rows: rows.to_vec(),
                cols: cols.to_vec(),
                dists: dists.to_vec(),
            };
            let layout_params = LayoutParams {
                min_dist: p.min_dist,
                spread: p.spread,
                n_epochs: p.n_epochs,
                negative_sample_rate: p.negative_sample_rate,
                repulsion_strength: p.repulsion_strength,
                initial_alpha: p.initial_alpha,
                seed: p.seed as u64,
            };
            let inner = UmapLayout::new(&graph, layout_params).map_err(|e| JsError::new(&e))?;
            Ok(WasmUmapLayout { inner })
        }

        /// Advance by up to `epochs` epochs; returns true when finished.
        pub fn step(&mut self, epochs: u32) -> bool {
            self.inner.step(epochs)
        }

        /// Current 2D coordinates, row-major `[x0, y0, x1, y1, ...]`.
        pub fn embedding(&self) -> Vec<f32> {
            self.inner.embedding().to_vec()
        }

        pub fn current_epoch(&self) -> u32 {
            self.inner.current_epoch()
        }

        pub fn n_epochs(&self) -> u32 {
            self.inner.n_epochs()
        }

        pub fn is_done(&self) -> bool {
            self.inner.is_done()
        }
    }

    /// t-SNE parameters. Construct with `new TsneParams()` and override
    /// fields as needed.
    #[wasm_bindgen(js_name = TsneParams)]
    #[derive(Clone)]
    pub struct WasmTsneParams {
        pub perplexity: f32,
        pub n_epochs: u32,
        pub theta: f32,
        pub learning_rate: f32,
        pub early_exaggeration: f32,
        pub seed: u32,
    }

    #[wasm_bindgen(js_class = TsneParams)]
    impl WasmTsneParams {
        #[wasm_bindgen(constructor)]
        pub fn new() -> WasmTsneParams {
            let d = TsneParams::default();
            WasmTsneParams {
                perplexity: d.perplexity,
                n_epochs: d.n_epochs,
                theta: d.theta,
                learning_rate: d.learning_rate,
                early_exaggeration: d.early_exaggeration,
                seed: d.seed as u32,
            }
        }
    }

    impl Default for WasmTsneParams {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Iterative Barnes-Hut t-SNE layout over a sparse knn graph.
    #[wasm_bindgen(js_name = TsneLayout)]
    pub struct WasmTsneLayout {
        inner: TsneLayout,
    }

    #[wasm_bindgen(js_class = TsneLayout)]
    impl WasmTsneLayout {
        /// Same input contract as `UmapLayout`.
        #[wasm_bindgen(constructor)]
        pub fn new(
            n: u32,
            rows: &[u32],
            cols: &[u32],
            dists: &[f32],
            params: Option<WasmTsneParams>,
        ) -> Result<WasmTsneLayout, JsError> {
            let p = params.unwrap_or_default();
            let graph = KnnGraph {
                n: n as usize,
                rows: rows.to_vec(),
                cols: cols.to_vec(),
                dists: dists.to_vec(),
            };
            let tsne_params = TsneParams {
                perplexity: p.perplexity,
                n_epochs: p.n_epochs,
                theta: p.theta,
                learning_rate: p.learning_rate,
                early_exaggeration: p.early_exaggeration,
                seed: p.seed as u64,
            };
            let inner = TsneLayout::new(&graph, tsne_params).map_err(|e| JsError::new(&e))?;
            Ok(WasmTsneLayout { inner })
        }

        /// Advance by up to `epochs` iterations; returns true when finished.
        pub fn step(&mut self, epochs: u32) -> bool {
            self.inner.step(epochs)
        }

        /// Current 2D coordinates, row-major `[x0, y0, x1, y1, ...]`.
        pub fn embedding(&self) -> Vec<f32> {
            self.inner.embedding().to_vec()
        }

        pub fn current_epoch(&self) -> u32 {
            self.inner.current_epoch()
        }

        pub fn n_epochs(&self) -> u32 {
            self.inner.n_epochs()
        }

        pub fn is_done(&self) -> bool {
            self.inner.is_done()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::tsne::{TsneLayout, TsneParams};
    use super::umap::*;

    /// Build a directed knn graph from raw points with euclidean distance
    fn knn_graph_from_points(points: &[Vec<f32>], k: usize) -> KnnGraph {
        let n = points.len();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut dists = Vec::new();
        for i in 0..n {
            let mut neighbors: Vec<(usize, f32)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let d: f32 = points[i]
                        .iter()
                        .zip(&points[j])
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>()
                        .sqrt();
                    (j, d)
                })
                .collect();
            neighbors.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            for &(j, d) in neighbors.iter().take(k) {
                rows.push(i as u32);
                cols.push(j as u32);
                dists.push(d);
            }
        }
        KnnGraph {
            n,
            rows,
            cols,
            dists,
        }
    }

    fn two_cluster_points(n: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                let offset = if i < n / 2 { 0.0 } else { 8.0 };
                (0..6)
                    .map(|j| offset + ((i * 7 + j * 3) as f32 * 0.7).sin())
                    .collect()
            })
            .collect()
    }

    fn separation_ratio(embedding: &[f32], n: usize) -> f32 {
        let (mut intra, mut inter) = (0f64, 0f64);
        let (mut ni, mut nx) = (0usize, 0usize);
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = embedding[i * 2] - embedding[j * 2];
                let dy = embedding[i * 2 + 1] - embedding[j * 2 + 1];
                let d = ((dx * dx + dy * dy) as f64).sqrt();
                if (i < n / 2) == (j < n / 2) {
                    intra += d;
                    ni += 1;
                } else {
                    inter += d;
                    nx += 1;
                }
            }
        }
        ((inter / nx as f64) / (intra / ni as f64)) as f32
    }

    #[test]
    fn ab_params_match_umap_learn_reference() {
        // Reference values from umap-learn's find_ab_params (scipy curve_fit)
        let (a, b) = find_ab_params(1.0, 0.1);
        assert!((a - 1.57694).abs() < 0.01, "a = {}", a);
        assert!((b - 0.89506).abs() < 0.005, "b = {}", b);

        let (a, b) = find_ab_params(1.0, 0.5);
        assert!((a - 0.58303).abs() < 0.01, "a = {}", a);
        assert!((b - 1.33417).abs() < 0.005, "b = {}", b);

        let (a, b) = find_ab_params(2.0, 0.25);
        assert!((a - 0.41627).abs() < 0.01, "a = {}", a);
        assert!((b - 0.92186).abs() < 0.005, "b = {}", b);
    }

    #[test]
    fn two_clusters_separate() {
        let n = 100;
        let points = two_cluster_points(n);
        let graph = knn_graph_from_points(&points, 15);

        let mut layout = UmapLayout::new(&graph, LayoutParams::default()).unwrap();
        while !layout.step(50) {}

        let ratio = separation_ratio(layout.embedding(), n);
        assert!(ratio > 3.0, "clusters did not separate, ratio = {}", ratio);
    }

    #[test]
    fn deterministic_for_same_seed() {
        let points = two_cluster_points(40);
        let graph = knn_graph_from_points(&points, 10);

        let run = |seed: u64| {
            let params = LayoutParams {
                seed,
                n_epochs: 50,
                ..Default::default()
            };
            let mut layout = UmapLayout::new(&graph, params).unwrap();
            while !layout.step(10) {}
            layout.embedding().to_vec()
        };

        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }

    #[test]
    fn stepping_matches_single_run() {
        let points = two_cluster_points(30);
        let graph = knn_graph_from_points(&points, 8);
        let params = LayoutParams {
            n_epochs: 60,
            ..Default::default()
        };

        let mut a = UmapLayout::new(&graph, params.clone()).unwrap();
        while !a.step(7) {} // uneven chunks

        let mut b = UmapLayout::new(&graph, params).unwrap();
        b.step(60);

        assert_eq!(a.embedding(), b.embedding());
    }

    #[test]
    fn embedding_is_finite() {
        let points = two_cluster_points(50);
        let graph = knn_graph_from_points(&points, 5);
        let mut layout = UmapLayout::new(&graph, LayoutParams::default()).unwrap();
        while !layout.step(100) {}
        assert!(layout.embedding().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tsne_two_clusters_separate() {
        let n = 100;
        let points = two_cluster_points(n);
        // t-SNE convention: the knn graph should carry ~3x perplexity neighbors
        let graph = knn_graph_from_points(&points, 30);

        let params = TsneParams {
            perplexity: 10.0,
            ..Default::default()
        };
        let mut layout = TsneLayout::new(&graph, params).unwrap();
        while !layout.step(50) {}

        let ratio = separation_ratio(layout.embedding(), n);
        assert!(ratio > 3.0, "clusters did not separate, ratio = {}", ratio);
    }

    #[test]
    fn tsne_deterministic_and_chunk_invariant() {
        let points = two_cluster_points(40);
        let graph = knn_graph_from_points(&points, 10);
        let params = TsneParams {
            perplexity: 3.0,
            n_epochs: 120,
            ..Default::default()
        };

        let mut a = TsneLayout::new(&graph, params.clone()).unwrap();
        while !a.step(7) {} // uneven chunks

        let mut b = TsneLayout::new(&graph, params.clone()).unwrap();
        b.step(120);

        assert_eq!(a.embedding(), b.embedding());

        let mut c = TsneLayout::new(&graph, TsneParams { seed: 7, ..params }).unwrap();
        c.step(120);
        assert_ne!(b.embedding(), c.embedding());
    }

    #[test]
    fn tsne_embedding_is_finite() {
        let points = two_cluster_points(60);
        let graph = knn_graph_from_points(&points, 8);
        let mut layout = TsneLayout::new(&graph, TsneParams::default()).unwrap();
        while !layout.step(100) {}
        assert!(layout.embedding().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tsne_handles_duplicate_points() {
        // All points identical in one cluster: quadtree must not blow up
        let mut points = two_cluster_points(30);
        for i in 0..10 {
            points[i] = points[0].clone();
        }
        let graph = knn_graph_from_points(&points, 5);
        let mut layout = TsneLayout::new(&graph, TsneParams::default()).unwrap();
        while !layout.step(200) {}
        assert!(layout.embedding().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tsne_rejects_degenerate_input() {
        let graph = KnnGraph {
            n: 1,
            rows: vec![],
            cols: vec![],
            dists: vec![],
        };
        assert!(TsneLayout::new(&graph, TsneParams::default()).is_err());

        let graph = KnnGraph {
            n: 3,
            rows: vec![0],
            cols: vec![7],
            dists: vec![0.1],
        };
        assert!(TsneLayout::new(&graph, TsneParams::default()).is_err());
    }

    #[test]
    fn rejects_degenerate_input() {
        let graph = KnnGraph {
            n: 1,
            rows: vec![],
            cols: vec![],
            dists: vec![],
        };
        assert!(UmapLayout::new(&graph, LayoutParams::default()).is_err());

        let graph = KnnGraph {
            n: 3,
            rows: vec![0],
            cols: vec![5],
            dists: vec![0.1],
        };
        assert!(UmapLayout::new(&graph, LayoutParams::default()).is_err());
    }
}
