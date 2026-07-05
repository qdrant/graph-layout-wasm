//! Barnes-Hut t-SNE over a precomputed sparse knn graph.
//!
//! Input affinities are calibrated from knn distances only (per-row
//! perplexity binary search, as in the reference implementation), and the
//! O(N log N) Barnes-Hut approximation of the repulsive forces operates on
//! the 2D embedding via a quadtree — raw vectors are never needed.
//!
//! Follows van der Maaten's bhtsne / openTSNE conventions: early
//! exaggeration, momentum switch, per-coordinate gains.

use crate::rng::Rng;
use crate::umap::KnnGraph;

const PERPLEXITY_TOLERANCE: f32 = 1e-5;
const MIN_GAIN: f32 = 0.01;

#[derive(Clone, Debug)]
pub struct TsneParams {
    /// Effective number of neighbors of the Gaussian kernel. The knn graph
    /// should contain ~3x this many neighbors per point; if it has fewer,
    /// the effective perplexity is clamped per row.
    pub perplexity: f32,
    /// 0 = auto: 500 iterations for small graphs, 300 above 10k points
    pub n_epochs: u32,
    /// Barnes-Hut accuracy trade-off, 0 = exact
    pub theta: f32,
    /// 0 = auto: max(200, n / 12)
    pub learning_rate: f32,
    pub early_exaggeration: f32,
    pub seed: u64,
}

impl Default for TsneParams {
    fn default() -> Self {
        TsneParams {
            perplexity: 30.0,
            n_epochs: 0,
            theta: 0.5,
            learning_rate: 0.0,
            early_exaggeration: 12.0,
            seed: 42,
        }
    }
}

/// Sparse symmetric affinities in COO form (each undirected pair stored once)
struct Affinities {
    heads: Vec<u32>,
    tails: Vec<u32>,
    values: Vec<f32>,
}

/// Per-row perplexity calibration over squared knn distances:
/// find beta s.t. the entropy of p_j|i = exp(-beta * d_ij^2) matches
/// log(perplexity), then symmetrize: P_ij = (p_j|i + p_i|j) / (2n).
fn calibrate_affinities(graph: &KnnGraph, perplexity: f32) -> Affinities {
    let n = graph.n;

    // Group directed edges per source node
    let mut neighbors: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for e in 0..graph.rows.len() {
        let (i, j) = (graph.rows[e] as usize, graph.cols[e]);
        if i as u32 != j {
            let d = graph.dists[e].max(0.0);
            neighbors[i].push((j, d * d));
        }
    }

    let mut directed: std::collections::HashMap<(u32, u32), f32> =
        std::collections::HashMap::with_capacity(graph.rows.len());

    for (i, row) in neighbors.iter().enumerate() {
        let k = row.len();
        if k == 0 {
            continue;
        }
        // Entropy target; unreachable targets are clamped to what k
        // neighbors can express
        let target = (perplexity.min(k as f32).max(1.0)).ln();

        let (mut beta, mut lo, mut hi) = (1f32, 0f32, f32::INFINITY);
        let mut probs = vec![0f32; k];
        for _ in 0..64 {
            let mut sum = 0f32;
            let mut dp_sum = 0f32;
            for (idx, &(_, d2)) in row.iter().enumerate() {
                let p = (-beta * d2).exp();
                probs[idx] = p;
                sum += p;
                dp_sum += d2 * p;
            }
            if sum <= 0.0 {
                // beta too large, step back
                hi = beta;
                beta = (lo + hi) / 2.0;
                continue;
            }
            let entropy = sum.ln() + beta * dp_sum / sum;
            let diff = entropy - target;
            if diff.abs() < PERPLEXITY_TOLERANCE {
                break;
            }
            if diff > 0.0 {
                lo = beta;
                beta = if hi == f32::INFINITY {
                    beta * 2.0
                } else {
                    (lo + hi) / 2.0
                };
            } else {
                hi = beta;
                beta = (lo + hi) / 2.0;
            }
        }

        let sum: f32 = probs.iter().sum();
        if sum <= 0.0 {
            continue;
        }
        for (idx, &(j, _)) in row.iter().enumerate() {
            let p = probs[idx] / sum;
            // knn responses may contain duplicate edges, keep the strongest
            let entry = directed.entry((i as u32, j)).or_insert(0.0);
            if p > *entry {
                *entry = p;
            }
        }
    }

    // Symmetrize: P_ij = (p_j|i + p_i|j) / (2n), one entry per pair
    let mut symmetric: std::collections::HashMap<(u32, u32), f32> =
        std::collections::HashMap::with_capacity(directed.len());
    for (&(i, j), &p) in directed.iter() {
        let key = if i < j { (i, j) } else { (j, i) };
        *symmetric.entry(key).or_insert(0.0) += p / (2.0 * n as f32);
    }

    let mut heads = Vec::with_capacity(symmetric.len());
    let mut tails = Vec::with_capacity(symmetric.len());
    let mut values = Vec::with_capacity(symmetric.len());
    let mut entries: Vec<_> = symmetric.into_iter().collect();
    // Deterministic order regardless of hash map iteration
    entries.sort_by_key(|&(key, _)| key);
    for ((i, j), p) in entries {
        heads.push(i);
        tails.push(j);
        values.push(p);
    }
    Affinities {
        heads,
        tails,
        values,
    }
}

/// Flat-array quadtree for Barnes-Hut force approximation
struct QuadTree {
    // Cell geometry
    center_x: Vec<f32>,
    center_y: Vec<f32>,
    half: Vec<f32>,
    // Aggregates
    mass_x: Vec<f32>,
    mass_y: Vec<f32>,
    count: Vec<u32>,
    // Child cell indices, -1 = absent; leaf point, -1 = none
    children: Vec<[i32; 4]>,
    point: Vec<i32>,
}

impl QuadTree {
    fn build(positions: &[f32], n: usize) -> QuadTree {
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in 0..n {
            min_x = min_x.min(positions[i * 2]);
            max_x = max_x.max(positions[i * 2]);
            min_y = min_y.min(positions[i * 2 + 1]);
            max_y = max_y.max(positions[i * 2 + 1]);
        }
        let half = ((max_x - min_x).max(max_y - min_y) / 2.0).max(1e-6) * 1.001;

        let mut tree = QuadTree {
            center_x: Vec::with_capacity(n * 2),
            center_y: Vec::with_capacity(n * 2),
            half: Vec::with_capacity(n * 2),
            mass_x: Vec::with_capacity(n * 2),
            mass_y: Vec::with_capacity(n * 2),
            count: Vec::with_capacity(n * 2),
            children: Vec::with_capacity(n * 2),
            point: Vec::with_capacity(n * 2),
        };
        tree.new_cell((min_x + max_x) / 2.0, (min_y + max_y) / 2.0, half);
        for i in 0..n {
            tree.insert(0, positions[i * 2], positions[i * 2 + 1], i as u32);
        }
        tree
    }

    fn new_cell(&mut self, cx: f32, cy: f32, half: f32) -> usize {
        self.center_x.push(cx);
        self.center_y.push(cy);
        self.half.push(half);
        self.mass_x.push(0.0);
        self.mass_y.push(0.0);
        self.count.push(0);
        self.children.push([-1; 4]);
        self.point.push(-1);
        self.center_x.len() - 1
    }

    fn insert(&mut self, mut cell: usize, x: f32, y: f32, index: u32) {
        loop {
            // Update aggregates on the way down
            self.mass_x[cell] += x;
            self.mass_y[cell] += y;
            self.count[cell] += 1;

            if self.count[cell] == 1 {
                // First point in this cell
                self.point[cell] = index as i32;
                return;
            }

            // Cells too small to subdivide keep points aggregated
            // (duplicate / near-duplicate coordinates)
            if self.half[cell] < 1e-9 {
                return;
            }

            // Push down the resident point, if any
            if self.point[cell] >= 0 {
                let resident = self.point[cell] as u32;
                let rx = self.mass_x[cell] - x; // mass currently holds resident + new
                let ry = self.mass_y[cell] - y;
                // count was 1 before this insert, so the resident coordinates
                // are recoverable exactly
                self.point[cell] = -1;
                let child = self.child_for(cell, rx, ry);
                self.mass_x[child] += rx;
                self.mass_y[child] += ry;
                self.count[child] += 1;
                self.point[child] = resident as i32;
            }

            let child = self.child_for(cell, x, y);
            if self.count[child] == 0 {
                self.point[child] = index as i32;
                self.mass_x[child] += x;
                self.mass_y[child] += y;
                self.count[child] += 1;
                return;
            }
            if self.point[child] >= 0 {
                // Descend into an occupied leaf: continue the loop from there,
                // aggregates for `child` are updated at the top of the loop
                cell = child;
                continue;
            }
            cell = child;
        }
    }

    fn child_for(&mut self, cell: usize, x: f32, y: f32) -> usize {
        let east = x >= self.center_x[cell];
        let north = y >= self.center_y[cell];
        let quadrant = (east as usize) | ((north as usize) << 1);
        if self.children[cell][quadrant] < 0 {
            let quarter = self.half[cell] / 2.0;
            let cx = self.center_x[cell] + if east { quarter } else { -quarter };
            let cy = self.center_y[cell] + if north { quarter } else { -quarter };
            let child = self.new_cell(cx, cy, quarter);
            self.children[cell][quadrant] = child as i32;
        }
        self.children[cell][quadrant] as usize
    }

    /// Accumulate the (unnormalized) repulsive force on point `i` and the
    /// partition function contribution. Returns (fx, fy, z).
    fn repulsive_force(
        &self,
        x: f32,
        y: f32,
        self_index: u32,
        theta2: f32,
        stack: &mut Vec<usize>,
    ) -> (f32, f32, f32) {
        let (mut fx, mut fy, mut z) = (0f32, 0f32, 0f32);
        stack.clear();
        stack.push(0);
        while let Some(cell) = stack.pop() {
            let count = self.count[cell];
            if count == 0 {
                continue;
            }
            let cm_x = self.mass_x[cell] / count as f32;
            let cm_y = self.mass_y[cell] / count as f32;
            let dx = x - cm_x;
            let dy = y - cm_y;
            let d2 = dx * dx + dy * dy;
            let size = self.half[cell] * 2.0;
            let is_single = self.point[cell] >= 0 && self.children[cell] == [-1; 4];

            if is_single || size * size < theta2 * d2 {
                // Treat the cell as a single body
                let mut effective = count as f32;
                if is_single && self.point[cell] == self_index as i32 {
                    continue; // the point itself
                }
                if !is_single {
                    // The cell may contain the point itself; the reference
                    // implementation ignores this, and so do we (the error is
                    // bounded by theta)
                    effective = count as f32;
                }
                let q = 1.0 / (1.0 + d2);
                z += effective * q;
                let f = effective * q * q;
                fx += f * dx;
                fy += f * dy;
            } else {
                for &child in &self.children[cell] {
                    if child >= 0 {
                        stack.push(child as usize);
                    }
                }
                // Aggregated leaf with multiple identical points and no children
                if self.point[cell] >= 0 && self.children[cell] == [-1; 4] {
                    // unreachable: covered by is_single
                }
            }
        }
        (fx, fy, z)
    }
}

pub struct TsneLayout {
    n: usize,
    n_epochs: u32,
    exaggeration_epochs: u32,
    theta: f32,
    learning_rate: f32,
    early_exaggeration: f32,
    affinities: Affinities,
    embedding: Vec<f32>, // n * 2, row-major
    velocity: Vec<f32>,
    gains: Vec<f32>,
    epoch: u32,
}

impl TsneLayout {
    pub fn new(graph: &KnnGraph, params: TsneParams) -> Result<Self, String> {
        let n = graph.n;
        if n < 2 {
            return Err("graph must contain at least 2 points".to_string());
        }
        if graph.rows.len() != graph.cols.len() || graph.rows.len() != graph.dists.len() {
            return Err("rows, cols and dists must have the same length".to_string());
        }
        for e in 0..graph.rows.len() {
            if graph.rows[e] as usize >= n || graph.cols[e] as usize >= n {
                return Err(format!(
                    "edge ({}, {}) out of bounds for {} points",
                    graph.rows[e], graph.cols[e], n
                ));
            }
        }

        let affinities = calibrate_affinities(graph, params.perplexity.max(1.0));
        if affinities.values.is_empty() {
            return Err("knn graph has no usable edges".to_string());
        }

        let n_epochs = if params.n_epochs > 0 {
            params.n_epochs
        } else if n <= 10_000 {
            500
        } else {
            300
        };
        let learning_rate = if params.learning_rate > 0.0 {
            params.learning_rate
        } else {
            (n as f32 / 12.0).max(200.0)
        };

        let mut rng = Rng::new(params.seed);
        let mut embedding = vec![0f32; n * 2];
        for value in embedding.iter_mut() {
            *value = rng.gauss() * 1e-4;
        }

        Ok(TsneLayout {
            n,
            n_epochs,
            exaggeration_epochs: (n_epochs / 2).min(250),
            theta: params.theta.max(0.0),
            learning_rate,
            early_exaggeration: params.early_exaggeration.max(1.0),
            affinities,
            embedding,
            velocity: vec![0f32; n * 2],
            gains: vec![1f32; n * 2],
            epoch: 0,
        })
    }

    pub fn n_epochs(&self) -> u32 {
        self.n_epochs
    }

    pub fn current_epoch(&self) -> u32 {
        self.epoch
    }

    pub fn is_done(&self) -> bool {
        self.epoch >= self.n_epochs
    }

    pub fn embedding(&self) -> &[f32] {
        &self.embedding
    }

    /// Advance the optimization by up to `epochs` iterations.
    /// Returns true when the layout is finished.
    pub fn step(&mut self, epochs: u32) -> bool {
        let end = (self.epoch + epochs).min(self.n_epochs);
        let n = self.n;
        let theta2 = self.theta * self.theta;
        let mut gradient = vec![0f32; n * 2];
        let mut stack: Vec<usize> = Vec::with_capacity(64);

        while self.epoch < end {
            let exaggeration = if self.epoch < self.exaggeration_epochs {
                self.early_exaggeration
            } else {
                1.0
            };
            let momentum = if self.epoch < self.exaggeration_epochs {
                0.5
            } else {
                0.8
            };

            // Attractive forces over the sparse affinities
            gradient.iter_mut().for_each(|g| *g = 0.0);
            let aff = &self.affinities;
            for e in 0..aff.values.len() {
                let i = aff.heads[e] as usize;
                let j = aff.tails[e] as usize;
                let dx = self.embedding[i * 2] - self.embedding[j * 2];
                let dy = self.embedding[i * 2 + 1] - self.embedding[j * 2 + 1];
                let q = 1.0 / (1.0 + dx * dx + dy * dy);
                let f = exaggeration * aff.values[e] * q;
                gradient[i * 2] += f * dx;
                gradient[i * 2 + 1] += f * dy;
                gradient[j * 2] -= f * dx;
                gradient[j * 2 + 1] -= f * dy;
            }

            // Repulsive forces via Barnes-Hut, normalized by the partition sum
            let tree = QuadTree::build(&self.embedding, n);
            let mut rep = vec![0f32; n * 2];
            let mut z_total = 0f64;
            for i in 0..n {
                let (fx, fy, z) = tree.repulsive_force(
                    self.embedding[i * 2],
                    self.embedding[i * 2 + 1],
                    i as u32,
                    theta2,
                    &mut stack,
                );
                rep[i * 2] = fx;
                rep[i * 2 + 1] = fy;
                z_total += z as f64;
            }
            let z_total = (z_total as f32).max(f32::MIN_POSITIVE);
            for (g, r) in gradient.iter_mut().zip(rep.iter()) {
                *g -= r / z_total;
            }

            // Gradient descent with per-coordinate gains and momentum
            let (mut mean_x, mut mean_y) = (0f32, 0f32);
            for (i, &g) in gradient.iter().enumerate() {
                let same_sign = (g > 0.0) == (self.velocity[i] > 0.0);
                self.gains[i] = if same_sign {
                    (self.gains[i] * 0.8).max(MIN_GAIN)
                } else {
                    self.gains[i] + 0.2
                };
                self.velocity[i] =
                    momentum * self.velocity[i] - self.learning_rate * self.gains[i] * g;
                self.embedding[i] += self.velocity[i];
                if i % 2 == 0 {
                    mean_x += self.embedding[i];
                } else {
                    mean_y += self.embedding[i];
                }
            }

            // Keep the embedding centered
            mean_x /= n as f32;
            mean_y /= n as f32;
            for i in 0..n {
                self.embedding[i * 2] -= mean_x;
                self.embedding[i * 2 + 1] -= mean_y;
            }

            self.epoch += 1;
        }
        self.is_done()
    }
}
