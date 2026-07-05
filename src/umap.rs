//! UMAP optimization phase over a precomputed sparse knn graph.
//!
//! This implements the second half of the UMAP algorithm (fuzzy simplicial
//! set construction from knn distances + stochastic gradient descent layout
//! with negative sampling), following the reference implementation in
//! umap-learn. The first half — building the knn graph — is expected to be
//! done elsewhere (e.g. by the Qdrant Distance Matrix API).

const SMOOTH_K_TOLERANCE: f32 = 1e-5;
const MIN_K_DIST_SCALE: f32 = 1e-3;
const NEG_GRAD_CLIP: f32 = 4.0;

/// Sparse knn graph in COO form. Distances must be non-negative,
/// lower = closer. Directed edges (as produced by a knn search per node).
pub struct KnnGraph {
    pub n: usize,
    pub rows: Vec<u32>,
    pub cols: Vec<u32>,
    pub dists: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LayoutParams {
    pub min_dist: f32,
    pub spread: f32,
    /// 0 = auto: 500 epochs for small graphs, 200 above 10k points
    /// (umap-learn convention)
    pub n_epochs: u32,
    pub negative_sample_rate: u32,
    pub repulsion_strength: f32,
    pub initial_alpha: f32,
    pub seed: u64,
}

impl Default for LayoutParams {
    fn default() -> Self {
        LayoutParams {
            min_dist: 0.1,
            spread: 1.0,
            n_epochs: 0,
            negative_sample_rate: 5,
            repulsion_strength: 1.0,
            initial_alpha: 1.0,
            seed: 42,
        }
    }
}

impl LayoutParams {
    fn resolve_n_epochs(&self, n: usize) -> u32 {
        if self.n_epochs > 0 {
            self.n_epochs
        } else if n <= 10_000 {
            500
        } else {
            200
        }
    }
}

/// xorshift128+ — small deterministic PRNG, good enough for SGD sampling
struct Rng {
    s0: u64,
    s1: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        // splitmix64 to spread the seed over both words
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut next = || {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            x ^ (x >> 31)
        };
        let s0 = next();
        let s1 = next();
        Rng {
            s0: if s0 == 0 { 1 } else { s0 },
            s1,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.s0;
        let y = self.s1;
        self.s0 = y;
        x ^= x << 23;
        self.s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        self.s1.wrapping_add(y)
    }

    #[inline]
    fn uniform(&mut self) -> f32 {
        // 24 high bits -> [0, 1)
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    #[inline]
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Fit `a`, `b` of the low-dimensional similarity curve 1 / (1 + a * d^(2b))
/// against the target: 1 for d < min_dist, exp(-(d - min_dist) / spread) after.
/// Least-squares via Gauss-Newton, same objective as umap-learn's
/// `find_ab_params` (which uses scipy curve_fit).
pub fn find_ab_params(spread: f32, min_dist: f32) -> (f32, f32) {
    const N_SAMPLES: usize = 300;
    let mut xs = [0f32; N_SAMPLES];
    let mut ys = [0f32; N_SAMPLES];
    for i in 0..N_SAMPLES {
        let x = 3.0 * spread * (i as f32) / (N_SAMPLES as f32 - 1.0);
        xs[i] = x;
        ys[i] = if x < min_dist {
            1.0
        } else {
            (-(x - min_dist) / spread).exp()
        };
    }

    let sse = |a: f64, b: f64| -> f64 {
        let mut err = 0f64;
        for i in 0..N_SAMPLES {
            let x = xs[i] as f64;
            let f = if x > 0.0 {
                1.0 / (1.0 + a * x.powf(2.0 * b))
            } else {
                1.0
            };
            let r = f - ys[i] as f64;
            err += r * r;
        }
        err
    };

    // Levenberg-Marquardt on residuals r_i = curve(x_i) - y_i
    let (mut a, mut b) = (1.0f64, 1.0f64);
    let mut lambda = 1e-3f64;
    let mut err = sse(a, b);
    for _ in 0..300 {
        let (mut jtj00, mut jtj01, mut jtj11) = (0f64, 0f64, 0f64);
        let (mut jtr0, mut jtr1) = (0f64, 0f64);
        for i in 0..N_SAMPLES {
            let x = xs[i] as f64;
            if x <= 0.0 {
                continue;
            }
            let xp = x.powf(2.0 * b);
            let denom = 1.0 + a * xp;
            let f = 1.0 / denom;
            let r = f - ys[i] as f64;
            // df/da, df/db
            let dfda = -xp / (denom * denom);
            let dfdb = -a * xp * 2.0 * x.ln() / (denom * denom);
            jtj00 += dfda * dfda;
            jtj01 += dfda * dfdb;
            jtj11 += dfdb * dfdb;
            jtr0 += dfda * r;
            jtr1 += dfdb * r;
        }

        // Solve (J^T J + λ diag(J^T J)) d = -J^T r, accept only improvements
        let mut improved = false;
        for _ in 0..20 {
            let (m00, m01, m11) = (jtj00 * (1.0 + lambda), jtj01, jtj11 * (1.0 + lambda));
            let det = m00 * m11 - m01 * m01;
            if det.abs() < 1e-300 {
                break;
            }
            let da = (-jtr0 * m11 + jtr1 * m01) / det;
            let db = (-jtr1 * m00 + jtr0 * m01) / det;
            let na = (a + da).clamp(1e-3, 1e3);
            let nb = (b + db).clamp(1e-3, 1e3);
            let new_err = sse(na, nb);
            if new_err < err {
                a = na;
                b = nb;
                err = new_err;
                lambda = (lambda * 0.5).max(1e-12);
                improved = true;
                break;
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    (a as f32, b as f32)
}

/// Per-node smooth-knn calibration: rho = distance to the nearest neighbor,
/// sigma s.t. sum_j exp(-max(0, d_ij - rho) / sigma) == log2(k)
fn smooth_knn(neighbor_dists: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>) {
    let n = neighbor_dists.len();
    let mut rhos = vec![0f32; n];
    let mut sigmas = vec![1f32; n];

    // Mean of all knn distances, as a fallback scale for degenerate rows
    let mut total_sum = 0f64;
    let mut total_count = 0usize;
    for dists in neighbor_dists {
        for &d in dists {
            total_sum += d as f64;
            total_count += 1;
        }
    }
    let global_mean = if total_count > 0 {
        (total_sum / total_count as f64) as f32
    } else {
        1.0
    };

    for i in 0..n {
        let dists = &neighbor_dists[i];
        let k = dists.len();
        if k == 0 {
            continue;
        }
        let target = (k as f32).log2();

        // local_connectivity = 1: rho is the smallest non-zero distance
        let non_zero: Vec<f32> = dists.iter().copied().filter(|d| *d > 0.0).collect();
        let rho = if !non_zero.is_empty() {
            non_zero.iter().copied().fold(f32::INFINITY, f32::min)
        } else {
            0.0
        };

        let (mut lo, mut hi, mut mid) = (0f32, f32::INFINITY, 1f32);
        for _ in 0..64 {
            let mut psum = 0f32;
            for &d in dists {
                let adj = d - rho;
                psum += if adj > 0.0 { (-adj / mid).exp() } else { 1.0 };
            }
            if (psum - target).abs() < SMOOTH_K_TOLERANCE {
                break;
            }
            if psum > target {
                hi = mid;
                mid = (lo + hi) / 2.0;
            } else {
                lo = mid;
                mid = if hi == f32::INFINITY {
                    mid * 2.0
                } else {
                    (lo + hi) / 2.0
                };
            }
        }

        // Guard sigma against collapsing on degenerate distance rows
        let mean_i = dists.iter().sum::<f32>() / k as f32;
        let scale = if rho > 0.0 { mean_i } else { global_mean };
        if mid < MIN_K_DIST_SCALE * scale {
            mid = MIN_K_DIST_SCALE * scale;
        }

        rhos[i] = rho;
        sigmas[i] = mid;
    }
    (rhos, sigmas)
}

/// One directed edge of the optimization schedule
struct Edge {
    head: u32,
    tail: u32,
    epochs_per_sample: f32,
    epoch_of_next_sample: f32,
    epochs_per_negative_sample: f32,
    epoch_of_next_negative_sample: f32,
}

pub struct UmapLayout {
    n: usize,
    params: LayoutParams,
    a: f32,
    b: f32,
    edges: Vec<Edge>,
    embedding: Vec<f32>, // n * 2, row-major
    epoch: u32,
    rng: Rng,
}

impl UmapLayout {
    pub fn new(graph: &KnnGraph, params: LayoutParams) -> Result<Self, String> {
        let n = graph.n;
        if n < 2 {
            return Err("graph must contain at least 2 points".to_string());
        }
        if graph.rows.len() != graph.cols.len() || graph.rows.len() != graph.dists.len() {
            return Err("rows, cols and dists must have the same length".to_string());
        }

        // Group directed knn distances per source node
        let mut neighbor_dists: Vec<Vec<f32>> = vec![Vec::new(); n];
        for e in 0..graph.rows.len() {
            let (i, j) = (graph.rows[e] as usize, graph.cols[e] as usize);
            if i >= n || j >= n {
                return Err(format!(
                    "edge ({}, {}) out of bounds for {} points",
                    i, j, n
                ));
            }
            if i != j {
                neighbor_dists[i].push(graph.dists[e]);
            }
        }
        for dists in neighbor_dists.iter_mut() {
            dists.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        }

        let (rhos, sigmas) = smooth_knn(&neighbor_dists);

        // Directed membership strengths
        let mut directed: std::collections::HashMap<(u32, u32), f32> =
            std::collections::HashMap::with_capacity(graph.rows.len());
        for e in 0..graph.rows.len() {
            let (i, j) = (graph.rows[e], graph.cols[e]);
            if i == j {
                continue;
            }
            let d = graph.dists[e];
            let iu = i as usize;
            let w = if d <= rhos[iu] || sigmas[iu] <= 0.0 {
                1.0
            } else {
                (-(d - rhos[iu]) / sigmas[iu]).exp()
            };
            // knn responses may contain duplicates, keep the strongest
            let entry = directed.entry((i, j)).or_insert(0.0);
            if w > *entry {
                *entry = w;
            }
        }

        // Fuzzy set union: w = w_ij + w_ji - w_ij * w_ji, one weight per
        // undirected pair, materialized as two directed optimization edges
        let mut union: std::collections::HashMap<(u32, u32), f32> =
            std::collections::HashMap::with_capacity(directed.len());
        for (&(i, j), &w) in directed.iter() {
            let key = if i < j { (i, j) } else { (j, i) };
            let entry = union.entry(key).or_insert(0.0);
            if *entry == 0.0 {
                *entry = w;
            } else {
                *entry = *entry + w - *entry * w;
            }
        }
        // A pair present in only one direction keeps its weight (union with 0)

        let max_weight = union.values().copied().fold(0f32, f32::max);
        if max_weight <= 0.0 {
            return Err("knn graph has no usable edges".to_string());
        }

        let mut params = params;
        params.n_epochs = params.resolve_n_epochs(n).max(1);
        let n_epochs = params.n_epochs;
        let mut edges = Vec::with_capacity(union.len() * 2);
        for (&(i, j), &w) in union.iter() {
            // umap-learn drops edges too weak to ever be sampled
            if w < max_weight / n_epochs as f32 {
                continue;
            }
            let epochs_per_sample = max_weight / w;
            let epochs_per_negative_sample =
                epochs_per_sample / params.negative_sample_rate.max(1) as f32;
            for (head, tail) in [(i, j), (j, i)] {
                edges.push(Edge {
                    head,
                    tail,
                    epochs_per_sample,
                    epoch_of_next_sample: epochs_per_sample,
                    epochs_per_negative_sample,
                    epoch_of_next_negative_sample: epochs_per_negative_sample,
                });
            }
        }
        // Deterministic order regardless of hash map iteration
        edges.sort_by_key(|e| (e.head, e.tail));

        let (a, b) = find_ab_params(params.spread, params.min_dist);

        let mut rng = Rng::new(params.seed);
        let mut embedding = vec![0f32; n * 2];
        for value in embedding.iter_mut() {
            *value = rng.uniform() * 20.0 - 10.0;
        }

        Ok(UmapLayout {
            n,
            params,
            a,
            b,
            edges,
            embedding,
            epoch: 0,
            rng,
        })
    }

    pub fn n_epochs(&self) -> u32 {
        self.params.n_epochs
    }

    pub fn current_epoch(&self) -> u32 {
        self.epoch
    }

    pub fn is_done(&self) -> bool {
        self.epoch >= self.params.n_epochs
    }

    pub fn embedding(&self) -> &[f32] {
        &self.embedding
    }

    /// Advance the optimization by up to `epochs` epochs.
    /// Returns true when the layout is finished.
    pub fn step(&mut self, epochs: u32) -> bool {
        let n_epochs = self.params.n_epochs;
        let end = (self.epoch + epochs).min(n_epochs);
        let (a, b) = (self.a, self.b);
        let gamma = self.params.repulsion_strength;

        while self.epoch < end {
            let epoch = self.epoch as f32;
            let alpha = self.params.initial_alpha * (1.0 - epoch / n_epochs as f32);

            for e in 0..self.edges.len() {
                if self.edges[e].epoch_of_next_sample > epoch {
                    continue;
                }
                let head = self.edges[e].head as usize;
                let tail = self.edges[e].tail as usize;

                // Attractive move along the edge
                let (hx, hy) = (self.embedding[head * 2], self.embedding[head * 2 + 1]);
                let (tx, ty) = (self.embedding[tail * 2], self.embedding[tail * 2 + 1]);
                let (dx, dy) = (hx - tx, hy - ty);
                let d2 = dx * dx + dy * dy;
                if d2 > 0.0 {
                    let grad_coeff = (-2.0 * a * b * d2.powf(b - 1.0)) / (a * d2.powf(b) + 1.0);
                    let gx = clip(grad_coeff * dx) * alpha;
                    let gy = clip(grad_coeff * dy) * alpha;
                    self.embedding[head * 2] += gx;
                    self.embedding[head * 2 + 1] += gy;
                    self.embedding[tail * 2] -= gx;
                    self.embedding[tail * 2 + 1] -= gy;
                }
                self.edges[e].epoch_of_next_sample += self.edges[e].epochs_per_sample;

                // Repulsive moves against random points
                let n_neg = ((epoch - self.edges[e].epoch_of_next_negative_sample)
                    / self.edges[e].epochs_per_negative_sample)
                    .max(0.0) as u32;
                let (mut hx, mut hy) = (self.embedding[head * 2], self.embedding[head * 2 + 1]);
                for _ in 0..n_neg {
                    let k = self.rng.below(self.n);
                    if k == head {
                        continue;
                    }
                    let (kx, ky) = (self.embedding[k * 2], self.embedding[k * 2 + 1]);
                    let (dx, dy) = (hx - kx, hy - ky);
                    let d2 = dx * dx + dy * dy;
                    let (gx, gy) = if d2 > 0.0 {
                        let grad_coeff =
                            (2.0 * gamma * b) / ((0.001 + d2) * (a * d2.powf(b) + 1.0));
                        (clip(grad_coeff * dx), clip(grad_coeff * dy))
                    } else {
                        (NEG_GRAD_CLIP, NEG_GRAD_CLIP)
                    };
                    hx += gx * alpha;
                    hy += gy * alpha;
                }
                self.embedding[head * 2] = hx;
                self.embedding[head * 2 + 1] = hy;
                self.edges[e].epoch_of_next_negative_sample +=
                    n_neg as f32 * self.edges[e].epochs_per_negative_sample;
            }

            self.epoch += 1;
        }
        self.is_done()
    }
}

#[inline]
fn clip(x: f32) -> f32 {
    x.clamp(-NEG_GRAD_CLIP, NEG_GRAD_CLIP)
}
