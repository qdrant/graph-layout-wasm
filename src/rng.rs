//! xorshift128+ — small deterministic PRNG, good enough for layout sampling.
//! No system entropy on purpose: layouts must be reproducible per seed.

pub(crate) struct Rng {
    s0: u64,
    s1: u64,
}

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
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
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.s0;
        let y = self.s1;
        self.s0 = y;
        x ^= x << 23;
        self.s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        self.s1.wrapping_add(y)
    }

    #[inline]
    pub(crate) fn uniform(&mut self) -> f32 {
        // 24 high bits -> [0, 1)
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    #[inline]
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Standard normal via Box-Muller
    pub(crate) fn gauss(&mut self) -> f32 {
        let u1 = (self.uniform() + 1e-12).min(1.0);
        let u2 = self.uniform();
        (-2.0 * (u1 as f64).ln()).sqrt() as f32 * (2.0 * std::f32::consts::PI * u2).cos()
    }
}
